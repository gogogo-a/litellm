import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Final, Literal, Protocol, TypeAlias
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from typing_extensions import LiteralString

_NonEmpty: TypeAlias = Annotated[str, Field(min_length=1)]
_Revision: TypeAlias = Annotated[int, Field(ge=1)]
_Operation: TypeAlias = Literal["create", "update", "retire"]
_Status: TypeAlias = Literal["pending", "stale", "applied", "rejected", "withdrawn"]
_Event: TypeAlias = Literal["submitted", "applied", "rejected"]


class WorkflowTransaction(Protocol):
    def is_transaction(self) -> bool: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class WorkflowDatabase(Protocol):
    def tx(self) -> AbstractAsyncContextManager[WorkflowTransaction]: ...


class _WorkflowModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Submitter(_WorkflowModel):
    kind: Literal["user", "key"]
    id: _NonEmpty


class PreparedRevision(_WorkflowModel):
    base_version: _Revision | None = None
    proposal: Mapping[str, JsonValue]
    review_snapshot: Mapping[str, JsonValue]


class SubmissionScope(_WorkflowModel):
    team_id: _NonEmpty
    actor: Submitter
    idempotency_key: _NonEmpty
    resource_type: _NonEmpty
    resource_id: _NonEmpty | None = None
    operation: _Operation


class Submission(SubmissionScope):
    revision: PreparedRevision
    intent: Mapping[str, JsonValue] | None = None


class RequestRef(_WorkflowModel):
    team_id: _NonEmpty
    request_id: UUID
    revision: _Revision


class ReviewDecision(_WorkflowModel):
    user_id: _NonEmpty
    note: str | None = None


class WorkflowState(_WorkflowModel):
    request_id: UUID
    current_revision: _Revision
    status: _Status
    decided_by: str | None = None
    decision_note: str | None = None


class ReviewedChange(_WorkflowModel):
    team_id: str
    submitter_kind: Literal["user", "key"]
    submitter_id: str
    resource_type: str
    resource_id: str | None
    operation: _Operation
    revision: PreparedRevision


class RequestScope(_WorkflowModel):
    team_id: _NonEmpty
    resource_type: _NonEmpty
    owner: Submitter | None


class RequestView(WorkflowState):
    change: ReviewedChange


class AppliedChange(_WorkflowModel):
    resource_id: _NonEmpty
    audit_id: _NonEmpty


class WorkflowConflict(str, Enum):
    STATE_OR_REVISION = "state_or_revision"
    DIFFERENT_SUBMISSION = "different_submission"
    NOT_SUBMITTER = "not_submitter"
    SELF_REVIEW = "self_review"
    MISSING_RESOURCE_ID = "missing_resource_id"
    MISSING_BASE_VERSION = "missing_base_version"
    CHANGED_BASE_VERSION = "changed_base_version"
    NOT_AUTHORIZED = "not_authorized"


@dataclass(frozen=True, slots=True)
class StaleReviewedBase:
    """The adapter cannot apply the reviewed target. Roll back before marking stale."""


WorkflowResult: TypeAlias = WorkflowState | WorkflowConflict
_ApplyRefusal: TypeAlias = StaleReviewedBase | Literal[WorkflowConflict.NOT_AUTHORIZED]
ApplyResult: TypeAlias = AppliedChange | _ApplyRefusal
_ApplyReviewed: TypeAlias = Callable[[WorkflowTransaction, ReviewedChange], Awaitable[ApplyResult]]
_RevisionValues: TypeAlias = tuple[int | None, str, str]
AuthorizeChange: TypeAlias = Callable[[WorkflowTransaction], Awaitable[bool]]


class _RollbackApproval(Exception):
    def __init__(self, refusal: _ApplyRefusal) -> None:
        super().__init__()
        self.refusal = refusal


_SUBMIT: Final = """
INSERT INTO "LiteLLM_ChangeRequest" (
    request_id, team_id, submitter_kind, submitter_id, idempotency_key, submit_fingerprint,
    resource_type, resource_id, operation, current_revision
)
VALUES ($1::text::uuid, $2, $3, $4, $5, decode($6, 'hex'), $7, $8, $9, 1)
ON CONFLICT ON CONSTRAINT change_request_submit_key DO NOTHING
RETURNING request_id::text, status, current_revision, decided_by, decision_note
"""

_REPLAY: Final = """
SELECT request_id::text, status, current_revision, decided_by, decision_note,
       submit_fingerprint = decode($5, 'hex') AS same_intent
FROM "LiteLLM_ChangeRequest"
WHERE team_id = $1 AND submitter_kind = $2 AND submitter_id = $3 AND idempotency_key = $4
"""

_INSERT_REVISION: Final = """
INSERT INTO "LiteLLM_ChangeRequestRevision" (request_id, revision, base_version, proposal, review_snapshot)
VALUES ($1::text::uuid, $2, $3, $4::jsonb, $5::jsonb)
"""

_INSERT_EVENT: Final = """
INSERT INTO "LiteLLM_ChangeRequestOutbox" (event_id, request_id, revision, event_type, payload)
VALUES ($1::text::uuid, $2::text::uuid, $3, $4,
        jsonb_build_object('event_id', $1::text, 'request_id', $2::text, 'revision', $3::integer,
                           'event_type', $4::text, 'team_id', $5::text))
"""

_READ: Final = """
SELECT request_id::text, status, current_revision, decided_by, decision_note
FROM "LiteLLM_ChangeRequest" WHERE team_id = $1 AND request_id = $2::text::uuid
"""

_SCOPED_VIEW: Final = """
SELECT q.request_id::text, q.status, q.current_revision, q.decided_by, q.decision_note,
       jsonb_build_object('team_id', q.team_id, 'submitter_kind', q.submitter_kind, 'submitter_id', q.submitter_id,
           'resource_type', q.resource_type, 'resource_id', q.resource_id, 'operation', q.operation,
           'revision', jsonb_build_object('base_version', r.base_version, 'proposal', r.proposal,
                                          'review_snapshot', r.review_snapshot)) AS change
FROM "LiteLLM_ChangeRequest" q
JOIN "LiteLLM_ChangeRequestRevision" r ON (r.request_id, r.revision) = (q.request_id, q.current_revision)
WHERE q.team_id = $1 AND q.resource_type = $2
  AND ($3::text IS NULL OR (q.submitter_kind = $3 AND q.submitter_id = $4))
"""

_READ_VIEW: Final = _SCOPED_VIEW + " AND q.request_id = $5::text::uuid"
_LIST_VIEWS: Final = (
    _SCOPED_VIEW
    + """
  AND ($5::text IS NULL OR q.request_id > $5::text::uuid)
ORDER BY q.request_id
LIMIT $6
"""
)

_LOCK: Final = """
SELECT q.team_id, q.submitter_kind, q.submitter_id, q.resource_type, q.resource_id, q.operation,
       jsonb_build_object('base_version', r.base_version, 'proposal', r.proposal,
                          'review_snapshot', r.review_snapshot) AS revision
FROM "LiteLLM_ChangeRequest" q
JOIN "LiteLLM_ChangeRequestRevision" r ON (r.request_id, r.revision) = (q.request_id, q.current_revision)
WHERE q.team_id = $1 AND q.request_id = $2::text::uuid AND q.current_revision = $3 AND q.status = ANY($4::text[])
FOR UPDATE OF q
"""

_TRANSITION: Final = """
UPDATE "LiteLLM_ChangeRequest"
SET status = $3, current_revision = $4, decided_by = $5, decision_note = $6, audit_id = $7,
    decided_at = CASE WHEN $5::text IS NULL THEN NULL ELSE CURRENT_TIMESTAMP END,
    resource_id = COALESCE($8, resource_id)
WHERE team_id = $1 AND request_id = $2::text::uuid
RETURNING request_id::text, status, current_revision, decided_by, decision_note
"""


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _revision_values(operation: _Operation, revision: PreparedRevision) -> _RevisionValues | WorkflowConflict:
    if operation != "create" and revision.base_version is None:
        return WorkflowConflict.MISSING_BASE_VERSION
    return revision.base_version, _canonical_json(revision.proposal), _canonical_json(revision.review_snapshot)


def _replay_args(submission: SubmissionScope, proposal: Mapping[str, JsonValue]) -> tuple[str, str, str, str, str]:
    fingerprint: Final = hashlib.sha256(
        _canonical_json(
            (submission.resource_type, submission.resource_id, submission.operation, _canonical_json(proposal))
        ).encode()
    ).hexdigest()
    return submission.team_id, submission.actor.kind, submission.actor.id, submission.idempotency_key, fingerprint


async def _replay(tx: WorkflowTransaction, args: tuple[str, str, str, str, str]) -> WorkflowResult | None:
    rows: Final = await tx.query_raw(_REPLAY, *args)
    if not rows:
        return None
    if rows[0]["same_intent"] is not True:
        return WorkflowConflict.DIFFERENT_SUBMISSION
    return WorkflowState.model_validate({field: value for field, value in rows[0].items() if field != "same_intent"})


def _view_args(scope: RequestScope) -> tuple[str, str, str | None, str | None]:
    owner: Final = scope.owner
    return scope.team_id, scope.resource_type, owner.kind if owner else None, owner.id if owner else None


async def _insert_revision(tx: WorkflowTransaction, request: RequestRef, values: _RevisionValues) -> None:
    await tx.execute_raw(
        _INSERT_REVISION,
        str(request.request_id),
        request.revision,
        *values,
    )


async def _event(tx: WorkflowTransaction, request: RequestRef, event: _Event) -> None:
    await tx.execute_raw(_INSERT_EVENT, str(uuid4()), str(request.request_id), request.revision, event, request.team_id)


async def _lock(tx: WorkflowTransaction, request: RequestRef, *allowed: _Status) -> ReviewedChange | None:
    rows: Final = await tx.query_raw(_LOCK, request.team_id, str(request.request_id), request.revision, list(allowed))
    return ReviewedChange.model_validate(rows[0]) if rows else None


def _is_submitter(change: ReviewedChange, actor: Submitter) -> bool:
    return (change.submitter_kind, change.submitter_id) == (actor.kind, actor.id)


def _is_self_review(change: ReviewedChange, decision: ReviewDecision) -> bool:
    return change.submitter_kind == "user" and change.submitter_id == decision.user_id


async def _transition(
    tx: WorkflowTransaction,
    request: RequestRef,
    status: _Status,
    revision: int,
    *,
    actor_id: str | None = None,
    note: str | None = None,
    applied: AppliedChange | None = None,
) -> WorkflowState:
    rows: Final = await tx.query_raw(
        _TRANSITION,
        request.team_id,
        str(request.request_id),
        status,
        revision,
        actor_id,
        note,
        applied.audit_id if applied is not None else None,
        applied.resource_id if applied is not None else None,
    )
    return WorkflowState.model_validate(rows[0])


class ChangeRequestWorkflow:
    """Own request state and notifications on the primary. No route or worker is registered here."""

    def __init__(self, database: WorkflowDatabase) -> None:
        self._database = database

    async def submit(self, submission: Submission, *, authorize: AuthorizeChange | None = None) -> WorkflowResult:
        """Deduplicate by caller and client intent, not server-generated review checks."""
        if submission.operation != "create" and submission.resource_id is None:
            return WorkflowConflict.MISSING_RESOURCE_ID
        request: Final = RequestRef(team_id=submission.team_id, request_id=uuid4(), revision=1)
        values: Final = _revision_values(submission.operation, submission.revision)
        if isinstance(values, WorkflowConflict):
            return values
        intent: Final = submission.revision.proposal if submission.intent is None else submission.intent
        replay_args: Final = _replay_args(submission, intent)
        async with self._database.tx() as tx:
            if authorize is not None and not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            rows: Final = await tx.query_raw(
                _SUBMIT,
                str(request.request_id),
                *replay_args,
                submission.resource_type,
                submission.resource_id,
                submission.operation,
            )
            if not rows:
                return await _replay(tx, replay_args) or WorkflowConflict.DIFFERENT_SUBMISSION
            await _insert_revision(tx, request, values)
            await _event(tx, request, "submitted")
            return WorkflowState.model_validate(rows[0])

    async def replay(
        self, submission: SubmissionScope, proposal: Mapping[str, JsonValue], *, authorize: AuthorizeChange
    ) -> WorkflowResult | None:
        """Return a previous matching submission before rebuilding its current checks."""
        async with self._database.tx() as tx:
            if not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            return await _replay(tx, _replay_args(submission, proposal))

    async def read_view(
        self, scope: RequestScope, request_id: UUID, *, authorize: AuthorizeChange
    ) -> RequestView | Literal[WorkflowConflict.NOT_AUTHORIZED] | None:
        async with self._database.tx() as tx:
            if not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            rows: Final = await tx.query_raw(_READ_VIEW, *_view_args(scope), str(request_id))
            return RequestView.model_validate(rows[0]) if rows else None

    async def list_views(
        self, scope: RequestScope, *, after: UUID | None, limit: int, authorize: AuthorizeChange
    ) -> tuple[RequestView, ...] | Literal[WorkflowConflict.NOT_AUTHORIZED]:
        async with self._database.tx() as tx:
            if not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            rows: Final = await tx.query_raw(_LIST_VIEWS, *_view_args(scope), str(after) if after else None, limit)
            return tuple(RequestView.model_validate(row) for row in rows)

    async def read(self, team_id: str, request_id: UUID) -> WorkflowState | None:
        async with self._database.tx() as tx:
            rows: Final = await tx.query_raw(_READ, team_id, str(request_id))
            return WorkflowState.model_validate(rows[0]) if rows else None

    async def revise(
        self,
        request: RequestRef,
        actor: Submitter,
        revision: PreparedRevision,
        *,
        authorize: AuthorizeChange | None = None,
    ) -> WorkflowResult:
        return await self._new_revision(request, actor, revision, "pending", authorize)

    async def rebase(
        self,
        request: RequestRef,
        actor: Submitter,
        revision: PreparedRevision,
        *,
        authorize: AuthorizeChange | None = None,
    ) -> WorkflowResult:
        return await self._new_revision(request, actor, revision, "stale", authorize)

    async def _new_revision(
        self,
        request: RequestRef,
        actor: Submitter,
        revision: PreparedRevision,
        status: Literal["pending", "stale"],
        authorize: AuthorizeChange | None,
    ) -> WorkflowResult:
        async with self._database.tx() as tx:
            current: Final = await _lock(tx, request, status)
            if current is None:
                return WorkflowConflict.STATE_OR_REVISION
            if not _is_submitter(current, actor):
                return WorkflowConflict.NOT_SUBMITTER
            if authorize is not None and not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            values: Final = _revision_values(current.operation, revision)
            if isinstance(values, WorkflowConflict):
                return values
            if status == "pending" and revision.base_version != current.revision.base_version:
                return WorkflowConflict.CHANGED_BASE_VERSION
            next_revision: Final = RequestRef(
                team_id=request.team_id, request_id=request.request_id, revision=request.revision + 1
            )
            await _insert_revision(tx, next_revision, values)
            return await _transition(tx, request, "pending", next_revision.revision)

    async def withdraw(
        self,
        request: RequestRef,
        actor: Submitter,
        note: str | None = None,
        *,
        authorize: AuthorizeChange | None = None,
    ) -> WorkflowResult:
        async with self._database.tx() as tx:
            change: Final = await _lock(tx, request, "pending", "stale")
            if change is None:
                return WorkflowConflict.STATE_OR_REVISION
            if not _is_submitter(change, actor):
                return WorkflowConflict.NOT_SUBMITTER
            if authorize is not None and not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            return await _transition(tx, request, "withdrawn", request.revision, actor_id=actor.id, note=note)

    async def reject(
        self, request: RequestRef, decision: ReviewDecision, *, authorize: AuthorizeChange | None = None
    ) -> WorkflowResult:
        async with self._database.tx() as tx:
            change: Final = await _lock(tx, request, "pending")
            if change is None:
                return WorkflowConflict.STATE_OR_REVISION
            if _is_self_review(change, decision):
                return WorkflowConflict.SELF_REVIEW
            if authorize is not None and not await authorize(tx):
                return WorkflowConflict.NOT_AUTHORIZED
            state: Final = await _transition(
                tx,
                request,
                "rejected",
                request.revision,
                actor_id=decision.user_id,
                note=decision.note,
            )
            await _event(tx, request, "rejected")
            return state

    async def approve(self, request: RequestRef, decision: ReviewDecision, apply: _ApplyReviewed) -> WorkflowResult:
        """Apply the locked revision and commit its decision and event together.

        The adapter rechecks authority and the live target before writing through
        this transaction. Only an adapter's determinate base conflict marks it stale.
        """
        try:
            async with self._database.tx() as tx:
                change: Final = await _lock(tx, request, "pending")
                if change is None:
                    return WorkflowConflict.STATE_OR_REVISION
                if _is_self_review(change, decision):
                    return WorkflowConflict.SELF_REVIEW
                applied: Final = await apply(tx, change)
                if not isinstance(applied, AppliedChange):
                    raise _RollbackApproval(applied)
                if change.resource_id is not None and applied.resource_id != change.resource_id:
                    raise ValueError("Applied resource did not match the reviewed target")
                state: Final = await _transition(
                    tx,
                    request,
                    "applied",
                    request.revision,
                    actor_id=decision.user_id,
                    note=decision.note,
                    applied=applied,
                )
                await _event(tx, request, "applied")
                return state
        except _RollbackApproval as error:
            if not isinstance(error.refusal, StaleReviewedBase):
                return error.refusal
            async with self._database.tx() as tx:
                if await _lock(tx, request, "pending") is None:
                    return WorkflowConflict.STATE_OR_REVISION
                return await _transition(tx, request, "stale", request.revision)
