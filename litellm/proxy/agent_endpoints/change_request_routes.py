from collections.abc import Awaitable, Callable, Coroutine
from typing import Annotated, Final, Literal, NamedTuple, TypeAlias
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import assert_never, override

from litellm.proxy.agent_endpoints.private_agent_changes import (
    AgentChangeRefusal,
    AgentPublicationPolicy,
    PrivateAgentChanges,
    PrivateAgentCheck,
    PrivateAgentDraft,
    PrivateAgentPreview,
    PrivateAgentRevision,
    can_review_agent_change,
    can_submit_agent_change,
    draft_intent,
    review_evidence,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests import (
    ApplyResult,
    AuthorizeChange,
    ChangeRequestWorkflow,
    PreparedRevision,
    RequestRef,
    RequestScope,
    RequestView,
    ReviewDecision,
    ReviewedChange,
    Submission,
    SubmissionScope,
    Submitter,
    WorkflowConflict,
    WorkflowDatabase,
    WorkflowResult,
    WorkflowState,
    WorkflowTransaction,
)
from litellm.proxy.deps.database import DatabaseDep
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

_RESOURCE: Final = "agent"
_KEY_SUBMITTER: Final = """
SELECT key_id FROM "LiteLLM_VerificationToken"
WHERE token = $1 AND team_id = $2 AND user_id IS NULL AND agent_id IS NULL AND project_id IS NULL
"""
if not callable(user_api_key_auth):
    raise TypeError("Proxy authentication dependency is not callable")
_Identity: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
_Team: TypeAlias = Annotated[str | None, Query(min_length=1, max_length=128)]
_Revision: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]
_Limit: TypeAlias = Annotated[int, Query(ge=1, le=100)]
_ReadScope: TypeAlias = Literal["author", "reviewer"]


class _Services(NamedTuple):
    workflow: ChangeRequestWorkflow
    changes: PrivateAgentChanges
    database: WorkflowDatabase


class _ReadAccess(NamedTuple):
    scope: RequestScope
    authorize: AuthorizeChange
    reviewer: ReviewDecision | None


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ProposalBody(_Body):
    proposal: PrivateAgentDraft


class ReviseBody(_Body):
    proposal: PrivateAgentRevision
    revision: _Revision


class RevisionBody(_Body):
    revision: _Revision


class DecisionBody(RevisionBody):
    note: Annotated[str, Field(max_length=1_000)] | None = None


class AgentRequest(WorkflowState):
    team_id: str
    agent_id: str | None
    operation: str
    preview: PrivateAgentPreview
    can_decide: bool
    checks: tuple[PrivateAgentCheck, ...]


class AgentRequestPage(_Body):
    items: tuple[AgentRequest, ...]
    next_cursor: UUID | None


class _SafeRoute(APIRoute):
    @override
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handle: Final = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(422, "Invalid private agent request") from None

        return handler


def _target(proposal: PrivateAgentDraft | PrivateAgentRevision) -> str | None:
    return None if proposal.operation == "create" else proposal.agent_id


async def _as_author(auth: UserAPIKeyAuth, team_id: str | None, database: WorkflowDatabase) -> tuple[str, Submitter]:
    if not auth.team_id or (team_id is not None and team_id != auth.team_id):
        raise _not_allowed()
    if auth.agent_id or auth.project_id:
        raise _not_allowed()
    if auth.user_id:
        return auth.team_id, Submitter(kind="user", id=auth.user_id)
    if auth.via_virtual_key and auth.token:
        async with database.tx() as tx:
            rows: Final = await tx.query_raw(_KEY_SUBMITTER, auth.token, auth.team_id)
            key_id: Final = rows[0]["key_id"] if rows else None
            if isinstance(key_id, str) and key_id:
                return auth.team_id, Submitter(kind="key", id=key_id)
    raise _not_allowed()


def _author_scope(team_id: str, actor: Submitter) -> tuple[RequestScope, AuthorizeChange]:
    async def authorize(tx: WorkflowTransaction) -> bool:
        return await can_submit_agent_change(tx, team_id, actor)

    return RequestScope(team_id=team_id, owner=actor, resource_type=_RESOURCE), authorize


def _review_scope(auth: UserAPIKeyAuth, team_id: str | None) -> tuple[RequestScope, ReviewDecision, AuthorizeChange]:
    resolved_team: Final = team_id or auth.team_id
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN or not auth.user_id:
        raise _not_allowed()
    if not resolved_team or auth.team_id not in (None, resolved_team):
        raise _not_allowed()
    if auth.agent_id or auth.project_id:
        raise _not_allowed()
    decision: Final = ReviewDecision(user_id=auth.user_id)

    async def authorize(tx: WorkflowTransaction) -> bool:
        return await can_review_agent_change(tx, decision.user_id)

    return RequestScope(team_id=resolved_team, owner=None, resource_type=_RESOURCE), decision, authorize


async def _read_scope(
    mode: _ReadScope, auth: UserAPIKeyAuth, team_id: str | None, database: WorkflowDatabase
) -> _ReadAccess:
    if mode == "reviewer":
        review_scope, reviewer, authorize_review = _review_scope(auth, team_id)
        return _ReadAccess(review_scope, authorize_review, reviewer)
    scope, authorize = _author_scope(*await _as_author(auth, team_id, database))
    return _ReadAccess(scope, authorize, None)


def _can_decide(view: RequestView, reviewer: ReviewDecision) -> bool:
    return view.status == "pending" and (view.change.submitter_kind, view.change.submitter_id) != (
        "user",
        reviewer.user_id,
    )


def _public_view(view: RequestView, reviewer: ReviewDecision | None) -> AgentRequest:
    preview, checks = review_evidence(view.change.revision)
    return AgentRequest(
        request_id=view.request_id,
        status=view.status,
        current_revision=view.current_revision,
        decided_by=view.decided_by if view.status != "withdrawn" else None,
        decision_note=view.decision_note,
        team_id=view.change.team_id,
        operation=view.change.operation,
        agent_id=view.change.resource_id,
        preview=preview,
        can_decide=reviewer is not None and _can_decide(view, reviewer),
        checks=checks,
    )


async def _read(
    workflow: ChangeRequestWorkflow, scope: RequestScope, authorize: AuthorizeChange, request_id: UUID
) -> RequestView:
    view: Final = await workflow.read_view(scope, request_id, authorize=authorize)
    if view is WorkflowConflict.NOT_AUTHORIZED:
        raise _not_allowed()
    if view is None:
        raise HTTPException(404, "Private agent request not found")
    return view


def _expected(view: RequestView, revision: int) -> RequestRef:
    if view.current_revision != revision:
        raise _review_conflict()
    return RequestRef(team_id=view.change.team_id, request_id=view.request_id, revision=revision)


async def _submit_new_or_replay(
    service: _Services,
    scope: SubmissionScope,
    proposal: PrivateAgentDraft,
    authorize: AuthorizeChange,
) -> WorkflowState:
    workflow, changes, _ = service
    payload: Final = draft_intent(proposal)
    replay: Final = await workflow.replay(scope, payload, authorize=authorize)
    if replay is not None:
        return _mutation_view(replay)
    preparation: Final = await changes.prepare(scope.team_id, scope.actor, proposal)
    if isinstance(preparation, AgentChangeRefusal):
        raced_replay: Final = await workflow.replay(scope, payload, authorize=authorize)
        if raced_replay is None:
            raise _proposal_error(preparation)
        return _mutation_view(raced_replay)
    revision, _ = preparation
    submission: Final = Submission(
        team_id=scope.team_id,
        actor=scope.actor,
        idempotency_key=scope.idempotency_key,
        resource_type=scope.resource_type,
        resource_id=scope.resource_id,
        operation=scope.operation,
        revision=revision,
        intent=payload,
    )
    return _mutation_view(await workflow.submit(submission, authorize=authorize))


def build_agent_request_router(policy: Callable[[], AgentPublicationPolicy]) -> APIRouter:
    """Build the private agent API without registering it on the shipping proxy."""
    router: Final = APIRouter(prefix="/v1/change_requests", route_class=_SafeRoute, include_in_schema=False)

    async def services(database: DatabaseDep) -> _Services:
        if database is None:
            raise HTTPException(503, "Change requests are unavailable")
        db: Final = database.prisma
        return _Services(ChangeRequestWorkflow(db), PrivateAgentChanges(db, policy), db)

    _mount_author_routes(router, services)
    _mount_read_routes(router, services)
    _mount_review_routes(router, services)
    return router


_ServiceDependency: TypeAlias = Callable[[DatabaseDep], Awaitable[_Services]]


def _mount_author_routes(router: APIRouter, services: _ServiceDependency) -> None:
    async def preview(
        body: ProposalBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> PrivateAgentPreview:
        team, actor = await _as_author(auth, team_id, service.database)
        _, preview = _prepared(await service.changes.prepare(team, actor, body.proposal))
        return preview

    async def submit(
        body: ProposalBody,
        auth: _Identity,
        idempotency_key: Annotated[str, Header(min_length=1, max_length=128)],
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        team, actor = await _as_author(auth, team_id, service.database)
        _, authorize = _author_scope(team, actor)
        scope: Final = SubmissionScope(
            team_id=team,
            actor=actor,
            idempotency_key=idempotency_key,
            resource_type=_RESOURCE,
            resource_id=_target(body.proposal),
            operation=body.proposal.operation,
        )
        return await _submit_new_or_replay(service, scope, body.proposal, authorize)

    async def revise(
        request_id: UUID,
        body: ReviseBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, changes, db = service
        team, actor = await _as_author(auth, team_id, db)
        scope, authorize = _author_scope(team, actor)
        view: Final = await _read(workflow, scope, authorize, request_id)
        request: Final = _expected(view, body.revision)
        if (body.proposal.operation, _target(body.proposal)) != (view.change.operation, view.change.resource_id):
            raise _review_conflict()
        revision, _ = _prepared(await changes.prepare(team, actor, body.proposal, revising=view.change.revision))
        return _mutation_view(await workflow.revise(request, actor, revision, authorize=authorize))

    async def rebase(
        request_id: UUID,
        body: RevisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, changes, db = service
        team, actor = await _as_author(auth, team_id, db)
        scope, authorize = _author_scope(team, actor)
        view: Final = await _read(workflow, scope, authorize, request_id)
        request: Final = _expected(view, body.revision)
        if view.status != "stale":
            raise _review_conflict()
        revision, _ = _prepared(await changes.prepare_rebase(team, actor, view.change.revision))
        return _mutation_view(await workflow.rebase(request, actor, revision, authorize=authorize))

    async def withdraw(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, _, db = service
        team, actor = await _as_author(auth, team_id, db)
        scope, authorize = _author_scope(team, actor)
        view: Final = await _read(workflow, scope, authorize, request_id)
        return _mutation_view(
            await workflow.withdraw(_expected(view, body.revision), actor, body.note, authorize=authorize)
        )

    router.add_api_route("/preview", preview, methods=["POST"])
    router.add_api_route("", submit, methods=["POST"])
    router.add_api_route("/{request_id}/revise", revise, methods=["POST"])
    router.add_api_route("/{request_id}/rebase", rebase, methods=["POST"])
    router.add_api_route("/{request_id}/withdraw", withdraw, methods=["POST"])


def _mount_read_routes(router: APIRouter, services: _ServiceDependency) -> None:
    async def list_requests(
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
        scope: _ReadScope = "author",
        after: UUID | None = None,
        limit: _Limit = 50,
    ) -> AgentRequestPage:
        access: Final = await _read_scope(scope, auth, team_id, service.database)
        views: Final = await service.workflow.list_views(
            access.scope, after=after, limit=limit + 1, authorize=access.authorize
        )
        if views is WorkflowConflict.NOT_AUTHORIZED:
            raise _not_allowed()
        return AgentRequestPage(
            items=tuple(_public_view(view, access.reviewer) for view in views[:limit]),
            next_cursor=views[limit - 1].request_id if len(views) > limit else None,
        )

    async def read(
        request_id: UUID,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
        scope: _ReadScope = "author",
    ) -> AgentRequest:
        access: Final = await _read_scope(scope, auth, team_id, service.database)
        return _public_view(await _read(service.workflow, access.scope, access.authorize, request_id), access.reviewer)

    router.add_api_route("", list_requests, methods=["GET"])
    router.add_api_route("/{request_id}", read, methods=["GET"])


def _mount_review_routes(router: APIRouter, services: _ServiceDependency) -> None:
    async def reject(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        scope, reviewer, authorize = _review_scope(auth, team_id)
        view: Final = await _read(service.workflow, scope, authorize, request_id)
        decision: Final = ReviewDecision(user_id=reviewer.user_id, note=body.note)
        return _mutation_view(
            await service.workflow.reject(_expected(view, body.revision), decision, authorize=authorize)
        )

    async def approve(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, changes, _ = service
        scope, reviewer, authorize = _review_scope(auth, team_id)
        view: Final = await _read(workflow, scope, authorize, request_id)
        request: Final = _expected(view, body.revision)
        decision: Final = ReviewDecision(user_id=reviewer.user_id, note=body.note)
        if not _can_decide(view, decision):
            raise _review_conflict()
        check: Final = await changes.check_approval(view.change)
        if isinstance(check, AgentChangeRefusal):
            raise _proposal_error(check)

        async def apply(tx: WorkflowTransaction, change: ReviewedChange) -> ApplyResult:
            return await changes.apply(tx, change, decision, check)

        state: Final = _mutation_view(await workflow.approve(request, decision, apply))
        if state.status == "stale":
            raise _review_conflict()
        return state

    router.add_api_route("/{request_id}/reject", reject, methods=["POST"])
    router.add_api_route("/{request_id}/approve", approve, methods=["POST"])


def _review_conflict() -> HTTPException:
    return HTTPException(409, "The request or reviewed agent changed; read it again")


def _not_allowed() -> HTTPException:
    return HTTPException(403, "The caller or proposal is not allowed")


def _proposal_error(refusal: AgentChangeRefusal) -> HTTPException:
    match refusal:
        case AgentChangeRefusal.NOT_ALLOWED:
            return _not_allowed()
        case AgentChangeRefusal.BASE_UNAVAILABLE:
            return _review_conflict()
        case _:
            assert_never(refusal)


def _prepared(
    preparation: tuple[PreparedRevision, PrivateAgentPreview] | AgentChangeRefusal,
) -> tuple[PreparedRevision, PrivateAgentPreview]:
    if isinstance(preparation, AgentChangeRefusal):
        raise _proposal_error(preparation)
    return preparation


def _mutation_view(state: WorkflowResult) -> WorkflowState:
    if state is WorkflowConflict.NOT_AUTHORIZED:
        raise _not_allowed()
    if isinstance(state, WorkflowConflict):
        raise _review_conflict()
    return state.model_copy(update={"decided_by": None}) if state.status == "withdrawn" else state
