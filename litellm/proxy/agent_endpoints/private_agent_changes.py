import asyncio
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Final, Literal, TypeAlias
from uuid import uuid4

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
)
from typing_extensions import assert_never

from litellm.litellm_core_utils.url_utils import validate_url
from litellm.proxy.agent_endpoints.agent_writer import (
    AgentDefinition,
    AgentWriter,
    AgentWriterBindingRefusal,
    AgentWriteRefusal,
)
from litellm.proxy.change_requests import (
    AppliedChange,
    ApplyResult,
    PreparedRevision,
    ReviewDecision,
    ReviewedChange,
    StaleReviewedBase,
    Submitter,
    WorkflowConflict,
    WorkflowDatabase,
    WorkflowTransaction,
)

_AgentName: TypeAlias = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
_Limit: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]
_JsonObject: Final = TypeAdapter(dict[str, JsonValue])


class _ProposalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


def _credential_free_destination(url: HttpUrl) -> HttpUrl:
    if url.scheme != "https" or any(part is not None for part in (url.username, url.password, url.query, url.fragment)):
        raise ValueError("Use an HTTPS destination without credentials, a query, or a fragment")
    return url


_Destination: TypeAlias = Annotated[HttpUrl, AfterValidator(_credential_free_destination)]


class _AgentLimits(_ProposalModel):
    rpm_limit: _Limit | None = None
    tpm_limit: _Limit | None = None
    session_rpm_limit: _Limit | None = None
    session_tpm_limit: _Limit | None = None


class PrivateAgentConfig(_AgentLimits):
    name: _AgentName
    url: _Destination

    def agent_definition(self) -> AgentDefinition:
        return AgentDefinition(
            agent_name=self.name,
            agent_card_params={"name": self.name, "url": str(self.url)},
            rpm_limit=self.rpm_limit,
            tpm_limit=self.tpm_limit,
            session_rpm_limit=self.session_rpm_limit,
            session_tpm_limit=self.session_tpm_limit,
        )


class CreatePrivateAgent(_ProposalModel):
    operation: Literal["create"] = "create"
    config: PrivateAgentConfig


class UpdatePrivateAgent(_ProposalModel):
    operation: Literal["update"] = "update"
    agent_id: Annotated[str, Field(min_length=1, max_length=128)]
    config: PrivateAgentConfig


class _AgentConfigPatch(_AgentLimits):
    name: _AgentName | None = None
    url: _Destination | None = None

    @field_validator("name", "url", mode="before")
    @classmethod
    def _reject_clear(cls, value: object) -> object:
        if value is None:
            raise ValueError("An agent name and destination cannot be cleared")
        return value

    def apply_to(self, config: PrivateAgentConfig) -> PrivateAgentConfig:
        return PrivateAgentConfig.model_validate(
            {**config.model_dump(mode="json"), **self.model_dump(mode="json", exclude_unset=True)}
        )


class RevisePrivateAgentCreation(_ProposalModel):
    operation: Literal["create"] = "create"
    config: _AgentConfigPatch


class EditPrivateAgent(_ProposalModel):
    operation: Literal["update"] = "update"
    agent_id: Annotated[str, Field(min_length=1, max_length=128)]
    config: _AgentConfigPatch


class RetirePrivateAgent(_ProposalModel):
    operation: Literal["retire"] = "retire"
    agent_id: Annotated[str, Field(min_length=1, max_length=128)]


PrivateAgentProposal: TypeAlias = Annotated[
    CreatePrivateAgent | UpdatePrivateAgent | RetirePrivateAgent, Field(discriminator="operation")
]
_Proposal: Final[TypeAdapter[PrivateAgentProposal]] = TypeAdapter(PrivateAgentProposal)
PrivateAgentDraft: TypeAlias = Annotated[
    CreatePrivateAgent | EditPrivateAgent | RetirePrivateAgent, Field(discriminator="operation")
]
PrivateAgentRevision: TypeAlias = Annotated[
    RevisePrivateAgentCreation | EditPrivateAgent | RetirePrivateAgent, Field(discriminator="operation")
]


def draft_intent(draft: PrivateAgentDraft) -> Mapping[str, JsonValue]:
    payload: Final = _JsonObject.validate_python(draft.model_dump(mode="json"))
    if isinstance(draft, EditPrivateAgent):
        return {
            **payload,
            "config": _JsonObject.validate_python(draft.config.model_dump(mode="json", exclude_unset=True)),
        }
    return payload


class _ReviewedAgent(_ProposalModel):
    name: _AgentName
    destination_origin: str
    destination_path: str | None = None
    rpm_limit: _Limit | None
    tpm_limit: _Limit | None
    session_rpm_limit: _Limit | None
    session_tpm_limit: _Limit | None

    @classmethod
    def from_config(cls, config: PrivateAgentConfig) -> "_ReviewedAgent":
        host: Final = config.url.host
        port: Final = config.url.port
        return cls(
            name=config.name,
            destination_origin=f"https://{host}" if port == 443 else f"https://{host}:{port}",
            destination_path=config.url.path or "/",
            rpm_limit=config.rpm_limit,
            tpm_limit=config.tpm_limit,
            session_rpm_limit=config.session_rpm_limit,
            session_tpm_limit=config.session_tpm_limit,
        )


class PrivateAgentPreview(_ProposalModel):
    before: _ReviewedAgent | None
    after: _ReviewedAgent | None
    destination_changed: bool
    risk: Literal["low", "high"]
    review_reason: Literal["A proxy administrator must review private agent changes"] = (
        "A proxy administrator must review private agent changes"
    )


class PrivateAgentCheck(_ProposalModel):
    name: Literal["destination_policy"] = "destination_policy"
    result: Literal["passed"] = "passed"
    checked_at: datetime


class _ReviewSnapshot(_ProposalModel):
    preview: PrivateAgentPreview
    base_digest: str | None
    checks: tuple[PrivateAgentCheck, ...] = ()
    edited_fields: tuple[str, ...] | None = None


def review_evidence(revision: PreparedRevision) -> tuple[PrivateAgentPreview, tuple[PrivateAgentCheck, ...]]:
    snapshot: Final = _ReviewSnapshot.model_validate(revision.review_snapshot)
    return snapshot.preview, snapshot.checks


class AgentChangeRefusal(str, Enum):
    NOT_ALLOWED = "not_allowed"
    BASE_UNAVAILABLE = "base_unavailable"


def _edited_fields(snapshot: _ReviewSnapshot) -> frozenset[str]:
    if snapshot.edited_fields is None:
        return frozenset(PrivateAgentConfig.model_fields)
    return frozenset(snapshot.edited_fields)


def _edit_base(
    agent_id: str, live: PrivateAgentConfig, revising: PreparedRevision | None
) -> tuple[PrivateAgentConfig, frozenset[str]] | AgentChangeRefusal:
    if revising is None:
        return live, frozenset()
    prior: Final = _Proposal.validate_python(revising.proposal)
    if not isinstance(prior, UpdatePrivateAgent) or prior.agent_id != agent_id:
        return AgentChangeRefusal.BASE_UNAVAILABLE
    return prior.config, _edited_fields(_ReviewSnapshot.model_validate(revising.review_snapshot))


def _resolve_edit(
    edit: EditPrivateAgent, live: PrivateAgentConfig, revising: PreparedRevision | None
) -> tuple[UpdatePrivateAgent, tuple[str, ...]] | AgentChangeRefusal:
    base: Final = _edit_base(edit.agent_id, live, revising)
    if isinstance(base, AgentChangeRefusal):
        return base
    starting_config, prior_fields = base
    config: Final = edit.config.apply_to(starting_config)
    return UpdatePrivateAgent(agent_id=edit.agent_id, config=config), tuple(
        sorted(prior_fields | edit.config.model_fields_set)
    )


def _revise_creation(
    patch: RevisePrivateAgentCreation, revising: PreparedRevision | None
) -> CreatePrivateAgent | AgentChangeRefusal:
    if revising is None:
        return AgentChangeRefusal.BASE_UNAVAILABLE
    prior: Final = _Proposal.validate_python(revising.proposal)
    if not isinstance(prior, CreatePrivateAgent):
        return AgentChangeRefusal.BASE_UNAVAILABLE
    return CreatePrivateAgent(config=patch.config.apply_to(prior.config))


def _review_proposal(
    draft: PrivateAgentProposal | PrivateAgentRevision,
    live: PrivateAgentConfig | None,
    revising: PreparedRevision | None,
) -> tuple[PrivateAgentProposal, tuple[str, ...] | None] | AgentChangeRefusal:
    if isinstance(draft, RevisePrivateAgentCreation):
        creation: Final = _revise_creation(draft, revising)
        return creation if isinstance(creation, AgentChangeRefusal) else (creation, None)
    if not isinstance(draft, EditPrivateAgent):
        return draft, None
    if live is None:
        return AgentChangeRefusal.BASE_UNAVAILABLE
    return _resolve_edit(draft, live, revising)


def _rebase_draft(previous: PreparedRevision) -> PrivateAgentDraft:
    proposal: Final = _Proposal.validate_python(previous.proposal)
    if not isinstance(proposal, UpdatePrivateAgent):
        return proposal
    snapshot: Final = _ReviewSnapshot.model_validate(previous.review_snapshot)
    patch: Final = _AgentConfigPatch.model_validate(
        proposal.config.model_dump(mode="json", include=set(_edited_fields(snapshot)))
    )
    return EditPrivateAgent(agent_id=proposal.agent_id, config=patch)


class _LiveAgent(_ProposalModel):
    config_version: int
    config: PrivateAgentConfig
    configuration_json: str = Field(repr=False)

    def digest(self) -> str:
        return hashlib.sha256(self.configuration_json.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class AgentPublicationPolicy:
    """Only allowlist destinations whose host and path are safe to show in a review."""

    destinations: frozenset[str]
    reserved_names: frozenset[str] = frozenset()

    def allows(self, config: PrivateAgentConfig) -> bool:
        return str(config.url) in self.destinations and config.name not in self.reserved_names


@dataclass(frozen=True, slots=True)
class AgentApprovalCheck:
    proposal: PrivateAgentProposal
    policy: AgentPublicationPolicy


_LIVE_AGENT: Final = """
SELECT g.config_version,
       jsonb_build_object('name', a.agent_name, 'url', a.agent_card_params->'url',
                          'rpm_limit', a.rpm_limit, 'tpm_limit', a.tpm_limit,
                          'session_rpm_limit', a.session_rpm_limit, 'session_tpm_limit', a.session_tpm_limit) AS config,
       (to_jsonb(a) - ARRAY['spend','created_at','created_by','updated_at','updated_by'])::text AS configuration_json
FROM "LiteLLM_GovernedAgent" g JOIN "LiteLLM_AgentsTable" a USING (agent_id)
WHERE g.owner_team_id = $1 AND g.agent_id = $2 AND g.retired_at IS NULL AND a.enabled AND NOT a.identity_managed
  AND COALESCE(a.static_headers, '{}'::jsonb) = '{}'::jsonb AND cardinality(a.extra_headers) = 0
  AND COALESCE(a.litellm_params, '{}'::jsonb) = '{}'::jsonb
  AND a.agent_card_params = jsonb_build_object('name', a.agent_name, 'url', a.agent_card_params->'url')
  AND cardinality(a.agent_access_groups) = 0 AND cardinality(a.access_group_ids) = 0
  AND a.object_permission_id IS NULL AND a.kill_switch IS NULL AND a.execution_mode = 'autonomous'
"""

_INSERT_GOVERNED_AGENT: Final = """
INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version) VALUES ($1, $2, 1)
"""

_INSERT_TEAM_GRANT: Final = """
INSERT INTO "LiteLLM_GovernedAgentTeamGrant" (agent_id, team_id) VALUES ($1, $2)
"""

_REMOVE_TEAM_GRANT: Final = """
DELETE FROM "LiteLLM_GovernedAgentTeamGrant" WHERE agent_id = $1 AND team_id = $2
"""

_ADVANCE_VERSION: Final = """
UPDATE "LiteLLM_GovernedAgent"
SET config_version = config_version + 1, retired_at = CASE WHEN $3::boolean THEN CURRENT_TIMESTAMP END
WHERE agent_id = $1 AND config_version = $2
"""

_LOCK_TEAM: Final = """
SELECT blocked, members_with_roles FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR SHARE
"""
_LOCK_KEY: Final = """
SELECT key_id FROM "LiteLLM_VerificationToken"
WHERE key_id = $1 AND team_id = $2 AND user_id IS NULL AND agent_id IS NULL AND project_id IS NULL
  AND blocked IS NOT TRUE AND (expires IS NULL OR expires > clock_timestamp())
FOR SHARE
"""
_LOCK_REVIEWER: Final = """
SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 AND user_role = 'proxy_admin' FOR SHARE
"""
_LOCK_AUTHOR: Final = """
SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR SHARE
"""


class _Member(BaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: str | None = None


_Roster: Final = TypeAdapter(tuple[_Member, ...])


async def can_submit_agent_change(tx: WorkflowTransaction, team_id: str, actor: Submitter) -> bool:
    team: Final = await tx.query_raw(_LOCK_TEAM, team_id)
    if not team or team[0]["blocked"] is not False:
        return False
    if actor.kind == "key":
        return bool(await tx.query_raw(_LOCK_KEY, actor.id, team_id))
    raw_roster: Final = team[0]["members_with_roles"]
    try:
        roster: Final = () if raw_roster == {} else _Roster.validate_python(raw_roster)
    except ValidationError:
        return False
    return any(member.user_id == actor.id for member in roster) and bool(await tx.query_raw(_LOCK_AUTHOR, actor.id))


async def can_review_agent_change(tx: WorkflowTransaction, user_id: str) -> bool:
    return bool(await tx.query_raw(_LOCK_REVIEWER, user_id))


async def _live_agent(tx: WorkflowTransaction, team_id: str, agent_id: str, *, for_update: bool) -> _LiveAgent | None:
    rows: Final = await tx.query_raw(
        _LIVE_AGENT + " FOR UPDATE OF g, a" if for_update else _LIVE_AGENT, team_id, agent_id
    )
    if not rows:
        return None
    try:
        return _LiveAgent.model_validate(rows[0])
    except ValidationError:
        return None


class PrivateAgentChanges:
    """Prepare and apply private proposals; the workflow owns commits, revisions, and events."""

    def __init__(self, database: WorkflowDatabase, policy: Callable[[], AgentPublicationPolicy]) -> None:
        self._database = database
        self._policy = policy

    async def prepare(
        self,
        team_id: str,
        actor: Submitter,
        proposal: PrivateAgentProposal | PrivateAgentRevision,
        *,
        revising: PreparedRevision | None = None,
    ) -> tuple[PreparedRevision, PrivateAgentPreview] | AgentChangeRefusal:
        """Build a review snapshot of an eligible target without changing serving state."""
        policy: Final = self._policy()
        async with self._database.tx() as tx:
            if not await can_submit_agent_change(tx, team_id, actor):
                return AgentChangeRefusal.NOT_ALLOWED
            live: Final = (
                None
                if proposal.operation == "create"
                else await _live_agent(tx, team_id, proposal.agent_id, for_update=False)
            )
            if proposal.operation != "create" and live is None:
                return AgentChangeRefusal.BASE_UNAVAILABLE
        base_version: Final = live.config_version if live is not None else None
        base_digest: Final = live.digest() if live is not None else None
        if revising is not None:
            reviewed: Final = _ReviewSnapshot.model_validate(revising.review_snapshot)
            if (base_version, base_digest) != (revising.base_version, reviewed.base_digest):
                return AgentChangeRefusal.BASE_UNAVAILABLE
        review: Final = _review_proposal(proposal, live.config if live is not None else None, revising)
        if isinstance(review, AgentChangeRefusal):
            return review
        reviewed_proposal, edited_fields = review
        after: Final = None if isinstance(reviewed_proposal, RetirePrivateAgent) else reviewed_proposal.config
        if after is not None and not policy.allows(after):
            return AgentChangeRefusal.NOT_ALLOWED
        checks: Final = () if after is None else (PrivateAgentCheck(checked_at=datetime.now(timezone.utc)),)
        before: Final = live.config if live is not None and str(live.config.url) in policy.destinations else None
        destination_changed: Final = (live.config.url if live is not None else None) != (
            after.url if after is not None else None
        )
        preview: Final = PrivateAgentPreview(
            before=_ReviewedAgent.from_config(before) if before is not None else None,
            after=_ReviewedAgent.from_config(after) if after is not None else None,
            destination_changed=destination_changed,
            risk="low"
            if before is not None and after is not None and (before.name, before.url) == (after.name, after.url)
            else "high",
        )
        snapshot: Final = _ReviewSnapshot(
            preview=preview, base_digest=base_digest, checks=checks, edited_fields=edited_fields
        )
        return (
            PreparedRevision(
                base_version=base_version,
                proposal=_JsonObject.validate_python(reviewed_proposal.model_dump(mode="json")),
                review_snapshot=_JsonObject.validate_python(snapshot.model_dump(mode="json")),
            ),
            preview,
        )

    async def prepare_rebase(
        self, team_id: str, actor: Submitter, previous: PreparedRevision
    ) -> tuple[PreparedRevision, PrivateAgentPreview] | AgentChangeRefusal:
        """Apply only the author's explicit edits to the current live configuration."""
        return await self.prepare(team_id, actor, _rebase_draft(previous))

    async def check_approval(self, change: ReviewedChange) -> AgentApprovalCheck | AgentChangeRefusal:
        """Validate the reviewed destination outside the write transaction, with a bounded wait."""
        proposal: Final = _Proposal.validate_python(change.revision.proposal)
        policy: Final = self._policy()
        if not isinstance(proposal, RetirePrivateAgent):
            if not policy.allows(proposal.config):
                return AgentChangeRefusal.NOT_ALLOWED
            try:
                await asyncio.wait_for(asyncio.to_thread(validate_url, str(proposal.config.url)), timeout=3)
            except (ValueError, asyncio.TimeoutError):
                return AgentChangeRefusal.NOT_ALLOWED
        return AgentApprovalCheck(proposal, policy)

    async def apply(
        self, tx: WorkflowTransaction, change: ReviewedChange, decision: ReviewDecision, check: AgentApprovalCheck
    ) -> ApplyResult:
        """Apply only the checked revision in the workflow transaction."""
        from prisma import Prisma

        if not isinstance(tx, Prisma):
            raise TypeError("Private agent changes require a Prisma transaction")
        writer: Final = AgentWriter.bind(tx, actor_id=decision.user_id)
        if isinstance(writer, AgentWriterBindingRefusal):
            raise TypeError("Private agent changes require an active transaction and an audit actor")
        proposal: Final = _Proposal.validate_python(change.revision.proposal)
        if (change.resource_type, change.operation) != ("agent", proposal.operation):
            return WorkflowConflict.NOT_AUTHORIZED
        if (proposal, self._policy()) != (check.proposal, check.policy):
            return WorkflowConflict.NOT_AUTHORIZED
        author: Final = Submitter(kind=change.submitter_kind, id=change.submitter_id)
        if not await can_submit_agent_change(tx, change.team_id, author):
            return WorkflowConflict.NOT_AUTHORIZED
        if not await can_review_agent_change(tx, decision.user_id):
            return WorkflowConflict.NOT_AUTHORIZED
        if change.submitter_kind == "user" and change.submitter_id == decision.user_id:
            return WorkflowConflict.NOT_AUTHORIZED
        match proposal:
            case CreatePrivateAgent(config=config):
                if change.resource_id is not None or change.revision.base_version is not None:
                    return WorkflowConflict.NOT_AUTHORIZED
                write: Final = await writer.create(str(uuid4()), config.agent_definition())
                if write is AgentWriteRefusal.NAME_CONFLICT:
                    return StaleReviewedBase()
                if isinstance(write, AgentWriteRefusal):
                    raise TypeError("Agent writer refused a validated create")
                await tx.execute_raw(_INSERT_GOVERNED_AGENT, write.agent_id, change.team_id)
                await tx.execute_raw(_INSERT_TEAM_GRANT, write.agent_id, change.team_id)
                return AppliedChange(resource_id=write.agent_id, audit_id=write.audit_id)
            case UpdatePrivateAgent() | RetirePrivateAgent():
                return await self._update(tx, writer, change, proposal)
            case _:
                assert_never(proposal)

    async def _update(
        self,
        tx: WorkflowTransaction,
        writer: AgentWriter,
        change: ReviewedChange,
        proposal: UpdatePrivateAgent | RetirePrivateAgent,
    ) -> ApplyResult:
        if change.resource_id != proposal.agent_id:
            return WorkflowConflict.NOT_AUTHORIZED
        snapshot: Final = _ReviewSnapshot.model_validate(change.revision.review_snapshot)
        live: Final = await _live_agent(tx, change.team_id, proposal.agent_id, for_update=True)
        if live is None or (live.config_version, live.digest()) != (change.revision.base_version, snapshot.base_digest):
            return StaleReviewedBase()
        retiring: Final = isinstance(proposal, RetirePrivateAgent)
        write: Final = (
            await writer.replace(proposal.agent_id, proposal.config.agent_definition())
            if isinstance(proposal, UpdatePrivateAgent)
            else await writer.retire(proposal.agent_id)
        )
        if write is AgentWriteRefusal.NAME_CONFLICT:
            return StaleReviewedBase()
        if isinstance(write, AgentWriteRefusal):
            raise TypeError("Agent writer refused a locked, validated update")
        if await tx.execute_raw(_ADVANCE_VERSION, proposal.agent_id, live.config_version, retiring) != 1:
            return StaleReviewedBase()
        if retiring:
            await tx.execute_raw(_REMOVE_TEAM_GRANT, proposal.agent_id, change.team_id)
        return AppliedChange(resource_id=write.agent_id, audit_id=write.audit_id)
