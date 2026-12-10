from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from typing_extensions import LiteralString

from litellm.proxy._types import LitellmTableNames
from litellm.proxy.a2a.agent_card import merge_agent_card, normalize_protocol_version
from litellm.proxy.db.db_span import db_span

if TYPE_CHECKING:
    from prisma.types import LiteLLM_AgentsTableUpdateManyMutationInput, LiteLLM_AgentsTableWhereInput


class _AgentRows(Protocol):
    async def update_many(
        self, data: LiteLLM_AgentsTableUpdateManyMutationInput, where: LiteLLM_AgentsTableWhereInput
    ) -> int: ...


class _AgentTransaction(Protocol):
    @property
    def litellm_agentstable(self) -> _AgentRows: ...

    def is_transaction(self) -> bool: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class _AgentFields(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    agent_card_params: Mapping[str, JsonValue] = Field(default_factory=dict, repr=False)
    litellm_params: Mapping[str, JsonValue] = Field(default_factory=dict, repr=False)
    static_headers: Mapping[str, str] = Field(default_factory=dict, repr=False)
    extra_headers: Sequence[str] = Field(default=(), repr=False)
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    session_rpm_limit: int | None = None
    session_tpm_limit: int | None = None


class AgentPatch(_AgentFields):
    agent_name: str = Field(default="", min_length=1)


class AgentDefinition(_AgentFields):
    agent_name: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class AgentWrite:
    agent_id: str
    audit_id: str


class AgentWriteRefusal(str, Enum):
    NAME_CONFLICT = "name_conflict"
    IDENTITY_CONFLICT = "identity_conflict"
    NOT_WRITABLE = "not_writable"
    EMPTY_PATCH = "empty_patch"
    UNSUPPORTED_CARD_VERSION = "unsupported_card_version"


class AgentWriterBindingRefusal(str, Enum):
    TRANSACTION_REQUIRED = "transaction_required"
    ACTOR_REQUIRED = "actor_required"
    PROXY_BASE_URL_REQUIRED = "proxy_base_url_required"


AgentWriteResult: TypeAlias = AgentWrite | AgentWriteRefusal


class _AgentAuditSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    rpm_limit: int | None
    tpm_limit: int | None
    session_rpm_limit: int | None
    session_tpm_limit: int | None
    has_agent_card: bool
    has_litellm_params: bool
    has_static_headers: bool
    has_extra_headers: bool


class _AgentAuditUpdate(_AgentAuditSnapshot):
    changed_fields: tuple[str, ...]


_AUDIT_COLUMNS: Final = """
agent.enabled, agent.rpm_limit, agent.tpm_limit, agent.session_rpm_limit, agent.session_tpm_limit,
COALESCE(agent.agent_card_params <> '{}'::jsonb, false) AS has_agent_card,
COALESCE(agent.litellm_params <> '{}'::jsonb, false) AS has_litellm_params,
COALESCE(agent.static_headers <> '{}'::jsonb, false) AS has_static_headers,
COALESCE(cardinality(agent.extra_headers) > 0, false) AS has_extra_headers
"""

_LOCK_AGENT: Final = f"""
SELECT agent_name, {_AUDIT_COLUMNS}
FROM "LiteLLM_AgentsTable" AS agent
WHERE agent_id = $1 AND NOT identity_managed AND enabled
FOR UPDATE
"""

_CREATE_AGENT: Final = f"""
INSERT INTO "LiteLLM_AgentsTable" AS agent (
    agent_id, agent_name, agent_card_params, litellm_params, static_headers, extra_headers,
    rpm_limit, tpm_limit, session_rpm_limit, session_tpm_limit, created_by, updated_by, updated_at
)
SELECT $1, p.agent_name, p.agent_card_params, p.litellm_params, p.static_headers, p.extra_headers,
       p.rpm_limit, p.tpm_limit, p.session_rpm_limit, p.session_tpm_limit, $3, $3, CURRENT_TIMESTAMP
FROM jsonb_populate_record(NULL::"LiteLLM_AgentsTable", $2::jsonb) AS p
ON CONFLICT DO NOTHING
RETURNING {_AUDIT_COLUMNS}
"""

_AGENT_EXISTS: Final = 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = $1'

_UPDATE_AGENT: Final = f"""
UPDATE "LiteLLM_AgentsTable" AS agent SET
    (agent_card_params, litellm_params, static_headers, extra_headers, rpm_limit, tpm_limit,
     session_rpm_limit, session_tpm_limit, enabled) =
    (p.agent_card_params, p.litellm_params, p.static_headers, p.extra_headers,
     p.rpm_limit, p.tpm_limit, p.session_rpm_limit, p.session_tpm_limit, p.enabled),
    updated_by = $3,
    updated_at = CURRENT_TIMESTAMP
FROM "LiteLLM_AgentsTable" AS prior
CROSS JOIN LATERAL jsonb_populate_record(prior, $2::jsonb) AS p
WHERE agent.agent_id = $1 AND prior.agent_id = agent.agent_id
RETURNING {_AUDIT_COLUMNS}, array_remove(ARRAY[
    CASE WHEN $4::boolean THEN 'agent_name' END,
    CASE WHEN agent.agent_card_params IS DISTINCT FROM prior.agent_card_params THEN 'agent_card_params' END,
    CASE WHEN agent.litellm_params IS DISTINCT FROM prior.litellm_params THEN 'litellm_params' END,
    CASE WHEN agent.static_headers IS DISTINCT FROM prior.static_headers THEN 'static_headers' END,
    CASE WHEN agent.extra_headers IS DISTINCT FROM prior.extra_headers THEN 'extra_headers' END,
    CASE WHEN agent.rpm_limit IS DISTINCT FROM prior.rpm_limit THEN 'rpm_limit' END,
    CASE WHEN agent.tpm_limit IS DISTINCT FROM prior.tpm_limit THEN 'tpm_limit' END,
    CASE WHEN agent.session_rpm_limit IS DISTINCT FROM prior.session_rpm_limit THEN 'session_rpm_limit' END,
    CASE WHEN agent.session_tpm_limit IS DISTINCT FROM prior.session_tpm_limit THEN 'session_tpm_limit' END,
    CASE WHEN agent.enabled IS DISTINCT FROM prior.enabled THEN 'enabled' END
], NULL) AS changed_fields
"""

_INSERT_AUDIT: Final = """
INSERT INTO "LiteLLM_AuditLog" (id, changed_by, action, table_name, object_id, before_value, updated_values)
VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb)
"""


class _PrismaUniqueTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    target: tuple[str, ...]


class _PrismaUniqueError(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    meta: _PrismaUniqueTarget


def _is_agent_name_violation(error: Exception) -> bool:
    try:
        target: Final = _PrismaUniqueError.model_validate(error).meta.target
    except ValidationError:
        return False
    return target == ("agent_name",)


async def _rename(tx: _AgentTransaction, agent_id: str, name: str) -> AgentWriteRefusal | None:
    from prisma.errors import UniqueViolationError

    async with db_span("update_many", "LiteLLM_AgentsTable"):
        await tx.execute_raw("SAVEPOINT agent_writer_rename")
        try:
            await tx.litellm_agentstable.update_many(data={"agent_name": name}, where={"agent_id": agent_id})
        except UniqueViolationError as error:
            if not _is_agent_name_violation(error):
                raise
            await tx.execute_raw("ROLLBACK TO SAVEPOINT agent_writer_rename")
            await tx.execute_raw("RELEASE SAVEPOINT agent_writer_rename")
            return AgentWriteRefusal.NAME_CONFLICT
        await tx.execute_raw("RELEASE SAVEPOINT agent_writer_rename")
        return None


@dataclass(frozen=True, slots=True)
class _WriterScope:
    tx: _AgentTransaction
    actor_id: str
    proxy_base_url: str


def _agent_payload(
    values: AgentDefinition | AgentPatch | None, *, agent_id: str, agent_name: str | None, proxy_base_url: str
) -> str | AgentWriteRefusal:
    if values is None:
        return '{"enabled":false}'
    patch: Final = isinstance(values, AgentPatch)
    card: Final = values.agent_card_params
    if not card:
        return values.model_dump_json(exclude_unset=patch)
    version: Final = card.get("protocolVersion")
    if version is not None and normalize_protocol_version(version) is None:
        return AgentWriteRefusal.UNSUPPORTED_CARD_VERSION
    name: Final = card.get("name")
    normalized: Final = values.model_copy(
        update={
            "agent_card_params": merge_agent_card(
                card,
                proxy_url=f"{proxy_base_url}/a2a/{agent_id}",
                proxy_base_url=proxy_base_url,
                name=name if isinstance(name, str) and name else agent_name,
            )
        }
    )
    return normalized.model_dump_json(exclude_unset=patch)


class AgentWriter:
    """Write unmanaged agents and their audit rows in the caller's primary transaction.

    The caller supplies the trusted public proxy URL and owns authorization,
    destination checks, commit, and any after-commit cache work. Expected refusals
    leave the transaction usable and add no audit. Let unexpected errors roll it back.
    """

    def __init__(self, scope: _WriterScope) -> None:
        self._tx = scope.tx
        self._actor_id = scope.actor_id
        self._proxy_base_url = scope.proxy_base_url

    @classmethod
    def bind(
        cls, tx: _AgentTransaction, *, actor_id: str, proxy_base_url: str
    ) -> AgentWriter | AgentWriterBindingRefusal:
        if not tx.is_transaction():
            return AgentWriterBindingRefusal.TRANSACTION_REQUIRED
        if not actor_id:
            return AgentWriterBindingRefusal.ACTOR_REQUIRED
        base_url: Final = proxy_base_url.rstrip("/")
        if not base_url:
            return AgentWriterBindingRefusal.PROXY_BASE_URL_REQUIRED
        return cls(_WriterScope(tx, actor_id, base_url))

    async def create(self, agent_id: str, definition: AgentDefinition) -> AgentWriteResult:
        payload: Final = _agent_payload(
            definition,
            agent_id=agent_id,
            agent_name=definition.agent_name,
            proxy_base_url=self._proxy_base_url,
        )
        if isinstance(payload, AgentWriteRefusal):
            return payload
        after: Final = await self._tx.query_raw(_CREATE_AGENT, agent_id, payload, self._actor_id)
        if not after:
            identity_exists: Final = await self._tx.query_raw(_AGENT_EXISTS, agent_id)
            return AgentWriteRefusal.IDENTITY_CONFLICT if identity_exists else AgentWriteRefusal.NAME_CONFLICT
        return await self._audit(agent_id, "create", None, _AgentAuditSnapshot.model_validate(after[0]))

    async def replace(self, agent_id: str, definition: AgentDefinition) -> AgentWriteResult:
        """Replace the writable definition, resetting omitted fields to their defaults."""
        return await self._update(agent_id, definition)

    async def patch(self, agent_id: str, patch: AgentPatch) -> AgentWriteResult:
        """Set only supplied fields, including explicit nulls for limits."""
        if not patch.model_fields_set:
            return AgentWriteRefusal.EMPTY_PATCH
        return await self._update(agent_id, patch)

    async def retire(self, agent_id: str) -> AgentWriteResult:
        """Disable the row, retaining the identity and its reserved name."""
        return await self._update(agent_id, None)

    async def _update(self, agent_id: str, changes: AgentDefinition | AgentPatch | None) -> AgentWriteResult:
        before: Final = await self._tx.query_raw(_LOCK_AGENT, agent_id)
        if not before:
            return AgentWriteRefusal.NOT_WRITABLE
        stored_name: Final = before[0]["agent_name"]
        name: Final = (changes.agent_name or None) if changes is not None else None
        name_changed: Final = name is not None and name != stored_name
        payload: Final = _agent_payload(
            changes,
            agent_id=agent_id,
            agent_name=name or (stored_name if isinstance(stored_name, str) else None),
            proxy_base_url=self._proxy_base_url,
        )
        if isinstance(payload, AgentWriteRefusal):
            return payload
        if name_changed and name is not None:
            refusal: Final = await _rename(self._tx, agent_id, name)
            if refusal is not None:
                return refusal
        after: Final = await self._tx.query_raw(_UPDATE_AGENT, agent_id, payload, self._actor_id, name_changed)
        return await self._audit(
            agent_id,
            "delete" if changes is None else "update",
            _AgentAuditSnapshot.model_validate(before[0]),
            _AgentAuditUpdate.model_validate(after[0]),
        )

    async def _audit(
        self,
        agent_id: str,
        action: Literal["create", "update", "delete"],
        before: _AgentAuditSnapshot | None,
        after: _AgentAuditSnapshot,
    ) -> AgentWrite:
        audit_id: Final = str(uuid4())
        await self._tx.execute_raw(
            _INSERT_AUDIT,
            audit_id,
            self._actor_id,
            action,
            LitellmTableNames.AGENT_TABLE_NAME.value,
            agent_id,
            before.model_dump_json() if before is not None else None,
            after.model_dump_json(),
        )
        return AgentWrite(agent_id, audit_id)
