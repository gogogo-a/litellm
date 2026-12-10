import asyncio
import os
import sys
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final, Literal

import psycopg
import pytest
from fastapi import HTTPException
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from pydantic import JsonValue

from litellm.proxy.agent_endpoints.agent_writer import (
    AgentDefinition,
    AgentPatch,
    AgentWrite,
    AgentWriter,
    AgentWriterBindingRefusal,
    AgentWriteRefusal,
    AgentWriteResult,
)
from litellm.proxy.deps.database import DatabaseDep
from tests.integration._support.client import JSON_OBJECT, Gateway, eventually
from tests.integration._support.database import read_rows, scratch_database
from tests.integration._support.prisma_clients import connected_prisma, connected_proxy_prisma
from tests.integration._support.process import OwnedState, owned_proxy

_TX_TIMEOUT: Final = timedelta(seconds=30)
_PROXY_BASE_URL: Final = "https://proxy.example.test/"


def _bound(binding: AgentWriter | AgentWriterBindingRefusal) -> AgentWriter:
    assert isinstance(binding, AgentWriter), binding
    return binding


def _write(result: AgentWriteResult) -> AgentWrite:
    assert isinstance(result, AgentWrite), result
    return result


@pytest.fixture(scope="module")
def agent_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy/schema.prisma"
    with scratch_database("agent_writer") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url


@pytest.fixture
def writer_database(agent_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", agent_database)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    return agent_database


@pytest.mark.asyncio
async def test_agent_writer_refuses_autocommit_client(writer_database: str) -> None:
    async with connected_prisma(writer_database) as client:
        assert (
            AgentWriter.bind(client, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)
            is AgentWriterBindingRefusal.TRANSACTION_REQUIRED
        )


@pytest.mark.asyncio
async def test_agent_writer_refuses_missing_audit_actor_or_proxy_url(writer_database: str) -> None:
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            assert (
                AgentWriter.bind(tx, actor_id="", proxy_base_url=_PROXY_BASE_URL)
                is AgentWriterBindingRefusal.ACTOR_REQUIRED
            )
            assert (
                AgentWriter.bind(tx, actor_id="admin", proxy_base_url="")
                is AgentWriterBindingRefusal.PROXY_BASE_URL_REQUIRED
            )


@pytest.mark.asyncio
async def test_agent_writes_commit_with_safe_audit_and_preserve_patch_omissions(writer_database: str) -> None:
    definition: Final = AgentDefinition(
        agent_name="finance-helper",
        agent_card_params={"description": "plain text can contain confidential material"},
        litellm_params={"providers": [{"api_key": "fake-private-marker"}]},
        static_headers={"trace-header": "fake-header-marker"},
        extra_headers=["trace-header"],
        rpm_limit=40,
        tpm_limit=50,
    )
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            created: Final = await _bound(
                AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)
            ).create("finance", definition)
        async with client.tx() as tx:
            patched: Final = await _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)).patch(
                "finance", AgentPatch(rpm_limit=None)
            )
        with psycopg.connect(writer_database) as db:
            assert db.execute(
                "SELECT rpm_limit, tpm_limit, litellm_params, static_headers, extra_headers "
                'FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
                ("finance",),
            ).fetchone() == (None, 50, definition.litellm_params, definition.static_headers, definition.extra_headers)
        async with client.tx() as tx:
            replaced: Final = await _bound(
                AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)
            ).replace("finance", AgentDefinition(agent_name="renamed-helper", session_tpm_limit=70))
        async with client.tx() as tx:
            retired: Final = await _bound(
                AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)
            ).retire("finance")
    audit_ids: Final = [_write(result).audit_id for result in (created, patched, replaced, retired)]

    created_snapshot: Final = {
        "enabled": True,
        "rpm_limit": 40,
        "tpm_limit": 50,
        "session_rpm_limit": None,
        "session_tpm_limit": None,
        "has_agent_card": True,
        "has_litellm_params": True,
        "has_static_headers": True,
        "has_extra_headers": True,
    }
    patched_snapshot: Final = {**created_snapshot, "rpm_limit": None}
    replaced_snapshot: Final = {
        **patched_snapshot,
        "tpm_limit": None,
        "session_tpm_limit": 70,
        "has_agent_card": False,
        "has_litellm_params": False,
        "has_static_headers": False,
        "has_extra_headers": False,
    }
    with psycopg.connect(writer_database) as db:
        assert db.execute(
            "SELECT enabled, agent_name, agent_card_params, litellm_params, static_headers, extra_headers "
            'FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            ("finance",),
        ).fetchone() == (False, "renamed-helper", {}, {}, {}, [])
        assert db.execute(
            "SELECT id, changed_by, changed_by_api_key, action, table_name, before_value, updated_values "
            'FROM "LiteLLM_AuditLog" WHERE object_id = %s ORDER BY array_position(%s, id)',
            ("finance", audit_ids),
        ).fetchall() == [
            (audit_ids[0], "admin", "", "create", "LiteLLM_AgentsTable", None, created_snapshot),
            (
                audit_ids[1],
                "admin",
                "",
                "update",
                "LiteLLM_AgentsTable",
                created_snapshot,
                {**patched_snapshot, "changed_fields": ["rpm_limit"]},
            ),
            (
                audit_ids[2],
                "admin",
                "",
                "update",
                "LiteLLM_AgentsTable",
                patched_snapshot,
                {
                    **replaced_snapshot,
                    "changed_fields": [
                        "agent_name",
                        "agent_card_params",
                        "litellm_params",
                        "static_headers",
                        "extra_headers",
                        "tpm_limit",
                        "session_tpm_limit",
                    ],
                },
            ),
            (
                audit_ids[3],
                "admin",
                "",
                "delete",
                "LiteLLM_AgentsTable",
                replaced_snapshot,
                {**replaced_snapshot, "enabled": False, "changed_fields": ["enabled"]},
            ),
        ]


@pytest.mark.asyncio
async def test_refused_audit_undoes_create_rename_and_retire(writer_database: str) -> None:
    from prisma.errors import RawQueryError

    definition: Final = AgentDefinition(agent_name="rollbacks")
    async with connected_proxy_prisma(writer_database) as client:
        async with client.tx() as tx:
            await _bound(AgentWriter.bind(tx, actor_id="normal-actor", proxy_base_url=_PROXY_BASE_URL)).create(
                "keep-enabled", definition
            )
        with psycopg.connect(writer_database, autocommit=True) as db:
            db.execute(
                """ALTER TABLE "LiteLLM_AuditLog"
                   ADD CONSTRAINT refuse_test_actor CHECK (changed_by <> 'refused-actor')"""
            )
            try:
                with pytest.raises(RawQueryError, match="refuse_test_actor"):
                    async with client.tx() as tx:
                        await _bound(
                            AgentWriter.bind(tx, actor_id="refused-actor", proxy_base_url=_PROXY_BASE_URL)
                        ).create("not-created", AgentDefinition(agent_name="not-created"))
                with pytest.raises(RawQueryError, match="refuse_test_actor"):
                    async with client.tx() as tx:
                        await _bound(
                            AgentWriter.bind(tx, actor_id="refused-actor", proxy_base_url=_PROXY_BASE_URL)
                        ).retire("keep-enabled")
                with pytest.raises(RawQueryError, match="refuse_test_actor"):
                    async with client.tx() as tx:
                        await _bound(
                            AgentWriter.bind(tx, actor_id="refused-actor", proxy_base_url=_PROXY_BASE_URL)
                        ).patch("keep-enabled", AgentPatch(agent_name="not-renamed"))
                assert db.execute(
                    'SELECT agent_id, enabled, agent_name FROM "LiteLLM_AgentsTable" WHERE agent_id = ANY(%s)',
                    (["not-created", "keep-enabled"],),
                ).fetchall() == [("keep-enabled", True, definition.agent_name)]
                assert db.execute(
                    'SELECT object_id, action FROM "LiteLLM_AuditLog" WHERE object_id = ANY(%s)',
                    (["not-created", "keep-enabled"],),
                ).fetchall() == [("keep-enabled", "create")]
            finally:
                db.execute('ALTER TABLE "LiteLLM_AuditLog" DROP CONSTRAINT refuse_test_actor')


@pytest.mark.asyncio
async def test_create_retry_after_rename_keeps_the_transaction_usable(writer_database: str) -> None:
    definition: Final = AgentDefinition(agent_name="original-retry-name")
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            _write(await writer.create("retry-identity", definition))
            _write(await writer.patch("retry-identity", AgentPatch(agent_name="new-retry-name")))
        async with client.tx() as tx:
            retry: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            assert await retry.create("retry-identity", definition) is AgentWriteRefusal.IDENTITY_CONFLICT
            _write(await retry.create("replacement-identity", definition))
    assert read_rows(
        'SELECT object_id, action FROM "LiteLLM_AuditLog" WHERE object_id IN (%s, %s) ORDER BY object_id, action',
        ("retry-identity", "replacement-identity"),
        database_url=writer_database,
    ) == [
        {"object_id": "replacement-identity", "action": "create"},
        {"object_id": "retry-identity", "action": "create"},
        {"object_id": "retry-identity", "action": "update"},
    ]


@pytest.mark.asyncio
async def test_agent_audit_identifies_changed_fields_without_their_values(writer_database: str) -> None:
    headers: Final = {"internal-header-name": "old-private-marker"}
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            _write(await writer.create("audited-agent", AgentDefinition(agent_name="old-name", static_headers=headers)))
            changed: Final = _write(
                await writer.patch(
                    "audited-agent", AgentPatch(agent_name="new-name", static_headers={"other-header": "new-marker"})
                )
            )
            unchanged: Final = _write(await writer.patch("audited-agent", AgentPatch(agent_name="new-name")))
    assert read_rows(
        'SELECT updated_values FROM "LiteLLM_AuditLog" WHERE id IN (%s, %s) ORDER BY (id = %s) DESC',
        (changed.audit_id, unchanged.audit_id, changed.audit_id),
        database_url=writer_database,
    ) == [
        {
            "updated_values": {
                "enabled": True,
                "rpm_limit": None,
                "tpm_limit": None,
                "session_rpm_limit": None,
                "session_tpm_limit": None,
                "has_agent_card": False,
                "has_litellm_params": False,
                "has_static_headers": True,
                "has_extra_headers": False,
                "changed_fields": ["agent_name", "static_headers"],
            },
        },
        {
            "updated_values": {
                "enabled": True,
                "rpm_limit": None,
                "tpm_limit": None,
                "session_rpm_limit": None,
                "session_tpm_limit": None,
                "has_agent_card": False,
                "has_litellm_params": False,
                "has_static_headers": True,
                "has_extra_headers": False,
                "changed_fields": [],
            },
        },
    ]


@pytest.mark.asyncio
async def test_supplied_agent_cards_use_proxy_interfaces_and_security(writer_database: str) -> None:
    card: Final = {"url": "https://agent.example.test/api", "protocolVersion": "0.3.0"}
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            invalid: Final = AgentDefinition(agent_name="bad-protocol", agent_card_params={"protocolVersion": "7.0"})
            assert await writer.create("bad-protocol", invalid) is AgentWriteRefusal.UNSUPPORTED_CARD_VERSION
            _write(
                await writer.create("card-agent", AgentDefinition(agent_name="default-name", agent_card_params=card))
            )
            assert await writer.replace("card-agent", invalid) is AgentWriteRefusal.UNSUPPORTED_CARD_VERSION
            _write(await writer.patch("card-agent", AgentPatch(agent_card_params={**card, "name": "custom-name"})))
    with psycopg.connect(writer_database) as db:
        assert db.execute(
            "SELECT agent_card_params->>'url', agent_card_params->>'name', "
            "agent_card_params->'supportedInterfaces', agent_card_params->'security' "
            'FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            ("card-agent",),
        ).fetchone() == (
            card["url"],
            "custom-name",
            [
                {
                    "url": "https://proxy.example.test/a2a/card-agent",
                    "protocolBinding": "JSONRPC",
                    "protocolVersion": "0.3",
                }
            ],
            [{"LiteLLMKey": []}],
        )
    async with connected_proxy_prisma(writer_database) as client:
        await client.health_check()
        async with client.tx() as tx:
            clear_card: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            _write(await clear_card.patch("card-agent", AgentPatch(agent_card_params={})))
    assert read_rows(
        'SELECT agent_card_params FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
        ("card-agent",),
        database_url=writer_database,
    ) == [{"agent_card_params": {}}]


@pytest.mark.asyncio
async def test_retired_agent_keeps_its_name_and_cannot_be_changed(writer_database: str) -> None:
    definition: Final = AgentDefinition(agent_name="reserved-for-retired")
    async with connected_proxy_prisma(writer_database) as client, client.tx() as tx:
        writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
        await writer.create("former-agent", definition)
        await writer.retire("former-agent")
        assert await writer.create("colliding-agent", definition) is AgentWriteRefusal.NAME_CONFLICT
        assert await writer.patch("former-agent", AgentPatch(rpm_limit=7)) is AgentWriteRefusal.NOT_WRITABLE
        assert await writer.patch("former-agent", AgentPatch()) is AgentWriteRefusal.EMPTY_PATCH
    with psycopg.connect(writer_database) as db:
        assert db.execute(
            'SELECT object_id, action FROM "LiteLLM_AuditLog" WHERE object_id = ANY(%s) ORDER BY action',
            (["former-agent", "colliding-agent"],),
        ).fetchall() == [("former-agent", "create"), ("former-agent", "delete")]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("create", "rename"))
async def test_database_arbitrates_concurrent_name_claims(
    writer_database: str, operation: Literal["create", "rename"]
) -> None:
    definition: Final = AgentDefinition(agent_name=f"racing-{operation}")
    winner_id: Final = f"{operation}-winner"
    loser_id: Final = f"{operation}-loser"
    inserted: Final = asyncio.Event()
    locked_query: Final = f"%{'INSERT' if operation == 'create' else 'UPDATE'}%LiteLLM_AgentsTable%"

    def wait_for_name_lock() -> None:
        eventually(
            lambda: read_rows(
                "SELECT pid FROM pg_stat_activity WHERE datname = current_database() "
                "AND wait_event_type = 'Lock' AND query LIKE %s",
                (locked_query,),
                database_url=writer_database,
            ),
            bool,
        )

    async with (
        connected_proxy_prisma(writer_database) as first,
        connected_proxy_prisma(writer_database) as second,
    ):
        await asyncio.gather(first.health_check(), second.health_check())
        if operation == "rename":
            async with first.tx(timeout=_TX_TIMEOUT) as tx:
                writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
                _write(await writer.create(winner_id, AgentDefinition(agent_name=winner_id)))
                _write(await writer.create(loser_id, AgentDefinition(agent_name=loser_id)))

        async def claim(writer: AgentWriter, agent_id: str) -> AgentWriteResult:
            if operation == "create":
                return await writer.create(agent_id, definition)
            return await writer.patch(agent_id, AgentPatch(agent_name=definition.agent_name))

        async def winner() -> None:
            async with first.tx(timeout=_TX_TIMEOUT) as tx:
                _write(
                    await claim(
                        _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)), winner_id
                    )
                )
                inserted.set()
                await asyncio.to_thread(wait_for_name_lock)

        async def loser() -> None:
            await asyncio.wait_for(inserted.wait(), timeout=_TX_TIMEOUT.total_seconds())
            async with second.tx(timeout=_TX_TIMEOUT) as tx:
                assert (
                    await claim(
                        _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL)), loser_id
                    )
                    is AgentWriteRefusal.NAME_CONFLICT
                )

        assert await asyncio.gather(winner(), loser(), return_exceptions=True) == [None, None]

    assert read_rows(
        'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s',
        (definition.agent_name,),
        database_url=writer_database,
    ) == [{"agent_id": winner_id}]
    expected_events: Final = (
        [{"object_id": winner_id, "action": "create"}]
        if operation == "create"
        else [
            {"object_id": loser_id, "action": "create"},
            {"object_id": winner_id, "action": "create"},
            {"object_id": winner_id, "action": "update"},
        ]
    )
    assert (
        read_rows(
            'SELECT object_id, action FROM "LiteLLM_AuditLog" WHERE object_id IN (%s, %s) ORDER BY object_id, action',
            (winner_id, loser_id),
            database_url=writer_database,
        )
        == expected_events
    )


@pytest.mark.asyncio
async def test_rename_collision_and_managed_agent_do_not_change_existing_rows(writer_database: str) -> None:
    async with connected_proxy_prisma(writer_database) as client:
        async with client.tx() as tx:
            writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            await writer.create("plain-agent", AgentDefinition(agent_name="plain-name"))
            await writer.create("managed-agent", AgentDefinition(agent_name="already-registered"))
            await tx.execute_raw(
                'UPDATE "LiteLLM_AgentsTable" SET identity_managed = true WHERE agent_id = $1', "managed-agent"
            )
        async with client.tx() as tx:
            retry_writer: Final = _bound(AgentWriter.bind(tx, actor_id="admin", proxy_base_url=_PROXY_BASE_URL))
            assert (
                await retry_writer.patch("plain-agent", AgentPatch(agent_name="already-registered", rpm_limit=50))
                is AgentWriteRefusal.NAME_CONFLICT
            )
            assert await retry_writer.retire("managed-agent") is AgentWriteRefusal.NOT_WRITABLE
            _write(
                await retry_writer.create("same-transaction", AgentDefinition(agent_name="continued-after-collision"))
            )
    with psycopg.connect(writer_database) as db:
        assert db.execute(
            'SELECT agent_id, agent_name, enabled, rpm_limit FROM "LiteLLM_AgentsTable" '
            "WHERE agent_id = ANY(%s) ORDER BY agent_id",
            (["plain-agent", "managed-agent", "same-transaction"],),
        ).fetchall() == [
            ("managed-agent", "already-registered", True, None),
            ("plain-agent", "plain-name", True, None),
            ("same-transaction", "continued-after-collision", True, None),
        ]
        assert db.execute(
            'SELECT action FROM "LiteLLM_AuditLog" WHERE object_id = ANY(%s) ORDER BY object_id',
            (["plain-agent", "managed-agent"],),
        ).fetchall() == [("create",), ("create",)]


def mount_test_writer() -> None:
    from litellm.proxy.proxy_server import app

    async def create(agent_id: str, definition: AgentDefinition, database: DatabaseDep) -> AgentWrite:
        if database is None:
            raise HTTPException(503, "Database not ready")
        async with database.prisma.tx() as tx:
            result: Final = await _bound(
                AgentWriter.bind(tx, actor_id="test-probe", proxy_base_url=_PROXY_BASE_URL)
            ).create(agent_id, definition)
        if isinstance(result, AgentWriteRefusal):
            raise HTTPException(409, result.value)
        return result

    app.add_api_route("/_integration/agent-writer/{agent_id}", create, methods=["POST"], include_in_schema=False)


def test_agent_writer_through_test_proxy_preserves_shipping_route_surface(gateway: Gateway, tmp_path: Path) -> None:
    overrides: Final = {
        "LITELLM_WORKER_STARTUP_HOOKS": "integration.management.test_agent_writer_real_io:mount_test_writer",
    }
    card: Final[dict[str, JsonValue]] = {
        "protocolVersion": "0.3",
        "name": "write-probe",
        "description": "Writer parity",
        "version": "1.0.0",
        "url": gateway.upstream_url,
        "capabilities": {"streaming": False},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }
    with owned_proxy(gateway, tmp_path, overrides, state=OwnedState.PRIVATE) as proxy:
        absent: Final = gateway.request("POST", "/_integration/agent-writer/not-registered", {"agent_name": "shipping"})
        assert absent.status_code == 404, absent.text
        created: Final = proxy.request(
            "POST",
            "/_integration/agent-writer/probe-agent",
            {"agent_name": "write-probe", "agent_card_params": card, "rpm_limit": 47},
        )
        assert created.status_code == 200, created.text
        returned: Final = proxy.request("GET", "/v1/agents/probe-agent")
        assert returned.status_code == 200, returned.text
        agent: Final = JSON_OBJECT.validate_json(returned.content)
        assert (agent["agent_id"], agent["agent_name"], agent["rpm_limit"]) == ("probe-agent", "write-probe", 47)
