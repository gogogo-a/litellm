import os
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg import sql

from litellm.proxy import proxy_server
from litellm.proxy._types import NewMCPServerRequest
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.db import create_mcp_server
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.auth_profile import StaticAuthProfile
from tests.integration._support.database import scratch_database


@pytest.fixture(scope="module")
def migrated_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database("config_profiles") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url


@pytest.fixture
def database_url(migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    clone: Final = f"config_profiles_{uuid4().hex}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                sql.Identifier(clone), sql.Identifier(urlsplit(migrated_database).path.lstrip("/"))
            )
        )
        try:
            url: Final = urlunsplit(urlsplit(migrated_database)._replace(path=f"/{clone}"))
            monkeypatch.setenv("DATABASE_URL", url)
            yield url
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(clone)))


@pytest_asyncio.fixture(loop_scope="function")
async def prisma(database_url: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PrismaClient]:
    client: Final = PrismaClient(database_url=database_url, proxy_logging_obj=ProxyLogging(UserApiKeyCache()))
    await client.connect()
    monkeypatch.setattr(proxy_server, "prisma_client", client)
    try:
        yield client
    finally:
        await client.db.disconnect(timeout=timedelta(seconds=2))


def _yaml_servers(secret: str) -> dict[str, MCPServerConfig]:
    return {
        "tickets": {
            "server_id": "tickets-prod",
            "url": "http://127.0.0.1:9/tickets",
            "transport": MCPTransport.http,
            "additional_auth": [{"id": "bots", "auth_type": "bearer_token", "authentication_token": secret}],
        }
    }


@pytest.mark.asyncio
async def test_a_config_reload_refreshes_the_warm_catalog_while_the_database_revision_is_unchanged(
    prisma: PrismaClient,
) -> None:
    await create_mcp_server(
        prisma,
        NewMCPServerRequest(
            server_id="plain-a",
            server_name="plain-a",
            url="http://127.0.0.1:9/plain-a",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        ),
        touched_by="test",
    )
    manager: Final = MCPServerManager()
    async with manager.catalog.operation() as warm:
        assert sorted(warm.servers) == ["plain-a"]

    await manager.load_servers_from_config(_yaml_servers("first"))
    async with manager.catalog.operation() as declared:
        first: Final = (declared.servers["tickets-prod"].additional_auth or ())[0]

    await manager.load_servers_from_config(_yaml_servers("second"))
    async with manager.catalog.operation() as rotated:
        second: Final = (rotated.servers["tickets-prod"].additional_auth or ())[0]

    assert isinstance(first, StaticAuthProfile) and isinstance(second, StaticAuthProfile)
    assert first.authentication_token is not None and first.authentication_token.get_secret_value() == "first"
    assert second.authentication_token is not None and second.authentication_token.get_secret_value() == "second"
    assert sorted(rotated.servers) == ["plain-a", "tickets-prod"]
