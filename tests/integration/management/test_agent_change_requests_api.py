from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, LiteralString, cast

import httpx
import psycopg
import pytest
from pydantic import JsonValue

from litellm.proxy.agent_endpoints.change_request_routes import build_agent_request_router
from litellm.proxy.agent_endpoints.private_agent_changes import AgentPublicationPolicy
from litellm.types.proxy.auth.user_api_key_auth import hash_token
from tests.integration._support.client import JSON_OBJECT, Gateway, object_value, string_value
from tests.integration._support.process import OwnedState, owned_proxy

_PATH: Final = "/v1/change_requests"
_TEAM: Final = "api-pilot-team"
_OTHER_TEAM: Final = "api-other-team"
_DESTINATION: Final = "https://1.1.1.1/a2a"
_REVIEWER: Final = "api-reviewer"


def mount_test_change_requests() -> None:
    from litellm.proxy.proxy_server import app

    policy: Final = AgentPublicationPolicy(frozenset({_DESTINATION}))
    app.include_router(build_agent_request_router(lambda: policy))


def _key(identity: str) -> str:
    return "-".join(("sk", "fake-agent-requests", identity))


def _seed(proxy: Gateway) -> None:
    assert proxy.database_url is not None
    stage: Final = Path(__file__).resolve().parents[1] / "database/migrations/change_requests/stage.sql"
    with psycopg.connect(proxy.database_url) as db:
        db.execute(cast(LiteralString, stage.read_text()))  # cast-ok: Git-tracked, static SQL fixture
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s::jsonb), (%s, %s::jsonb)',
            (_TEAM, '[{"user_id":"api-reviewer","role":"user"}]', _OTHER_TEAM, "[]"),
        )
        db.execute(
            'INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES (%s, %s)',
            (_REVIEWER, "proxy_admin"),
        )
        for identity, team_id in (
            ("author", _TEAM),
            ("same-team", _TEAM),
            ("other-team", _OTHER_TEAM),
            ("reviewer", None),
            ("reviewing-author", _TEAM),
        ):
            db.execute(
                """
                INSERT INTO "LiteLLM_VerificationToken" (token, key_id, team_id, user_id, allowed_routes)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    hash_token(_key(identity)),
                    identity,
                    team_id,
                    _REVIEWER if identity in ("reviewer", "reviewing-author") else None,
                    [_PATH, _PATH + "/*"],
                ),
            )


@dataclass(frozen=True, slots=True)
class _Pilot:
    proxy: Gateway

    def call(
        self,
        method: str,
        suffix: str = "",
        body: dict[str, JsonValue] | None = None,
        *,
        actor: str = "author",
        team_id: str | None = None,
        submission: str | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        return self.proxy.request(
            method,
            _PATH + suffix,
            body,
            key=_key(actor),
            params={**(params or {}), **({} if team_id is None else {"team_id": team_id})},
            headers={} if submission is None else {"Idempotency-Key": submission},
        )


@pytest.fixture(scope="module")
def pilot(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Pilot]:
    directory: Final = tmp_path_factory.mktemp("change-requests-proxy")
    overrides: Final = {
        "LITELLM_WORKER_STARTUP_HOOKS": "integration.management.test_agent_change_requests_api:mount_test_change_requests",
    }
    with owned_proxy(session_gateway, directory, overrides, state=OwnedState.PRIVATE) as proxy:
        _seed(proxy)
        yield _Pilot(proxy)


def _data(response: httpx.Response, status: int = 200) -> dict[str, JsonValue]:
    assert response.status_code == status, response.text
    return JSON_OBJECT.validate_json(response.content)


def _create(name: str, rpm: int = 30) -> dict[str, JsonValue]:
    return {"proposal": {"operation": "create", "config": {"name": name, "url": _DESTINATION, "rpm_limit": rpm}}}


def _target(state: dict[str, JsonValue]) -> str:
    return "/" + string_value(state["request_id"])


def _openapi_change_paths(proxy: Gateway) -> set[str]:
    paths: Final = object_value(_data(proxy.request("GET", "/openapi.json"))["paths"])
    return {path for path in paths if path == _PATH or path.startswith(_PATH + "/")}


def test_shipping_proxy_does_not_mount_agent_requests(session_gateway: Gateway, pilot: _Pilot) -> None:
    assert session_gateway.request("GET", _PATH).status_code == 404
    assert session_gateway.request("POST", _PATH + "/preview", _create("dark-surface")).status_code == 404
    assert _openapi_change_paths(session_gateway) == set()
    assert _openapi_change_paths(pilot.proxy) == set()
    assert _data(pilot.call("POST", "/preview", _create("dark-surface")))["risk"] == "high"


def test_approval_only_publishes_the_exact_reviewed_revision(pilot: _Pilot) -> None:
    body: Final = _create("api-exact")
    expected: Final = {
        "request_id": None,
        "status": "pending",
        "current_revision": 1,
        "decided_by": None,
        "decision_note": None,
    }
    state: Final = _data(pilot.call("POST", body=body, submission="exact"))
    assert state == {**expected, "request_id": state["request_id"]}
    assert _data(pilot.call("POST", body=body, submission="exact")) == state
    _data(pilot.call("POST", body=_create("api-exact", 31), submission="exact"), 409)
    path: Final = _target(state)
    assert _data(pilot.call("GET", path))["preview"] == _data(pilot.call("POST", "/preview", body))
    assert _data(pilot.call("GET", path))["can_decide"] is False
    for_review: Final = _data(pilot.call("GET", path, actor="reviewer", team_id=_TEAM, params={"scope": "reviewer"}))
    assert for_review["can_decide"] is True
    checks: Final = for_review["checks"]
    assert isinstance(checks, list) and len(checks) == 1
    check: Final = object_value(checks[0])
    checked_at: Final = datetime.fromisoformat(string_value(check["checked_at"]))
    assert check == {"name": "destination_policy", "result": "passed", "checked_at": check["checked_at"]}
    assert checked_at.utcoffset() is not None
    assert pilot.proxy.rows('SELECT agent_name FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', ("api-exact",)) == []
    patch: Final[dict[str, JsonValue]] = {"proposal": {"operation": "create", "config": {"rpm_limit": 45}}}
    _data(pilot.call("POST", body=patch, submission="incomplete-create"), 422)
    _data(
        pilot.call(
            "POST", path + "/revise", {"proposal": {"operation": "create", "config": {"name": None}}, "revision": 1}
        ),
        422,
    )
    revised: Final = _data(pilot.call("POST", path + "/revise", {**patch, "revision": 1}))
    assert revised == {**state, "current_revision": 2}
    revised_checks: Final = _data(pilot.call("GET", path))["checks"]
    assert isinstance(revised_checks, list) and len(revised_checks) == 1
    revised_at: Final = datetime.fromisoformat(string_value(object_value(revised_checks[0])["checked_at"]))
    assert revised_at > checked_at
    _data(pilot.call("POST", path + "/approve", {"revision": 1}, actor="reviewer", team_id=_TEAM), 409)
    assert _data(pilot.call("POST", body=body, submission="exact")) == revised
    outcome: Final = _data(pilot.call("POST", path + "/approve", {"revision": 2}, actor="reviewer", team_id=_TEAM))
    assert outcome == {**revised, "status": "applied", "decided_by": _REVIEWER}
    decided: Final = _data(pilot.call("GET", path, actor="reviewer", team_id=_TEAM, params={"scope": "reviewer"}))
    assert decided["can_decide"] is False
    assert decided["checks"] == revised_checks
    assert pilot.proxy.rows(
        """
        SELECT g.owner_team_id, g.config_version, a.rpm_limit, a.agent_card_params->>'url' AS url
        FROM "LiteLLM_AgentsTable" a JOIN "LiteLLM_GovernedAgent" g USING (agent_id) WHERE a.agent_name = %s
        """,
        ("api-exact",),
    ) == [{"owner_team_id": _TEAM, "config_version": 1, "rpm_limit": 45, "url": _DESTINATION}]
    _data(pilot.call("POST", path + "/reject", {"revision": 2}, actor="reviewer", team_id=_TEAM), 409)


def test_human_author_cannot_review_their_request_using_another_key(pilot: _Pilot) -> None:
    body: Final = _create("api-self-review")
    state: Final = _data(pilot.call("POST", body=body, actor="reviewing-author", submission="self"))
    path: Final = _target(state)

    assert _data(pilot.call("POST", path + "/approve", {"revision": 1}, actor="reviewer", team_id=_TEAM), 409) == {
        "detail": "The request or reviewed agent changed; read it again"
    }
    assert _data(pilot.call("POST", path + "/reject", {"revision": 1}, actor="reviewer", team_id=_TEAM), 409) == {
        "detail": "The request or reviewed agent changed; read it again"
    }
    detail: Final = _data(pilot.call("GET", path, actor="reviewer", team_id=_TEAM, params={"scope": "reviewer"}))
    assert detail["status"] == "pending"
    assert detail["can_decide"] is False
    assert (
        pilot.proxy.rows('SELECT agent_name FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', ("api-self-review",))
        == []
    )


def test_concurrent_approvals_leave_one_decision_and_publication(pilot: _Pilot) -> None:
    body: Final = _create("api-racing-review")
    state: Final = _data(pilot.call("POST", body=body, submission="racing-review"))
    path: Final = _target(state)

    def approve(note: str) -> httpx.Response:
        return pilot.call("POST", path + "/approve", {"revision": 1, "note": note}, actor="reviewer", team_id=_TEAM)

    with ThreadPoolExecutor(max_workers=2) as clients:
        replies: Final = sorted(
            clients.map(approve, ("first review", "second review")), key=lambda reply: reply.status_code
        )

    applied: Final = _data(replies[0])
    assert applied["status"] == "applied"
    assert applied["decision_note"] in ("first review", "second review")
    assert _data(replies[1], 409) == {"detail": "The request or reviewed agent changed; read it again"}
    stored: Final = _data(pilot.call("GET", path))
    assert stored["decision_note"] == applied["decision_note"]
    assert pilot.proxy.rows(
        'SELECT g.owner_team_id, g.config_version FROM "LiteLLM_GovernedAgent" g '
        'JOIN "LiteLLM_AgentsTable" a USING (agent_id) WHERE a.agent_name = %s',
        ("api-racing-review",),
    ) == [{"owner_team_id": _TEAM, "config_version": 1}]
    assert pilot.proxy.rows(
        'SELECT event_type FROM "LiteLLM_ChangeRequestOutbox" WHERE request_id = %s::uuid ORDER BY event_type',
        (string_value(state["request_id"]),),
    ) == [{"event_type": "applied"}, {"event_type": "submitted"}]


def test_retirement_retry_returns_the_original_request_after_the_agent_is_no_longer_live(pilot: _Pilot) -> None:
    created: Final = _data(pilot.call("POST", body=_create("api-retirement"), submission="retirement-create"))
    _data(pilot.call("POST", _target(created) + "/approve", {"revision": 1}, actor="reviewer", team_id=_TEAM))
    published: Final = pilot.proxy.rows(
        'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', ("api-retirement",)
    )
    agent_id: Final = string_value(published[0]["agent_id"])
    body: Final[dict[str, JsonValue]] = {"proposal": {"operation": "retire", "agent_id": agent_id}}
    pending: Final = _data(pilot.call("POST", body=body, submission="retirement-apply"))
    applied: Final = _data(
        pilot.call("POST", _target(pending) + "/approve", {"revision": 1}, actor="reviewer", team_id=_TEAM)
    )

    assert applied == {**pending, "status": "applied", "decided_by": _REVIEWER}
    assert _data(pilot.call("POST", body=body, submission="retirement-apply")) == applied
    _data(pilot.call("POST", body=body, submission="retirement-new"), 409)


def test_partial_revise_and_explicit_rebase_preserve_unedited_settings(pilot: _Pilot) -> None:
    name: Final = "api-revise-base"
    created: Final = _data(pilot.call("POST", body=_create(name), submission="revise-base-create"))
    _data(pilot.call("POST", _target(created) + "/approve", {"revision": 1}, actor="reviewer", team_id=_TEAM))
    published: Final = pilot.proxy.rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,))
    agent_id: Final = string_value(published[0]["agent_id"])
    _data(pilot.proxy.request("PATCH", f"/v1/agents/{agent_id}", {"session_tpm_limit": 700}))
    body: Final[dict[str, JsonValue]] = {
        "proposal": {
            "operation": "update",
            "agent_id": agent_id,
            "config": {"rpm_limit": 40},
        }
    }
    pending: Final = _data(pilot.call("POST", body=body, submission="revise-base-update"))
    path: Final = _target(pending)
    assert _data(pilot.call("POST", body=body, submission="revise-base-update")) == pending
    _data(
        pilot.call(
            "POST",
            body={"proposal": {"operation": "update", "agent_id": agent_id, "config": {"rpm_limit": None}}},
            submission="revise-base-update",
        ),
        409,
    )
    _data(pilot.call("POST", path + "/rebase", {"revision": 1}), 409)
    _data(
        pilot.call(
            "POST", "/preview", {"proposal": {"operation": "update", "agent_id": agent_id, "config": {"url": None}}}
        ),
        422,
    )
    revised_body: Final[dict[str, JsonValue]] = {
        "proposal": {
            "operation": "update",
            "agent_id": agent_id,
            "config": {"session_rpm_limit": 60, "session_tpm_limit": None},
        },
        "revision": 1,
    }
    assert _data(pilot.call("POST", path + "/revise", revised_body))["current_revision"] == 2
    _data(pilot.proxy.request("PATCH", f"/v1/agents/{agent_id}", {"tpm_limit": 500}))
    _data(pilot.call("POST", path + "/revise", {**body, "revision": 2}), 409)
    assert _data(pilot.call("GET", path))["current_revision"] == 2
    _data(pilot.call("POST", path + "/approve", {"revision": 2}, actor="reviewer", team_id=_TEAM), 409)
    assert _data(pilot.call("GET", path))["status"] == "stale"
    _data(pilot.call("POST", path + "/rebase", {"revision": 2}, actor="same-team"), 404)
    _data(pilot.call("POST", path + "/rebase", {"revision": 1}), 409)
    assert _data(pilot.call("POST", path + "/rebase", {"revision": 2})) == {**pending, "current_revision": 3}
    assert pilot.proxy.rows(
        """
        SELECT g.config_version, a.rpm_limit, a.tpm_limit, a.session_rpm_limit, a.session_tpm_limit
        FROM "LiteLLM_GovernedAgent" g JOIN "LiteLLM_AgentsTable" a USING (agent_id)
        WHERE g.agent_id = %s
        """,
        (agent_id,),
    ) == [{"config_version": 1, "rpm_limit": 30, "tpm_limit": 500, "session_rpm_limit": None, "session_tpm_limit": 700}]
    for_review: Final = _data(pilot.call("GET", path, actor="reviewer", team_id=_TEAM, params={"scope": "reviewer"}))
    after: Final = object_value(object_value(for_review["preview"])["after"])
    assert after == {
        "name": name,
        "destination_origin": "https://1.1.1.1",
        "destination_path": "/a2a",
        "rpm_limit": 40,
        "tpm_limit": 500,
        "session_rpm_limit": 60,
        "session_tpm_limit": None,
    }
    _data(pilot.call("POST", path + "/approve", {"revision": 2}, actor="reviewer", team_id=_TEAM), 409)
    applied: Final = _data(pilot.call("POST", path + "/approve", {"revision": 3}, actor="reviewer", team_id=_TEAM))
    assert _data(pilot.call("POST", body=body, submission="revise-base-update")) == applied
    assert pilot.proxy.rows(
        """
        SELECT a.agent_card_params->>'url' AS url, a.rpm_limit, a.tpm_limit, a.session_rpm_limit, a.session_tpm_limit
        FROM "LiteLLM_AgentsTable" a WHERE a.agent_id = %s
        """,
        (agent_id,),
    ) == [{"url": _DESTINATION, "rpm_limit": 40, "tpm_limit": 500, "session_rpm_limit": 60, "session_tpm_limit": None}]


def test_scope_redaction_pagination_and_nonpublishing_decisions(pilot: _Pilot) -> None:
    first: Final = _data(pilot.call("POST", body=_create("api-withdraw"), submission="withdraw"))
    second: Final = _data(pilot.call("POST", body=_create("api-reject"), submission="reject"))
    path: Final = _target(first)
    _data(pilot.call("GET", path, actor="same-team"), 404)
    _data(pilot.call("GET", path, actor="other-team"), 404)
    _data(pilot.call("GET", path, actor="other-team", team_id=_TEAM), 403)
    _data(pilot.call("GET", path, actor="reviewing-author", params={"scope": "author"}), 404)
    _data(pilot.call("GET", path, actor="reviewing-author", params={"scope": "all"}), 422)
    _data(pilot.call("GET", path, actor="same-team", params={"scope": "reviewer"}), 403)
    _data(pilot.call("GET", actor="same-team", params={"scope": "reviewer"}), 403)
    assert _data(pilot.call("GET", path, actor="reviewing-author", params={"scope": "reviewer"}))["can_decide"] is True
    _data(pilot.call("POST", path + "/approve", {"revision": 1}), 403)
    invalid: Final = pilot.call(
        "POST", "/preview", {"proposal": {"operation": "create", "unexpected": "sensitive-example"}}
    )
    assert _data(invalid, 422) == {"detail": "Invalid private agent request"}
    assert _data(pilot.call("GET", actor="same-team")) == {"items": [], "next_cursor": None}
    mine: Final = _data(pilot.call("GET", actor="reviewing-author", params={"scope": "author"}))
    assert _data(pilot.call("GET", actor="reviewing-author")) == mine
    my_items: Final = mine["items"]
    assert isinstance(my_items, list)
    assert not {_target(first), _target(second)} & {_target(object_value(item)) for item in my_items}
    page: Final = _data(pilot.call("GET", actor="reviewer", team_id=_TEAM, params={"scope": "reviewer", "limit": "1"}))
    items: Final = page["items"]
    assert isinstance(items, list) and len(items) == 1
    request: Final = object_value(items[0])
    assert set(request) == {
        "request_id",
        "current_revision",
        "status",
        "decided_by",
        "decision_note",
        "team_id",
        "agent_id",
        "operation",
        "preview",
        "can_decide",
        "checks",
    }
    assert page["next_cursor"] == request["request_id"]
    rest: Final = _data(
        pilot.call(
            "GET",
            actor="reviewer",
            team_id=_TEAM,
            params={"scope": "reviewer", "after": string_value(page["next_cursor"])},
        )
    )
    remaining: Final = rest["items"]
    assert isinstance(remaining, list)
    request_ids: Final = {string_value(object_value(item)["request_id"]) for item in (request, *remaining)}
    assert {string_value(first["request_id"]), string_value(second["request_id"])} <= request_ids
    assert len(remaining) == len(request_ids) - 1 and rest["next_cursor"] is None
    assert _data(pilot.call("POST", path + "/withdraw", {"revision": 1})) == {**first, "status": "withdrawn"}
    assert _data(pilot.call("POST", _target(second) + "/reject", {"revision": 1}, actor="reviewer", team_id=_TEAM)) == {
        **second,
        "status": "rejected",
        "decided_by": _REVIEWER,
    }
    assert (
        pilot.proxy.rows(
            'SELECT agent_name FROM "LiteLLM_AgentsTable" WHERE agent_name IN (%s, %s)', ("api-withdraw", "api-reject")
        )
        == []
    )
