from collections.abc import Awaitable, Callable, Mapping
from ssl import TLSVersion
from types import MappingProxyType
from typing import Final

import pytest

from litellm import constants
from litellm.redis.stores.connection import RedisStores
from litellm.redis.stores.transaction_buffer import TransactionBufferStore
from litellm.redis.stores.transaction_buffer.python import needs_python_tls
from litellm.rust_bridge._rust import RedisStoreError
from tests.unit.proxy.spend_tracking.native_budgets_replica import refused_redis_client

_QUEUES: Final = (
    constants.REDIS_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_TEAM_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_ORG_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_END_USER_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_AGENT_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_CUSTOMER_MEMBER_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_DAILY_TAG_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_WINDOW_SPEND_UPDATE_BUFFER_KEY,
    constants.REDIS_TOOL_DISCOVERY_BUFFER_KEY,
    constants.REDIS_SPEND_LOGS_BUFFER_KEY,
    constants.REDIS_GATEWAY_REQUESTS_BUFFER_KEY_V2,
    constants.REDIS_GATEWAY_REQUESTS_BUFFER_KEY,
    constants.REDIS_REQUEST_ERRORS_BUFFER_KEY,
)


@pytest.mark.parametrize(
    ("settings", "use_python"),
    (
        ({"host": "localhost"}, False),
        ({"host": "localhost", "ssl": True}, False),
        ({"host": "localhost", "ssl": True, "ssl_min_version": TLSVersion.TLSv1_2}, False),
        ({"host": "localhost", "ssl": True, "ssl_min_version": TLSVersion.TLSv1_3}, True),
        ({"host": "localhost", "ssl": "true", "ssl_ciphers": "ECDHE+AESGCM"}, True),
        ({"host": "localhost", "ssl": False, "ssl_min_version": TLSVersion.TLSv1_3}, False),
        ({"url": "rediss://localhost/0", "ssl_min_version": TLSVersion.TLSv1_3}, False),
        ({"url": "rediss://localhost/0?ssl_ciphers=ECDHE%2BAESGCM"}, True),
        ({"sentinel_nodes": (("localhost", 26379),), "service_name": "primary", "ssl": True}, True),
        (
            {
                "sentinel_nodes": (("localhost", 26379),),
                "service_name": "primary",
                "ssl": True,
                "ssl_check_hostname": True,
            },
            False,
        ),
        ({"sentinel_nodes": (("localhost", 26379),), "service_name": "primary", "ssl": False}, False),
        (
            {"url": "rediss://localhost", "startup_nodes": ("localhost",), "ssl": True, "ssl_ciphers": "ECDHE+AESGCM"},
            True,
        ),
    ),
)
def test_buffer_keeps_python_when_its_redis_tls_policy_is_stricter(settings: Mapping[str, object], use_python: bool):
    assert needs_python_tls(settings) is use_python


def _store_on_refused_redis() -> TransactionBufferStore:
    return TransactionBufferStore(RedisStores(refused_redis_client()).transaction_buffer())


@pytest.mark.parametrize("queue", _QUEUES)
async def test_every_buffer_key_the_proxy_pushes_to_is_a_queue_the_store_sends_to_redis(queue: str) -> None:
    store: Final = _store_on_refused_redis()

    with pytest.raises(RedisStoreError) as refused:
        _ = await store.push(queue, ("row",))

    assert refused.value.args[0] == "transport", f"{queue} never reached Redis: {refused.value}"


async def test_a_key_that_is_not_a_buffer_queue_is_refused_before_redis() -> None:
    store: Final = _store_on_refused_redis()

    with pytest.raises(ValueError, match="litellm_not_a_buffer"):
        _ = await store.push("litellm_not_a_buffer", ("row",))


_QUEUE: Final = constants.REDIS_SPEND_LOGS_BUFFER_KEY
_CALLS: Final[Mapping[str, Callable[[TransactionBufferStore], Awaitable[object]]]] = MappingProxyType(
    {
        "push": lambda store: store.push(_QUEUE, ("row",)),
        "push_trimmed": lambda store: store.push_trimmed(_QUEUE, ("row",), 10),
        "push_all": lambda store: store.push_all(((_QUEUE, ("row",)),)),
        "pop": lambda store: store.pop(_QUEUE, 10),
        "pop_all": lambda store: store.pop_all(((_QUEUE, 10),)),
    }
)


@pytest.mark.parametrize("call", _CALLS)
async def test_a_buffer_whose_rust_client_could_not_be_built_fails_every_call_as_redis_being_down(call: str) -> None:
    store: Final = TransactionBufferStore(RedisStores(None).transaction_buffer())

    with pytest.raises(RedisStoreError) as failed:
        _ = await _CALLS[call](store)

    assert failed.value.args[0] == "transport"


async def test_pushing_or_popping_nothing_makes_no_redis_call() -> None:
    store: Final = _store_on_refused_redis()

    assert await store.push_all(()) == ()
    assert await store.pop_all(()) == ()
