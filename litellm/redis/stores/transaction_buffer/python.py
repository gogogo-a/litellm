from __future__ import annotations

from collections.abc import Awaitable, Mapping, Sequence
from ssl import TLSVersion
from typing import TYPE_CHECKING, Final, TypeVar
from urllib.parse import parse_qs, urlsplit

from redis.exceptions import NoPermissionError, RedisError

from litellm._logging import verbose_proxy_logger
from litellm._redis import checks_redis_hostname, uses_redis_tls
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import REDIS_SPEND_LOGS_BUFFER_KEY, REDIS_SPEND_LOGS_BUFFER_MAX_ROWS
from litellm.rust_bridge._rust import RedisStoreError, TransactionBuffer

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.types.caching import RedisPipelineLpopOperation

_Result = TypeVar("_Result")


def needs_python_tls(settings: Mapping[str, object]) -> bool:
    url: Final = settings.get("url")
    if not settings.get("startup_nodes") and isinstance(url, str):
        parsed: Final = urlsplit(url)
        if parsed.scheme != "rediss":
            return False
        query: Final = parse_qs(parsed.query)
        return "ssl_ciphers" in query or "ssl_min_version" in query
    if not uses_redis_tls(settings):
        return False
    sentinel: Final = not settings.get("startup_nodes") and bool(settings.get("sentinel_nodes"))
    verifies_certificate: Final = settings.get("ssl_cert_reqs", "required") not in (None, "none", 0)
    if sentinel and verifies_certificate and not checks_redis_hostname(settings):
        return True
    return settings.get("ssl_ciphers") is not None or settings.get("ssl_min_version") not in (
        None,
        TLSVersion.MINIMUM_SUPPORTED,
        TLSVersion.TLSv1,
        TLSVersion.TLSv1_1,
        TLSVersion.TLSv1_2,
    )


async def _redis_result(operation: Awaitable[_Result]) -> _Result:
    try:
        return await operation
    except RedisCircuitBreakerOpenError as error:
        raise RedisStoreError("breaker_open", str(error)) from error
    except (RedisError, OSError) as error:
        raise RedisStoreError("transport", str(error)) from error


class PythonTransactionBuffer:
    """Keep the original RedisCache connection when Rust cannot enforce its TLS policy."""

    def __init__(self, cache: RedisCache) -> None:
        self._cache: Final = cache
        self._publish_once: Final = cache.async_register_script(TransactionBuffer.LEGACY_PUBLISH_SCRIPT)
        self._publish_probe: Final = cache.async_register_script("return 1")
        self._scripted_legacy: bool | None = None

    async def push(self, queue: str, values: Sequence[str]) -> int:
        return await _redis_result(self._cache.async_rpush(queue, values))

    async def push_trimmed(self, queue: str, values: Sequence[str], max_len: int, ttl: int = 0) -> int:
        return await _redis_result(self._cache.async_rpush_and_trim(queue, values, max_len=max_len, ttl=ttl))

    async def push_all(
        self, entries: Sequence[tuple[str, Sequence[str]]], max_len: int = 0, ttl: int = 0
    ) -> Sequence[int]:
        return await _redis_result(
            self._cache.async_rpush_pipeline(
                tuple({"key": queue, "values": values, "max_len": max_len, "ttl": ttl} for queue, values in entries)
            )
        )

    async def lengths(self, queues: Sequence[str]) -> Sequence[int]:
        return await _redis_result(self._cache.async_llen_pipeline(queues))

    async def _supports_legacy_receipts(self) -> bool:
        if self._scripted_legacy is not None:
            return self._scripted_legacy
        try:
            for queue in TransactionBuffer.legacy_queues:
                await self._publish_probe((queue,), ())
        except NoPermissionError:
            verbose_proxy_logger.warning(
                "Redis denied scripting, falling back to list writes without spend delivery receipts"
            )
            self._scripted_legacy = False
            return False
        self._scripted_legacy = True
        return True

    async def publish_legacy(
        self, delivery: str, entries: Sequence[tuple[str, str]], max_len: int = 10_000, ttl: int = 86_400
    ) -> Sequence[int]:
        grouped: Final[dict[str, list[str]]] = {}  # mutable-ok: group payloads by queue in first-seen order
        for queue, value in entries:
            grouped.setdefault(queue, []).append(value)
        if not grouped:
            return ()
        scripted: Final = await _redis_result(self._supports_legacy_receipts())
        if not scripted:
            return await _redis_result(
                self._cache.async_rpush_pipeline(
                    tuple(
                        {
                            "key": queue,
                            "values": values,
                            "max_len": REDIS_SPEND_LOGS_BUFFER_MAX_ROWS
                            if queue == REDIS_SPEND_LOGS_BUFFER_KEY
                            else max_len,
                            "ttl": ttl,
                        }
                        for queue, values in grouped.items()
                    )
                )
            )
        lengths: Final[list[int]] = []  # mutable-ok: collect ordered script replies
        for queue, values in grouped.items():
            cap = REDIS_SPEND_LOGS_BUFFER_MAX_ROWS if queue == REDIS_SPEND_LOGS_BUFFER_KEY else max_len
            receipt = TransactionBuffer.legacy_receipt_key(self._cache.namespace, queue, delivery)
            length = await _redis_result(self._publish_once((queue, receipt), (cap, ttl, *values)))
            if not isinstance(length, int):
                raise RedisStoreError("decode", "Redis transaction publication did not return a list length")
            lengths.append(length)
        return lengths

    async def pop(self, queue: str, count: int) -> Sequence[str]:
        if count <= 0:
            return ()
        (values,) = await self.pop_all(((queue, count),))
        return values

    async def pop_all(self, takes: Sequence[tuple[str, int]]) -> Sequence[Sequence[str]]:
        requested: Final[list[RedisPipelineLpopOperation]] = [
            {"key": queue, "count": count} for queue, count in takes if count > 0
        ]
        results: Final = iter(await _redis_result(self._cache.async_lpop_pipeline(requested)))
        return tuple((next(results) or ()) if count > 0 else () for _, count in takes)
