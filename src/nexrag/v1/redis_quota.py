"""Atomic fixed-window admission using a borrowed async Redis client."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from redis.asyncio import Redis

_ADMIT = """
local count = tonumber(redis.call('GET', KEYS[1]) or '0')
if count >= tonumber(ARGV[1]) then return 0 end
if count == 0 then
    redis.call('SET', KEYS[1], 1, 'PX', ARGV[2])
else
    redis.call('INCR', KEYS[1])
end
return 1
"""


@dataclass(frozen=True, slots=True)
class RedisQuota:
    """Use a host-selected Redis and common namespace across workers."""

    client: Redis = field(repr=False)
    namespace: str = field(repr=False)
    requests: int = 60
    window_ms: int = 60_000

    def __post_init__(self) -> None:
        if type(self.namespace) is not str or not 1 <= len(self.namespace.strip()) <= 128:
            raise ValueError("Supply a nonblank quota namespace.")
        if type(self.requests) is not int or not 1 <= self.requests <= 1_000_000:
            raise ValueError("Use a positive bounded request limit.")
        if type(self.window_ms) is not int or not 1 <= self.window_ms <= 86_400_000:
            raise ValueError("Use a quota window up to 24 hours.")

    async def reserve(self, scope: str) -> bool:
        if type(scope) is not str or not scope.strip() or len(scope) > 128:
            raise ValueError("Supply a bounded trusted scope.")
        group = json.dumps((self.namespace, scope), ensure_ascii=True)
        digest = hashlib.sha256(group.encode()).hexdigest()
        result = await self.client.eval(
            _ADMIT, 1, f"nexrag:quota:{digest}", self.requests, self.window_ms
        )
        return type(result) is int and result == 1
