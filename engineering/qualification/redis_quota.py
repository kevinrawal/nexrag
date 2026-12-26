"""Exercise two isolated Redis client handles against one disposable server."""

import asyncio
import os
from uuid import uuid4

from redis.asyncio import Redis

from nexrag.v1.redis_quota import RedisQuota


async def run() -> None:
    url = os.environ["NEXRAG_TEST_REDIS_URL"]
    namespace = uuid4().hex
    async with Redis.from_url(url) as first, Redis.from_url(url) as second:
        a = RedisQuota(first, namespace, requests=7, window_ms=10_000)
        b = RedisQuota(second, namespace, requests=7, window_ms=10_000)
        results = await asyncio.gather(*(quota.reserve("tenant-a") for quota in (a, b) * 10))
        assert sum(results) == 7
        assert await a.reserve("tenant-b")
        print("Two workers shared a seven-request limit. The other tenant retained admission.")


if __name__ == "__main__":
    asyncio.run(run())
