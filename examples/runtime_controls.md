# Bound an asynchronous provider request

Create a Runtime for an event loop and pass explicit limits for concurrency, per-scope admissions and elapsed time. Pass a trusted scope identifier from the host. The runtime admits or rejects a request immediately and enforces a shared deadline across provider attempts.

```python
from nexrag.v1.runtime import OperationEvent, Runtime, RuntimeLimits

async def check(adapter, tenant_id, metrics):
    async def observe(event: OperationEvent):
        metrics.record(event.status, event.elapsed_ms, event.attempts)

    runtime = Runtime(RuntimeLimits(deadline_seconds=3), observe)
    try:
        return await runtime.run(
            tenant_id, lambda: adapter.aretrieve("train schedule"), replay_safe=True
        )
    finally:
        await runtime.aclose()
```

Reuse the Runtime across requests on the same loop when you want limits to apply collectively. Retries require both explicit replay permission and a typed transient failure. The retry flag is for reads that have neither disclosed content nor made mutations. Cancellation is cooperative and the integration must configure timeouts on any underlying blocking transport.

The observer receives terminal status, elapsed time, attempt count and an opaque trace identifier. The bounded queue drops subsequent events if the observer stalls and increments a counter. Observation runs outside request admission and carries no request text, provider errors or tenant identifier. Rate accounting uses local, fixed windows. Shared-service limits, provider-specific fallbacks and cost attribution need additional integration.

## Share a quota across workers

Install the Redis extra and supply a borrowed async Redis client with transport timeouts. Configure every worker with the same namespace and limit. Pass `shared_quota=RedisQuota(client, "application", requests=60)` when constructing Runtime. The quota stores a digest of the scope and a counter. Redis failure denies admission. Use a trusted deployment with consistent routing and avoid policies that evict active counters if this is a hard shared limit.

The real-server qualification in `engineering/qualification/redis_quota.py` verifies competing async Redis connections and tenant separation. It qualifies a disposable, single-node 7.4 server. The host owns authorization, replication and connection lifecycle.

For a replay-safe read, an explicitly supplied fallback callable can run once if the primary raises a transient error after its retry budget. Authorize the fallback destination before supplying that callable. It shares the same total deadline. The terminal event records whether that fallback ran.
