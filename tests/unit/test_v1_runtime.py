"""Runtime request limits and observer isolation."""

import asyncio

import pytest

from nexrag.v1.runtime import (
    AdmissionError,
    OperationEvent,
    Runtime,
    RuntimeLimits,
    TransientProviderError,
)


def test_retry_requires_replay_safe_read_and_stops_at_limit() -> None:
    async def run() -> None:
        observed = []

        async def observe(event: OperationEvent) -> None:
            observed.append(event)

        runtime = Runtime(RuntimeLimits(retry_reads=2), observe)

        async def unavailable() -> None:
            raise TransientProviderError("offline")

        for replay_safe in (False, True):
            with pytest.raises(TransientProviderError):
                await runtime.run("scope", unavailable, replay_safe=replay_safe)
        await runtime.aclose()
        assert [event.attempts for event in observed] == [1, 3]
        assert all(event.status == "failed" for event in observed)

    asyncio.run(run())


def test_observer_does_not_hold_concurrency_slot() -> None:
    async def run() -> None:
        observer_started, release_observer = asyncio.Event(), asyncio.Event()
        release_read = asyncio.Event()

        async def observe(event: OperationEvent) -> None:
            observer_started.set()
            await release_observer.wait()

        async def work() -> int:
            await release_read.wait()
            return 7

        runtime = Runtime(RuntimeLimits(concurrency=1, observer_queue=1), observe)
        task = asyncio.create_task(runtime.run("a", work))
        await asyncio.sleep(0)
        with pytest.raises(AdmissionError):
            await runtime.run("b", work)
        await observer_started.wait()
        release_read.set()
        assert await task == 7
        assert await runtime.run("b", work) == 7
        assert runtime.dropped_events == 1
        release_observer.set()
        await runtime.aclose()

    asyncio.run(run())


def test_deadline_is_total_and_scoped_limits_are_independent() -> None:
    async def run() -> None:
        events = []

        async def observe(event: OperationEvent) -> None:
            events.append(event)

        runtime = Runtime(RuntimeLimits(deadline_seconds=0.01, rate_per_scope=1), observe)

        async def unavailable() -> None:
            raise TransientProviderError("offline")

        with pytest.raises(TimeoutError):
            await runtime.run("one", unavailable, replay_safe=True)
        with pytest.raises(AdmissionError):
            await runtime.run("one", unavailable)
        assert await runtime.run("two", lambda: asyncio.sleep(0, result=2)) == 2
        await runtime.aclose()
        assert [event.status for event in events] == ["timed_out", "limited", "ok"]

    asyncio.run(run())


def test_async_sdk_generation_uses_host_runtime_and_stream_deadline() -> None:
    from contextlib import aclosing

    from nexrag.v1 import AsyncNexRAG
    from nexrag.v1.generation import Delta, ExtractiveGenerator

    async def run() -> None:
        events = []

        async def observe(event: OperationEvent) -> None:
            events.append(event)

        class SlowProvider:
            def __init__(self) -> None:
                self.closed = False

            async def stream(self, prompt):
                try:
                    yield Delta(prompt.passages[0].text, (prompt.passages[0].id,))
                    await asyncio.Event().wait()
                finally:
                    self.closed = True

        runtime = Runtime(RuntimeLimits(rate_per_scope=1), observe)
        async with AsyncNexRAG() as client:
            await client.ingest("Paris trains")
            provider = ExtractiveGenerator()
            assert (await client.answer("Paris", provider, runtime=runtime)).status == "ok"
            with pytest.raises(AdmissionError):
                await client.answer("Paris", provider, runtime=runtime)
            slow = SlowProvider()
            async with aclosing(
                client.stream_answer("Paris", slow, deadline_seconds=0.25)
            ) as stream:
                assert (await anext(stream)).kind == "start"
                assert (await anext(stream)).kind == "delta"
                event = await anext(stream)
                assert event.kind == "terminal" and event.answer is not None
                assert event.answer.status == "timed_out" and event.answer.partial
                assert slow.closed
        await runtime.aclose()
        assert [event.status for event in events] == ["ok", "limited"]

    asyncio.run(run())


def test_opt_in_fallback_and_shared_admission_are_observable() -> None:
    async def run() -> None:
        events = []

        async def observe(event: OperationEvent) -> None:
            events.append(event)

        class Quota:
            async def reserve(self, scope: str) -> bool:
                if scope == "unavailable":
                    raise OSError("provider unavailable")
                return scope == "allowed"

        async def unavailable() -> int:
            raise TransientProviderError("offline")

        async def other_route() -> int:
            return 7

        runtime = Runtime(RuntimeLimits(retry_reads=0), observe, shared_quota=Quota())
        assert (
            await runtime.run("allowed", unavailable, replay_safe=True, fallback=other_route) == 7
        )
        with pytest.raises(ValueError):
            await runtime.run("allowed", unavailable, fallback=other_route)
        for scope in ("denied", "unavailable"):
            with pytest.raises(AdmissionError):
                await runtime.run(scope, other_route)
        await runtime.aclose()
        assert events[0].used_fallback and events[0].attempts == 2
        assert [event.status for event in events] == ["ok", "limited", "limited"]

    asyncio.run(run())
