"""Request controls for asynchronous provider operations."""

from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextvars import Context
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import uuid4

from nexrag.exceptions import NexRAGError


class TransientProviderError(NexRAGError):
    """A provider signals that replay of a read can succeed."""


class AdmissionError(NexRAGError):
    """A request exceeded its admission limit."""


@dataclass(frozen=True, slots=True)
class RuntimeLimits:
    deadline_seconds: float = 10.0
    concurrency: int = 8
    retry_reads: int = 1
    rate_per_scope: int = 60
    max_scopes: int = 1024
    observer_queue: int = 128

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadline_seconds) or self.deadline_seconds <= 0:
            raise ValueError("Use a finite positive deadline.")
        counts = (self.concurrency, self.rate_per_scope, self.max_scopes, self.observer_queue)
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("Use positive integer runtime limits.")
        if type(self.retry_reads) is not int or not 0 <= self.retry_reads <= 5:
            raise ValueError("Use between 0 and 5 retries.")


type Status = Literal["ok", "failed", "timed_out", "cancelled", "limited"]


@dataclass(frozen=True, slots=True)
class OperationEvent:
    trace_id: str
    status: Status
    attempts: int
    elapsed_ms: float
    used_fallback: bool = False


class SharedQuota(Protocol):
    """A host-configured, atomic admission authority."""

    async def reserve(self, scope: str) -> bool: ...


class Runtime:
    """A host-owned, single-loop request budget with bounded observation.

    Run accepts cancellable operations. Retry requires an explicit replay-safe
    read and a typed transient error. A caller must not enable retry after any
    disclosure or for a write that might have committed.
    """

    def __init__(
        self,
        limits: RuntimeLimits,
        observer: Callable[[OperationEvent], Awaitable[None]] | None = None,
        *,
        shared_quota: SharedQuota | None = None,
    ) -> None:
        self._limits = limits
        self._observer = observer
        self._shared_quota = shared_quota
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[OperationEvent] = asyncio.Queue(limits.observer_queue)
        self._observer_task: asyncio.Task[None] | None = None
        self._windows: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False
        self.dropped_events = 0
        self.observer_failures = 0

    def _bind(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif loop is not self._loop:
            raise RuntimeError("Use the runtime on its original event loop.")

    def _admit(self, scope: str, now: float) -> None:
        if type(scope) is not str or not scope.strip() or len(scope) > 128:
            raise ValueError("Use a trusted scope identifier of at most 128 characters.")
        if self._closed:
            raise AdmissionError("The runtime is closed.")
        if self._active >= self._limits.concurrency:
            raise AdmissionError("The request concurrency limit was reached.")
        while self._windows:
            oldest = next(iter(self._windows))
            if self._windows[oldest][0] + 60 > now:
                break
            self._windows.popitem(last=False)
        window = self._windows.get(scope)
        if window is None:
            if len(self._windows) >= self._limits.max_scopes:
                raise AdmissionError("The active scope limit was reached.")
            window = (now, 0)
        start, count = window
        if count >= self._limits.rate_per_scope:
            raise AdmissionError("The scope request limit was reached.")
        self._windows[scope] = (start, count + 1)
        self._active += 1
        self._idle.clear()

    async def _observe(self) -> None:
        assert self._observer is not None
        while True:
            event = await self._queue.get()
            try:
                await self._observer(event)
            except Exception:
                self.observer_failures += 1
            finally:
                self._queue.task_done()

    def _emit(self, event: OperationEvent) -> None:
        if self._observer is None:
            return
        if self._observer_task is None:
            self._observer_task = asyncio.create_task(self._observe(), context=Context())
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            self.dropped_events += 1

    async def run[T](
        self,
        scope: str,
        operation: Callable[[], Awaitable[T]],
        *,
        replay_safe: bool = False,
        fallback: Callable[[], Awaitable[T]] | None = None,
    ) -> T:
        """Run under one total timeout across all attempts."""
        if fallback is not None and not replay_safe:
            raise ValueError("Fallback requires an explicitly replay-safe read.")
        self._bind()
        start = time.monotonic()
        attempts = 0
        used_fallback = False
        status: Status = "failed"
        admitted = False
        timeout = asyncio.timeout(self._limits.deadline_seconds)
        trace = uuid4().hex
        try:
            self._admit(scope, start)
            admitted = True
            async with timeout:
                if self._shared_quota is not None:
                    try:
                        reserved = await self._shared_quota.reserve(scope)
                    except Exception:
                        reserved = False
                    if reserved is not True:
                        status = "limited"
                        raise AdmissionError("Shared admission could not be confirmed.")
                while True:
                    attempts += 1
                    try:
                        value = await operation()
                    except TransientProviderError:
                        if not replay_safe:
                            raise
                        if attempts <= self._limits.retry_reads:
                            await asyncio.sleep(0.025 * 2 ** (attempts - 1))
                            continue
                        if fallback is None:
                            raise
                        used_fallback = True
                        attempts += 1
                        value = await fallback()
                    if timeout.expired():
                        raise TimeoutError("The operation exceeded its deadline.")
                    status = "ok"
                    return value
        except AdmissionError:
            status = "limited" if not admitted or status == "limited" else "failed"
            raise
        except TimeoutError:
            status = "timed_out" if timeout.expired() else "failed"
            raise
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            if not self._closed or admitted:
                self._emit(
                    OperationEvent(
                        trace, status, attempts, (time.monotonic() - start) * 1000, used_fallback
                    )
                )
            if admitted:
                self._active -= 1
                if not self._active:
                    self._idle.set()

    async def aclose(self, *, observer_deadline: float = 1.0) -> None:
        """Drain bounded telemetry and wait for admitted calls to finish their deadlines."""
        self._bind()
        self._closed = True
        await self._idle.wait()
        if self._observer_task is not None:
            try:
                async with asyncio.timeout(observer_deadline):
                    await self._queue.join()
            finally:
                self._observer_task.cancel()
                await asyncio.gather(self._observer_task, return_exceptions=True)
