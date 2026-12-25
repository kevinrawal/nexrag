"""Local clients. Both interfaces execute on one event loop per engine."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from types import TracebackType
from typing import Any, Never, Self

from ._local import LocalEngine
from .contracts import CapabilityError, EngineClosedError, RetrievalResult, WriteReceipt

_CLOSED = "This engine has been closed. Create a new client."
_NO_GENERATION = "Generation is unavailable in the local profile. Use retrieve() for evidence."
_IN_SYNC_CALL: ContextVar[bool] = ContextVar("nexrag_in_sync_call", default=False)


class AsyncNexRAG:
    """An in-memory lexical index bound to the caller's loop on first use.

    Reuse the client for related operations. Closing it discards the index.
    """

    def __init__(self) -> None:
        self._pid = os.getpid()
        self._binding = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._serial = asyncio.Lock()
        self._engine: LocalEngine | None = None
        self._closing: asyncio.Task[None] | None = None

    def _bind(self) -> asyncio.AbstractEventLoop:
        if self._pid != os.getpid():
            raise RuntimeError("Create a new AsyncNexRAG after a fork.")
        loop = asyncio.get_running_loop()
        with self._binding:
            if self._loop is None:
                self._loop = loop
            elif self._loop is not loop:
                raise RuntimeError(
                    "AsyncNexRAG must be used and closed on its original event loop."
                )
        return loop

    def _check_open(self) -> None:
        self._bind()
        if self._closing is not None:
            raise EngineClosedError(_CLOSED)

    @asynccontextmanager
    async def _use(self) -> AsyncIterator[LocalEngine]:
        # Local operations run without suspension. Let other tasks run between requests.
        await asyncio.sleep(0)
        self._check_open()
        # One admitted operation at a time for this single local index. Close
        # joins the same FIFO after admitted calls, rejecting new arrivals.
        async with self._serial:
            if self._engine is None:
                self._engine = LocalEngine()
            yield self._engine

    async def __aenter__(self) -> Self:
        self._check_open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _drain(self) -> None:
        async with self._serial:
            if self._engine is not None:
                await self._engine.aclose()
                self._engine = None

    async def aclose(self) -> None:
        """Drain admitted calls and release the local index exactly once."""
        loop = self._bind()
        if self._closing is None:
            self._closing = loop.create_task(self._drain())
        await asyncio.shield(self._closing)

    async def ingest(self, text: str, *, source: str | None = None) -> WriteReceipt:
        """Index text as a new document. The source is a display label."""
        async with self._use() as engine:
            return await engine.ingest(text, source=source)

    async def update(self, document_id: str, text: str, *, expected_revision: str) -> WriteReceipt:
        """Replace a document only if the expected revision is current."""
        async with self._use() as engine:
            return await engine.update(document_id, text, expected_revision=expected_revision)

    async def delete(self, document_id: str, *, expected_revision: str) -> WriteReceipt:
        """Delete a document only if the expected revision is current."""
        async with self._use() as engine:
            return await engine.delete(document_id, expected_revision=expected_revision)

    async def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        async with self._use() as engine:
            return await engine.retrieve(query, top_k=top_k)

    async def query(self, question: str) -> Never:
        """Generation is unavailable in this profile."""
        self._check_open()
        raise CapabilityError(_NO_GENERATION)


def _serve(ready: Future[asyncio.AbstractEventLoop]) -> None:
    """Create and tear down the entire loop on the dedicated thread."""
    try:
        with asyncio.Runner() as runner:
            loop = runner.get_loop()
            loop.call_soon(ready.set_result, loop)
            loop.run_forever()
    except BaseException as exc:
        if ready.done():
            raise
        ready.set_exception(exc)


class NexRAG:
    """Synchronous local lexical index. Use a context manager or call close().

    Calls from multiple threads serialize before submission to a single
    owner loop. For applications running an event loop, use AsyncNexRAG.
    """

    def __init__(self) -> None:
        self._pid = os.getpid()
        self._serial = threading.Lock()
        self._closing = threading.Event()
        self._client = AsyncNexRAG()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _check_caller(self) -> None:
        if self._pid != os.getpid():
            raise RuntimeError("Create a new NexRAG after a fork.")
        if _IN_SYNC_CALL.get() or threading.current_thread() is self._thread:
            raise RuntimeError("Reentrant NexRAG calls are unsupported.")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise RuntimeError("Use AsyncNexRAG inside a running event loop.")

    def _check_open(self) -> None:
        if self._closing.is_set():
            raise EngineClosedError(_CLOSED)

    def __enter__(self) -> Self:
        self._check_caller()
        self._check_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _call[T](self, operation: Callable[[], Coroutine[Any, Any, T]]) -> T:
        self._check_caller()
        self._check_open()
        with self._serial:
            self._check_open()
            if self._loop is None:
                ready: Future[asyncio.AbstractEventLoop] = Future()
                thread = threading.Thread(
                    target=_serve, args=(ready,), name="nexrag-local", daemon=True
                )
                thread.start()
                self._loop = ready.result()
                self._thread = thread
            token = _IN_SYNC_CALL.set(True)
            try:
                return asyncio.run_coroutine_threadsafe(operation(), self._loop).result()
            finally:
                _IN_SYNC_CALL.reset(token)

    def close(self) -> None:
        """Reject new requests, release the index and join the owner thread."""
        self._check_caller()
        self._closing.set()
        with self._serial:
            if self._loop is None or self._thread is None:
                return
            try:
                asyncio.run_coroutine_threadsafe(self._client.aclose(), self._loop).result()
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join()
                self._loop = None
                self._thread = None

    def ingest(self, text: str, *, source: str | None = None) -> WriteReceipt:
        """Index text as a new document. The source is a display label."""
        return self._call(lambda: self._client.ingest(text, source=source))

    def update(self, document_id: str, text: str, *, expected_revision: str) -> WriteReceipt:
        """Replace a document only if the expected revision is current."""
        return self._call(
            lambda: self._client.update(document_id, text, expected_revision=expected_revision)
        )

    def delete(self, document_id: str, *, expected_revision: str) -> WriteReceipt:
        """Delete a document only if the expected revision is current."""
        return self._call(
            lambda: self._client.delete(document_id, expected_revision=expected_revision)
        )

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        return self._call(lambda: self._client.retrieve(query, top_k=top_k))

    def query(self, question: str) -> Never:
        """Generation is unavailable in this profile."""
        self._check_caller()
        self._check_open()
        raise CapabilityError(_NO_GENERATION)
