"""Local clients. Both interfaces execute on one event loop per engine."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from types import TracebackType
from typing import Any, Never, Self

from ._catalog import Catalog
from ._local import LocalEngine, _require_text
from .contracts import CapabilityError, EngineClosedError, RetrievalResult, WriteReceipt

_CLOSED = "This engine has been closed. Create a new client."
_NO_GENERATION = "Generation is unavailable in the local profile. Use retrieve() for evidence."
_IN_SYNC_CALL: ContextVar[bool] = ContextVar("nexrag_in_sync_call", default=False)


async def _worker[**P, T](fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Drain the SQLite operation before releasing the lock, even on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


def _key(value: str | None) -> str:
    if value is None:
        raise ValueError("Durable writes require an operation_key.")
    _require_text(value, "operation_key", 128)
    value.encode("utf-8")
    return value


def _ephemeral(operation_key: str | None) -> None:
    if operation_key is not None:
        raise CapabilityError("Operation keys require a file-backed database.")


class AsyncNexRAG:
    """A local lexical index bound to the caller's loop on first use.

    Reuse the client for related operations. Pass database to persist public text in a local SQLite file.
    """

    def __init__(self, *, database: str | Path | None = None) -> None:
        self._pid = os.getpid()
        if database is not None and str(database) in ("", ":memory:"):
            raise ValueError("database must be a local filename.")
        self._database = None if database is None else Path(database).absolute()
        self._binding = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._serial = asyncio.Lock()
        self._engine: LocalEngine | Catalog | None = None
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
    async def _use(self, *, create: bool = False) -> AsyncIterator[LocalEngine | Catalog]:
        # Yield between requests even when using the in-memory engine.
        await asyncio.sleep(0)
        self._check_open()
        # One admitted operation at a time for this single local index. Close
        # joins the same FIFO after admitted calls, rejecting new arrivals.
        async with self._serial:
            if self._engine is None:
                self._engine = (
                    LocalEngine()
                    if self._database is None
                    else await _worker(Catalog, self._database, create=create)
                )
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
            if isinstance(self._engine, LocalEngine):
                await self._engine.aclose()
            self._engine = None

    async def aclose(self) -> None:
        """Drain admitted calls and release the local index exactly once."""
        loop = self._bind()
        if self._closing is None:
            self._closing = loop.create_task(self._drain())
        await asyncio.shield(self._closing)

    async def ingest(
        self, text: str, *, source: str | None = None, operation_key: str | None = None
    ) -> WriteReceipt:
        """Index text as a new document. The source is a display label."""
        if self._database is not None:
            _key(operation_key)
        async with self._use(create=True) as engine:
            if isinstance(engine, Catalog):
                return await _worker(
                    engine.ingest, text, source=source, operation_key=_key(operation_key)
                )
            _ephemeral(operation_key)
            return await engine.ingest(text, source=source)

    async def update(
        self,
        document_id: str,
        text: str | None = None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str | None = None,
    ) -> WriteReceipt:
        """Replace a document only if the expected revision is current."""
        async with self._use() as engine:
            if isinstance(engine, Catalog):
                return await _worker(
                    engine.update,
                    document_id,
                    text,
                    expected_revision=expected_revision,
                    source=source,
                    operation_key=_key(operation_key),
                )
            _ephemeral(operation_key)
            if source is not None:
                raise CapabilityError("Source changes require a file-backed database.")
            if text is None:
                raise ValueError("Provide replacement text.")
            return await engine.update(document_id, text, expected_revision=expected_revision)

    async def delete(
        self, document_id: str, *, expected_revision: str, operation_key: str | None = None
    ) -> WriteReceipt:
        """Delete a document only if the expected revision is current."""
        async with self._use() as engine:
            if isinstance(engine, Catalog):
                return await _worker(
                    engine.delete,
                    document_id,
                    expected_revision=expected_revision,
                    operation_key=_key(operation_key),
                )
            _ephemeral(operation_key)
            return await engine.delete(document_id, expected_revision=expected_revision)

    async def receipt(self, operation_key: str) -> WriteReceipt | None:
        """Look up the original commit, even if the document changed since."""
        key = _key(operation_key)
        async with self._use() as engine:
            if isinstance(engine, Catalog):
                return await _worker(engine.receipt, key)
            raise CapabilityError("Receipts require a file-backed database.")

    async def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        async with self._use() as engine:
            if isinstance(engine, Catalog):
                return await _worker(engine.retrieve, query, top_k=top_k)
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

    def __init__(self, *, database: str | Path | None = None) -> None:
        self._pid = os.getpid()
        self._serial = threading.Lock()
        self._closing = threading.Event()
        self._client = AsyncNexRAG(database=database)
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

    def ingest(
        self, text: str, *, source: str | None = None, operation_key: str | None = None
    ) -> WriteReceipt:
        """Index text as a new document. The source is a display label."""
        return self._call(
            lambda: self._client.ingest(text, source=source, operation_key=operation_key)
        )

    def update(
        self,
        document_id: str,
        text: str | None = None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str | None = None,
    ) -> WriteReceipt:
        """Replace a document only if the expected revision is current."""
        return self._call(
            lambda: self._client.update(
                document_id,
                text,
                expected_revision=expected_revision,
                source=source,
                operation_key=operation_key,
            )
        )

    def delete(
        self, document_id: str, *, expected_revision: str, operation_key: str | None = None
    ) -> WriteReceipt:
        """Delete a document only if the expected revision is current."""
        return self._call(
            lambda: self._client.delete(
                document_id, expected_revision=expected_revision, operation_key=operation_key
            )
        )

    def receipt(self, operation_key: str) -> WriteReceipt | None:
        """Look up a durable commit after an interrupted write."""
        return self._call(lambda: self._client.receipt(operation_key))

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        return self._call(lambda: self._client.retrieve(query, top_k=top_k))

    def query(self, question: str) -> Never:
        """Generation is unavailable in this profile."""
        self._check_caller()
        self._check_open()
        raise CapabilityError(_NO_GENERATION)
