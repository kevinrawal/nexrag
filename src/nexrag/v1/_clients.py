"""Local clients. Both interfaces execute on one event loop per engine."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Sequence
from concurrent.futures import Future
from contextlib import aclosing, asynccontextmanager
from contextvars import ContextVar
from dataclasses import fields
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Never, Self

from nexrag.exceptions import NexRAGError

from ._catalog import Catalog
from ._index_types import IndexSnapshot, Region, SQLiteIndexProfile
from ._indexed import SQLiteIndex
from ._local import _MAX_DOCUMENT_CHARS, LocalEngine, _require_text
from ._protection import Binding
from ._vector_reuse import SQLiteVectorProfile
from .access import AccessDeniedError, Action, Policy, Scope
from .contracts import (
    CapabilityError,
    CapacityError,
    CatalogError,
    EngineClosedError,
    Evidence,
    RetrievalResult,
    SourceOutcome,
    WriteReceipt,
)
from .generation import (
    Answer,
    ContentPolicy,
    ContextBudget,
    GenerationStream,
    Generator,
    StreamEvent,
    pack_context,
)
from .hybrid import EmbeddingPolicy, Encoder, RankedResult, Strategy
from .runtime import Runtime
from .sources import FileSource, ParseLimits, Parser, TextSource, _prepare_source
from .state import EvidenceCache, ScopeChangedError, Session, SessionStore, Turn

_DEFAULT_LIMITS = ParseLimits()
_DEFAULT_CONTEXT = ContextBudget()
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

    def __init__(
        self,
        *,
        database: str | Path | None = None,
        limits: ParseLimits = _DEFAULT_LIMITS,
        scope: Scope | None = None,
        policy: Policy | None = None,
        dedicated: bool = False,
        cache: EvidenceCache | None = None,
        sessions: SessionStore | None = None,
        vector_profile: SQLiteVectorProfile | None = None,
        index_profile: SQLiteIndexProfile | None = None,
    ) -> None:
        self._pid = os.getpid()
        if vector_profile is not None and (database is None or str(database) == ":memory:"):
            raise CapabilityError("Vector reuse requires a public SQLite file.")
        if index_profile is not None:
            if type(index_profile) is not SQLiteIndexProfile:
                raise CapabilityError("Supply a SQLite index profile.")
            if database is None or str(database) == ":memory:":
                raise CapabilityError("Indexed retrieval requires a public SQLite file.")
        if database is not None and str(database) in ("", ":memory:"):
            raise ValueError("database must be a local filename.")
        self._protection: Binding | None = None
        if (
            scope is not None
            or policy is not None
            or dedicated
            or cache is not None
            or sessions is not None
        ):
            if database is None or type(scope) is not Scope or policy is None:
                raise CapabilityError("Protected use requires a database, scope and policy.")
            if vector_profile is not None:
                raise CapabilityError("Vector reuse requires a public SQLite file.")
            if index_profile is not None:
                raise CapabilityError("Indexed retrieval requires a public SQLite file.")
            self._protection = Binding(scope, policy, dedicated, cache, sessions)
        self._vector_profile = vector_profile
        self._index_profile = index_profile
        self._index: SQLiteIndex | None = None
        self._limits = limits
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
    async def _use(
        self, action: Action, doc: str | None = None
    ) -> AsyncIterator[LocalEngine | Catalog]:
        # Yield between requests even when using the in-memory engine.
        await asyncio.sleep(0)
        self._check_open()
        # One admitted operation at a time for this single local index. Close
        # joins the same FIFO after admitted calls, rejecting new arrivals.
        async with self._serial:
            create = action == "ingest"
            if self._protection is not None:
                await _worker(self._protection.authorize, action, doc)
            if self._engine is None:
                self._engine = (
                    LocalEngine()
                    if self._database is None
                    else await _worker(
                        Catalog,
                        self._database,
                        create=create,
                        binding=self._protection,
                        vector_profile=self._vector_profile,
                    )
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
            self._index = None
            self._engine = None

    async def aclose(self) -> None:
        """Drain admitted calls and release the local index exactly once."""
        loop = self._bind()
        if self._closing is None:
            self._closing = loop.create_task(self._drain())
        await asyncio.shield(self._closing)

    async def ingest(
        self,
        text: str,
        *,
        source: str | None = None,
        operation_key: str | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Index text, optionally assigning a region in the indexed profile."""
        region_value = self._write_region(region)
        if self._database is not None:
            _key(operation_key)
        async with self._use("ingest") as engine:
            if isinstance(engine, Catalog):
                return await _worker(
                    engine.ingest,
                    text,
                    source=source,
                    operation_key=_key(operation_key),
                    region=region_value,
                )
            _ephemeral(operation_key)
            return await engine.ingest(text, source=source)

    async def ingest_source(
        self,
        source: FileSource | TextSource,
        *,
        operation_key: str,
        parser: Parser | None = None,
        limits: ParseLimits | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Parse an explicit input off-loop before publishing all chunks together."""
        self._check_open()
        if self._database is None:
            raise CapabilityError("Structured sources require a file-backed database.")
        region_value = self._write_region(region)
        key = _key(operation_key)
        requested = self._limits if limits is None else limits
        effective = ParseLimits(
            **{
                f.name: min(
                    getattr(requested, f.name),
                    getattr(self._limits, f.name),
                    _MAX_DOCUMENT_CHARS if f.name == "max_chars" else 2**31 - 1,
                )
                for f in fields(ParseLimits)
            }
        )
        async with self._use("ingest") as engine:
            assert isinstance(engine, Catalog)
            chunks, digest = await _worker(_prepare_source, source, parser=parser, limits=effective)
            return await _worker(
                engine.ingest_chunks,
                chunks,
                digest,
                source=source.source,
                operation_key=key,
                region=region_value,
            )

    async def ingest_batch(
        self, items: Sequence[tuple[str, FileSource | TextSource]], *, parser: Parser | None = None
    ) -> tuple[SourceOutcome, ...]:
        """Ingest up to 32 independent inputs serially, preserving request order."""
        self._check_open()
        if len(items) > 32:
            raise CapacityError("A batch accepts at most 32 sources.")
        batch = tuple(items)
        keys = [_key(key) for key, _ in batch]
        if len(keys) != len(set(keys)):
            raise ValueError("Each batch item requires a distinct operation key.")
        outcomes = []
        for key, source in batch:
            try:
                receipt = await self.ingest_source(source, operation_key=key, parser=parser)
            except EngineClosedError:
                raise
            except (NexRAGError, OSError, ValueError) as exc:
                outcomes.append(SourceOutcome(key, None, type(exc).__name__))
            else:
                outcomes.append(SourceOutcome(key, receipt, None))
        return tuple(outcomes)

    async def update(
        self,
        document_id: str,
        text: str | None = None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Replace a document whose revision is current. None preserves the region."""
        region_value = self._write_region(region)
        async with self._use("update", document_id) as engine:
            if isinstance(engine, Catalog):
                return await _worker(
                    engine.update,
                    document_id,
                    text,
                    expected_revision=expected_revision,
                    source=source,
                    operation_key=_key(operation_key),
                    region=region_value,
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
        async with self._use("delete", document_id) as engine:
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
        async with self._use("receipt") as engine:
            if isinstance(engine, Catalog):
                return await _worker(engine.receipt, key)
            raise CapabilityError("Receipts require a file-backed database.")

    async def search_exact(
        self,
        query: str,
        *,
        strategy: Strategy = "hybrid",
        encoder: Encoder | None = None,
        embedding_policy: EmbeddingPolicy | None = None,
        document_ids: frozenset[str] | None = None,
        source: str | None = None,
        top_k: int = 5,
    ) -> RankedResult:
        """Search a bounded catalog with an optional injected encoder."""
        async with self._use("retrieve") as engine:
            if not isinstance(engine, Catalog):
                raise CapabilityError("Exact strategy selection requires a SQLite file.")
            return await _worker(
                engine.search_exact,
                query,
                strategy=strategy,
                encoder=encoder,
                embedding_policy=embedding_policy,
                document_ids=document_ids,
                source=source,
                top_k=top_k,
            )

    def _require_index_profile(self) -> SQLiteIndexProfile:
        self._check_open()
        if self._index_profile is None:
            raise CapabilityError("Indexed retrieval requires an explicit SQLite index profile.")
        return self._index_profile

    def _write_region(self, region: Region | None) -> int | None:
        if region is None:
            return None
        self._require_index_profile()
        if type(region) is not Region:
            raise ValueError("Use Region to specify a region.")
        return region.value

    @asynccontextmanager
    async def _use_index(self) -> AsyncIterator[SQLiteIndex]:
        profile = self._require_index_profile()
        async with self._use("retrieve") as engine:
            assert isinstance(engine, Catalog)
            if self._index is None:
                self._index = SQLiteIndex(engine, profile)
            yield self._index

    async def build_index(self, encoder: Encoder) -> IndexSnapshot:
        """Build and publish a dense generation for the current catalog."""
        async with self._use_index() as index:
            return await _worker(index.build, encoder)

    async def search_indexed(
        self,
        query: str,
        *,
        strategy: Literal["dense", "lexical"] = "dense",
        encoder: Encoder | None = None,
        region: Region | None = None,
        top_k: int = 5,
    ) -> RankedResult:
        """Search a current dense generation or use unfiltered SQLite FTS5."""
        self._require_index_profile()
        if strategy not in ("dense", "lexical"):
            raise ValueError("Indexed strategy must be dense or lexical.")
        if strategy == "lexical":
            if region is not None:
                raise ValueError("Lexical indexed search does not support a region.")
            result = await self.retrieve(query, top_k=top_k)
            ranks = tuple((rank, None) for rank, _ in enumerate(result.evidence, 1))
            return RankedResult(result, ranks, top_k)
        if encoder is None:
            raise ValueError("Dense indexed search requires an encoder.")
        if region is not None and type(region) is not Region:
            raise ValueError("Use Region to specify a region.")
        async with self._use_index() as index:
            return await _worker(index.search, query, encoder=encoder, region=region, top_k=top_k)

    async def cleanup_index(self) -> bool:
        """Collect superseded generation files if no users are pinning them."""
        async with self._use_index() as index:
            return await _worker(index.cleanup)

    async def reset_index_after_restore(self) -> None:
        """Reset publication after restoring the catalog with all other clients offline."""
        async with self._use_index() as index:
            await _worker(index.reset_after_restore)

    async def purge_vectors(self) -> int:
        """Delete all stored vectors across profiles in this catalog."""
        self._check_open()
        if self._vector_profile is None:
            raise CapabilityError("Purging vectors requires an explicit vector profile.")
        async with self._use("retrieve") as engine:
            assert isinstance(engine, Catalog)
            return await _worker(engine.purge_vectors)

    async def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        async with self._use("retrieve") as engine:
            if isinstance(engine, Catalog):
                return await _worker(engine.retrieve, query, top_k=top_k)
            return await engine.retrieve(query, top_k=top_k)

    async def _history(
        self,
        session_id: str,
        *,
        turn: Turn | None = None,
        expected_version: int = 0,
        clear: bool = False,
    ) -> Session:
        async with self._use("clear" if clear else "session") as engine:
            if not isinstance(engine, Catalog) or engine.binding is None:
                raise CapabilityError("Sessions require protected storage.")
            return await _worker(
                engine.binding.history,
                engine,
                session_id,
                turn=turn,
                expected_version=expected_version,
                clear=clear,
            )

    async def history(self, session_id: str) -> Session:
        return await self._history(session_id)

    async def remember(
        self, session_id: str, question: str, result: RetrievalResult, *, expected_version: int
    ) -> Session:
        return await self._history(
            session_id, turn=Turn(question, result.evidence), expected_version=expected_version
        )

    async def clear_history(self, session_id: str, *, expected_version: int) -> Session:
        return await self._history(session_id, clear=True, expected_version=expected_version)

    async def _authorize_answer(self, evidence: tuple[Evidence, ...]) -> bool:
        async with self._use("generate") as engine:
            if not isinstance(engine, Catalog) or engine.binding is None:
                return self._protection is None
            binding = engine.binding

            def confirm() -> bool:
                for item in evidence:
                    binding.authorize("generate", item.document_id)
                binding.validate(engine, Turn("generation", evidence), session=False)
                return True

            return await _worker(confirm)

    def stream_answer(
        self,
        question: str,
        provider: Generator,
        *,
        budget: ContextBudget = _DEFAULT_CONTEXT,
        policy: ContentPolicy | None = None,
        top_k: int = 5,
        deadline_seconds: float = 30.0,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Yield generation events and close the provider on early exit."""
        return self._answer_events(
            question,
            provider,
            budget=budget,
            policy=policy,
            top_k=top_k,
            deadline_seconds=deadline_seconds,
        )

    async def _answer_events(
        self,
        question: str,
        provider: Generator,
        *,
        budget: ContextBudget,
        policy: ContentPolicy | None,
        top_k: int,
        deadline_seconds: float,
    ) -> AsyncGenerator[StreamEvent, None]:
        self._check_open()
        try:
            result = await self.retrieve(question, top_k=top_k)
        except (AccessDeniedError, ScopeChangedError):
            context = pack_context(question, None, budget=budget, status="blocked")
        except CatalogError:
            context = pack_context(question, None, budget=budget, status="failed")
        else:
            context = pack_context(question, result, budget=budget)
        async with GenerationStream(
            context,
            provider,
            protected=self._protection is not None,
            authorize=self._authorize_answer,
            policy=policy,
            deadline_seconds=deadline_seconds,
        ) as stream:
            async for event in stream:
                yield event

    async def answer(
        self,
        question: str,
        provider: Generator,
        *,
        budget: ContextBudget = _DEFAULT_CONTEXT,
        policy: ContentPolicy | None = None,
        top_k: int = 5,
        runtime: Runtime | None = None,
        runtime_scope: str = "public",
    ) -> Answer:
        """Return the terminal answer after a bounded generation attempt."""

        async def collect() -> Answer:
            async with aclosing(
                self.stream_answer(question, provider, budget=budget, policy=policy, top_k=top_k)
            ) as events:
                async for event in events:
                    if event.answer is not None:
                        return event.answer
            raise RuntimeError("Generation ended without a terminal result.")

        if runtime is None:
            return await collect()
        scope = self._protection.namespace if self._protection else runtime_scope
        return await runtime.run(scope, collect)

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

    def __init__(
        self,
        *,
        database: str | Path | None = None,
        limits: ParseLimits = _DEFAULT_LIMITS,
        scope: Scope | None = None,
        policy: Policy | None = None,
        dedicated: bool = False,
        cache: EvidenceCache | None = None,
        sessions: SessionStore | None = None,
        vector_profile: SQLiteVectorProfile | None = None,
        index_profile: SQLiteIndexProfile | None = None,
    ) -> None:
        self._pid = os.getpid()
        self._serial = threading.Lock()
        self._closing = threading.Event()
        self._client = AsyncNexRAG(
            database=database,
            limits=limits,
            scope=scope,
            policy=policy,
            dedicated=dedicated,
            cache=cache,
            sessions=sessions,
            vector_profile=vector_profile,
            index_profile=index_profile,
        )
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
        self,
        text: str,
        *,
        source: str | None = None,
        operation_key: str | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Index text, optionally assigning a region in the indexed profile."""
        return self._call(
            lambda: self._client.ingest(
                text, source=source, operation_key=operation_key, region=region
            )
        )

    def ingest_source(
        self,
        source: FileSource | TextSource,
        *,
        operation_key: str,
        parser: Parser | None = None,
        limits: ParseLimits | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Parse an explicit input and publish a single durable document."""
        return self._call(
            lambda: self._client.ingest_source(
                source, operation_key=operation_key, parser=parser, limits=limits, region=region
            )
        )

    def ingest_batch(
        self, items: Sequence[tuple[str, FileSource | TextSource]], *, parser: Parser | None = None
    ) -> tuple[SourceOutcome, ...]:
        """Return a separate outcome for each source in a bounded batch."""
        return self._call(lambda: self._client.ingest_batch(items, parser=parser))

    def update(
        self,
        document_id: str,
        text: str | None = None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str | None = None,
        region: Region | None = None,
    ) -> WriteReceipt:
        """Replace a document whose revision is current. None preserves the region."""
        return self._call(
            lambda: self._client.update(
                document_id,
                text,
                expected_revision=expected_revision,
                source=source,
                operation_key=operation_key,
                region=region,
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

    def search_exact(
        self,
        query: str,
        *,
        strategy: Strategy = "hybrid",
        encoder: Encoder | None = None,
        embedding_policy: EmbeddingPolicy | None = None,
        document_ids: frozenset[str] | None = None,
        source: str | None = None,
        top_k: int = 5,
    ) -> RankedResult:
        """Search a bounded catalog with an optional injected encoder."""
        return self._call(
            lambda: self._client.search_exact(
                query,
                strategy=strategy,
                encoder=encoder,
                embedding_policy=embedding_policy,
                document_ids=document_ids,
                source=source,
                top_k=top_k,
            )
        )

    def build_index(self, encoder: Encoder) -> IndexSnapshot:
        """Build and publish a dense generation for the current catalog."""
        return self._call(lambda: self._client.build_index(encoder))

    def search_indexed(
        self,
        query: str,
        *,
        strategy: Literal["dense", "lexical"] = "dense",
        encoder: Encoder | None = None,
        region: Region | None = None,
        top_k: int = 5,
    ) -> RankedResult:
        """Search a current dense generation or use unfiltered SQLite FTS5."""
        return self._call(
            lambda: self._client.search_indexed(
                query, strategy=strategy, encoder=encoder, region=region, top_k=top_k
            )
        )

    def cleanup_index(self) -> bool:
        """Collect superseded generation files if no users are pinning them."""
        return self._call(self._client.cleanup_index)

    def reset_index_after_restore(self) -> None:
        """Reset publication after restoring the catalog with all other clients offline."""
        self._call(self._client.reset_index_after_restore)

    def purge_vectors(self) -> int:
        """Delete all stored vectors across profiles in this catalog."""
        return self._call(self._client.purge_vectors)

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return lexical evidence without calling a model."""
        return self._call(lambda: self._client.retrieve(query, top_k=top_k))

    def history(self, session_id: str) -> Session:
        return self._call(lambda: self._client.history(session_id))

    def remember(
        self, session_id: str, question: str, result: RetrievalResult, *, expected_version: int
    ) -> Session:
        return self._call(
            lambda: self._client.remember(
                session_id, question, result, expected_version=expected_version
            )
        )

    def clear_history(self, session_id: str, *, expected_version: int) -> Session:
        return self._call(
            lambda: self._client.clear_history(session_id, expected_version=expected_version)
        )

    def answer(
        self,
        question: str,
        provider: Generator,
        *,
        budget: ContextBudget = _DEFAULT_CONTEXT,
        policy: ContentPolicy | None = None,
        top_k: int = 5,
    ) -> Answer:
        """Generate a bounded, cited answer from retrieved passages."""
        return self._call(
            lambda: self._client.answer(
                question, provider, budget=budget, policy=policy, top_k=top_k
            )
        )

    def query(self, question: str) -> Never:
        """Generation is unavailable in this profile."""
        self._check_caller()
        self._check_open()
        raise CapabilityError(_NO_GENERATION)
