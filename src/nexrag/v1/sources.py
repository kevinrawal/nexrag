"""Explicit local sources and lossless splitting of extracted page text.

Limits guard the input and output of trusted in-process parsers. For untrusted
documents, isolate the parser with host-enforced memory, CPU and network limits.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields
from importlib import import_module
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import regex

from nexrag.exceptions import NexRAGError

from .contracts import CapabilityError, CapacityError


class ParseError(NexRAGError):
    """An input or parser failed to produce usable, attributable text."""


@dataclass(frozen=True, slots=True)
class ParseLimits:
    """Per-source budgets in bytes, pages and Unicode code points."""

    max_bytes: int = 8_388_608
    max_pages: int = 256
    max_chars: int = 65_536
    chunk_chars: int = 1_024
    max_chunks: int = 1_024

    def __post_init__(self) -> None:
        for option in fields(self):
            value = getattr(self, option.name)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"{option.name} must be a positive 32-bit integer.")


@dataclass(frozen=True, slots=True)
class FileSource:
    """A host-selected regular file. Only its base name becomes the label."""

    path: Path = field(repr=False)

    @property
    def source(self) -> str:
        return self.path.name


@dataclass(frozen=True, slots=True)
class TextSource:
    """Literal UTF-8 text, including when the label looks like a path."""

    text: str = field(repr=False)
    source: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Page:
    """One extracted page. An unpaginated document uses one Page with page=None."""

    text: str = field(repr=False)
    page: int | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    """A half-open span [start, end) in the extracted page, in code points."""

    text: str = field(repr=False)
    page: int | None
    start: int
    end: int


class Parser(Protocol):
    """Host-owned synchronous parser. Return pages in increasing one-based order."""

    def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> Iterable[Page]: ...


@dataclass(frozen=True, slots=True)
class DoclingParser:
    """Borrow a host-configured Docling converter with explicit allowed formats."""

    converter: Any = field(repr=False)

    def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> Iterator[Page]:
        stream = import_module("docling_core.types.io").DocumentStream
        result = self.converter.convert(
            stream(name=source, stream=BytesIO(data)),
            max_num_pages=limits.max_pages,
            max_file_size=limits.max_bytes,
        )
        if result.status.value != "success":
            raise ParseError("Docling conversion did not finish successfully.")
        document = result.document
        if not document.pages:
            yield Page(document.export_to_text())
        else:
            for number in sorted(document.pages):
                yield Page(document.export_to_text(page_no=number), number)


def _file_bytes(path: Path, limit: int) -> bytes:
    def nonblocking(name: str, flags: int) -> int:
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    try:
        with open(path, "rb", opener=nonblocking) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ParseError("Only regular files are supported.")
            if info.st_size > limit:
                raise CapacityError("Source exceeds max_bytes.")
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise ParseError("File size changed during input. Retry with a stable file.")
            return data
    except (OSError, ValueError):
        raise ParseError("Cannot read the selected file.") from None


def _pdf(data: bytes, limits: ParseLimits) -> Iterator[Page]:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise CapabilityError("PDF parsing requires the nexrag[pdf] extra.") from None

    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise ParseError("Encrypted PDFs require a custom parser.")
        if len(reader.pages) > limits.max_pages:
            raise CapacityError("PDF exceeds max_pages.")
        for number, page in enumerate(reader.pages, 1):
            yield Page(page.extract_text(), number)
    except (ParseError, CapacityError):
        raise
    except Exception:
        raise ParseError("Cannot extract text from the PDF.") from None


def _custom(parser: Parser, data: bytes, label: str, limits: ParseLimits) -> Iterator[Page]:
    try:
        yield from parser.parse(data, source=label, limits=limits)
    except Exception:
        raise ParseError("The supplied parser failed.") from None


def _read_source(source: FileSource | TextSource, limits: ParseLimits) -> bytes:
    if isinstance(source, TextSource):
        if not isinstance(source.text, str):
            raise TypeError("TextSource requires a string.")
        if len(source.text) > limits.max_bytes:
            raise CapacityError("Source exceeds max_bytes.")
        try:
            data = source.text.encode()
        except UnicodeError:
            raise ParseError("Invalid UTF-8 text.") from None
    else:
        data = _file_bytes(source.path, limits.max_bytes)
    if len(data) > limits.max_bytes:
        raise CapacityError("Source exceeds max_bytes.")

    return data


def _pages(
    source: FileSource | TextSource, parser: Parser | None, limits: ParseLimits, data: bytes
) -> Iterator[Page]:
    if parser is not None:
        yield from _custom(parser, data, source.source, limits)
    elif isinstance(source, FileSource) and source.path.suffix.lower() == ".pdf":
        yield from _pdf(data, limits)
    elif isinstance(source, TextSource) or source.path.suffix.lower() in {".md", ".txt"}:
        try:
            yield Page(data.decode())
        except UnicodeError:
            raise ParseError("Expected a UTF-8 text file.") from None
    else:
        raise CapabilityError("Supply a custom parser or choose a .txt, .md or .pdf file.")


def _split(page: Page, limit: int) -> Iterator[Chunk]:
    """Prefer whitespace and hard-wrap long words only at grapheme boundaries."""
    text = page.text
    start = space = 0
    for cluster in regex.finditer(r"\X", text):
        if cluster.end() - cluster.start() > limit:
            raise CapacityError("A grapheme exceeds chunk_chars.")
        if cluster.end() - start > limit:
            end = space if space > start and cluster.end() - space <= limit else cluster.start()
            yield Chunk(text[start:end], page.page, start, end)
            start = end
        if cluster.group().isspace():
            space = cluster.end()
    if start < len(text):
        yield Chunk(text[start:], page.page, start, len(text))


_DEFAULT_LIMITS = ParseLimits()


def parse_source(
    source: FileSource | TextSource,
    *,
    parser: Parser | None = None,
    limits: ParseLimits = _DEFAULT_LIMITS,
) -> tuple[Chunk, ...]:
    """Validate the whole source before returning any chunks for publication."""
    return _prepare_source(source, parser=parser, limits=limits)[0]


def _prepare_source(
    source: FileSource | TextSource, *, parser: Parser | None, limits: ParseLimits
) -> tuple[tuple[Chunk, ...], str]:
    if not isinstance(source, FileSource | TextSource):
        raise TypeError("Supply a FileSource or TextSource.")
    label = source.source
    if not isinstance(label, str) or len(label) > 1024 or not label.strip():
        raise ValueError("Provide a nonblank source label of at most 1024 characters.")
    try:
        label.encode()
    except UnicodeError:
        raise ValueError("Source labels must be valid UTF-8.") from None

    data = _read_source(source, limits)
    chunks: list[Chunk] = []
    total = 0
    previous: int | None = None
    for count, page in enumerate(_pages(source, parser, limits, data), 1):
        if count > limits.max_pages:
            raise CapacityError("Parser output exceeds max_pages.")
        if not isinstance(page, Page) or not isinstance(page.text, str):
            raise ParseError("A parser must return Page objects with text.")
        if page.page is not None and (
            type(page.page) is not int or not 1 <= page.page <= 2**31 - 1
        ):
            raise ParseError("Expected a positive page number.")
        if count > 1 and (previous is None or page.page is None or page.page <= previous):
            raise ParseError("Multiple pages require increasing page numbers.")
        previous = page.page
        total += len(page.text)
        if total > limits.max_chars:
            raise CapacityError("Extracted text exceeds max_chars.")
        try:
            page.text.encode()
        except UnicodeError:
            raise ParseError("The parser returned invalid UTF-8 text.") from None
        for chunk in _split(page, limits.chunk_chars):
            if len(chunks) >= limits.max_chunks:
                raise CapacityError("Parser output exceeds max_chunks.")
            chunks.append(chunk)
    if not any(chunk.text.strip() for chunk in chunks):
        raise ParseError("The document contains no extracted text.")
    return tuple(chunks), hashlib.sha256(data).hexdigest()
