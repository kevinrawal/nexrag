"""Contracts for bounded source parsing, extraction and provenance."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from nexrag.v1 import CapabilityError, CapacityError, NexRAG
from nexrag.v1.sources import (
    Chunk,
    DoclingParser,
    FileSource,
    Page,
    ParseError,
    ParseLimits,
    TextSource,
    parse_source,
)


def test_text_is_literal_and_preserves_newlines(tmp_path: Path) -> None:
    path = tmp_path / "notes.MD"
    path.write_bytes(b"private\r\nnotes")
    (literal,) = parse_source(TextSource(str(path), "manual.pdf"))
    assert literal.text == str(path)
    source = FileSource(path)
    assert source.source == path.name
    assert str(path) not in repr(source)
    (actual,) = parse_source(source)
    assert actual == Chunk("private\r\nnotes", None, 0, 14)
    assert "private" not in repr(actual)


def test_split_preserves_graphemes_short_tails_and_offsets() -> None:
    clusters = ["e\u0301", "🏳️‍🌈", "🇯🇵", "🚴🏽", "\r\n", "👩‍💻"]
    text = "x" * 512 + "\n\nKey exception. " + "".join(clusters) * 5
    for size in (4, 8, 20, 512):
        pieces = parse_source(TextSource(text, "manual"), limits=ParseLimits(chunk_chars=size))
        assert "".join(part.text for part in pieces) == text
        previous = 0
        for part in pieces:
            assert part.start == previous
            assert part.text == text[part.start : part.end]
            assert 0 < len(part.text) <= size
            previous = part.end
        for cluster in clusters:
            assert sum(chunk.text.count(cluster) for chunk in pieces) == 5
    with pytest.raises(CapacityError, match="grapheme"):
        parse_source(TextSource("🇯🇵", "flag"), limits=ParseLimits(chunk_chars=1))


def test_input_limits_are_checked_before_parser(tmp_path: Path) -> None:
    class Unreachable:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> list[Page]:
            pytest.fail("A parser must not receive oversized input.")

    path = tmp_path / "data.bin"
    path.write_bytes(b"abcd")
    for value in (FileSource(path), TextSource("🇯🇵", "flag")):
        with pytest.raises(CapacityError, match="max_bytes"):
            parse_source(value, parser=Unreachable(), limits=ParseLimits(max_bytes=3))


def test_expansion_limits_and_early_exit() -> None:
    class Endless:
        emitted = 0

        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> Iterator[Page]:
            assert data == b"a" and source == "guide"
            while True:
                self.emitted += 1
                yield Page("Paris", self.emitted)

    for kind in ("max_pages", "max_chars", "max_chunks"):
        parser = Endless()
        with pytest.raises(CapacityError, match=kind):
            parse_source(TextSource("a", "guide"), parser=parser, limits=ParseLimits(**{kind: 1}))
        assert parser.emitted <= 2


def test_injected_parser_preserves_pages_and_raw_input(tmp_path: Path) -> None:
    class Custom:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> list[Page]:
            assert data == b"\x00\xff" and source == "items.bin" and limits.chunk_chars == 4
            return [Page("train", 2), Page("train", 3)]

    path = tmp_path / "items.bin"
    path.write_bytes(b"\x00\xff")
    with pytest.raises(CapabilityError):
        parse_source(FileSource(path))
    assert parse_source(FileSource(path), parser=Custom(), limits=ParseLimits(chunk_chars=4)) == (
        Chunk("trai", 2, 0, 4),
        Chunk("n", 2, 4, 5),
        Chunk("trai", 3, 0, 4),
        Chunk("n", 3, 4, 5),
    )


@pytest.mark.parametrize(
    "pages",
    [
        [],
        ["bad"],
        [Page("   ")],
        [Page("\ud800")],
        [Page("a", -1)],
        [Page("a", True)],
        [Page("a"), Page("b")],
        [Page("a", 1), Page("b", 1)],
        [Page("a", 3), Page("b", 1)],
    ],
)
def test_invalid_output_cannot_return_partial_chunks(pages: list[Page]) -> None:
    class Custom:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> list[Page]:
            return pages

    with pytest.raises(ParseError):
        parse_source(TextSource("secret", "guide"), parser=Custom())


def test_exception_does_not_echo_input() -> None:
    class Broken:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> Iterator[Page]:
            yield Page("ok")
            raise RuntimeError(data)

    with pytest.raises(ParseError) as caught:
        parse_source(TextSource("secret", "guide"), parser=Broken())
    assert "secret" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_invalid_sources_fail_safely(tmp_path: Path) -> None:
    path = tmp_path / "secret.txt"
    with pytest.raises(ParseError) as caught:
        parse_source(FileSource(path))
    assert str(path) not in str(caught.value)
    path.write_bytes(b"\xff")
    with pytest.raises(ParseError):
        parse_source(FileSource(path))
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "pipe.txt"
        os.mkfifo(pipe)
        with pytest.raises(ParseError):
            parse_source(FileSource(pipe))
    for label in ("", " ", "x" * 1025, "\ud800"):
        with pytest.raises(ValueError):
            parse_source(TextSource("a", label))
    with pytest.raises(ParseError):
        parse_source(TextSource("\ud800", "guide"))
    for limit in (-1, 0, False, 0.5, 2**31):
        with pytest.raises(ValueError):
            ParseLimits(chunk_chars=limit)


def test_missing_pdf_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"test")
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(CapabilityError, match="nexrag\\[pdf\\]"):
        parse_source(FileSource(path))


def test_real_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    path = tmp_path / "guide.pdf"
    writer = pypdf.PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for city in ("Paris", None, "Berlin"):
        page = writer.add_blank_page(width=200, height=100)
        if city is None:
            continue
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F 12 Tf 20 50 Td ({city}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    result = parse_source(FileSource(path))
    assert [(chunk.text.strip(), chunk.page) for chunk in result] == [("Paris", 1), ("Berlin", 3)]
    with NexRAG(database=tmp_path / "demo.db") as engine:
        outcomes = engine.ingest_batch(
            [
                ("pdf", FileSource(path)),
                ("text", TextSource("Paris", "manual")),
            ]
        )
        assert all(item.receipt is not None for item in outcomes)
        (hit,) = engine.retrieve("Berlin").evidence
        assert (hit.source, hit.page, hit.start, hit.end) == ("guide.pdf", 3, 0, len(hit.text))
        assert {part.page for part in engine.retrieve("Paris").evidence} == {None, 1}
    with pytest.raises(CapacityError, match="max_pages"):
        parse_source(FileSource(path), limits=ParseLimits(max_pages=2))
    path.write_bytes(b"not a pdf")
    with pytest.raises(ParseError):
        parse_source(FileSource(path))


def test_docling_markdown() -> None:
    pytest.importorskip("marko")
    converter = pytest.importorskip("docling.document_converter")
    from docling.datamodel.base_models import InputFormat

    host = converter.DocumentConverter(allowed_formats=[InputFormat.MD])
    source = TextSource("# Station\n\nParis", "guide.md")
    (piece,) = parse_source(source, parser=DoclingParser(host))
    assert piece.text == "Station\n\nParis" and piece.page is None
    assert parse_source(source, parser=DoclingParser(host)) == (piece,)


def test_docling_page_mapping_and_partial_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from nexrag.v1 import sources

    class Document:
        pages = {3: None, 1: None}

        def export_to_text(self, *, page_no: int) -> str:
            return f"page{page_no}"

    class Converter:
        status = "success"

        def convert(self, stream, *, max_file_size, max_num_pages):
            assert stream.name == "guide.md" and stream.stream.read() == b"guide"
            assert max_file_size == 20 and max_num_pages == 3
            return SimpleNamespace(status=SimpleNamespace(value=self.status), document=Document())

    monkeypatch.setattr(
        sources, "import_module", lambda name: SimpleNamespace(DocumentStream=SimpleNamespace)
    )
    converter = Converter()
    parser = DoclingParser(converter)
    source = TextSource("guide", "guide.md")
    limits = ParseLimits(max_pages=3, max_bytes=20)
    assert parse_source(source, parser=parser, limits=limits) == (
        Chunk("page1", 1, 0, 5),
        Chunk("page3", 3, 0, 5),
    )
    converter.status = "partial_success"
    with pytest.raises(ParseError):
        parse_source(source, parser=parser, limits=limits)
