# Parsing Markdown with a host-owned Docling converter

Use a converter when the application already controls how documents should be extracted. The default text and PDF paths work without Docling. This example restricts conversion to Markdown and runs locally without downloading model weights.

From the repository root, reproduce the optional integration tests on Python 3.12.

```sh
uv run --no-project --with . --with pytest --with 'docling-slim[format-markdown]==2.159.2' --with pypdf==6.12.1 python -m pytest tests/unit/test_v1_sources.py -q
```

Pass the configured converter to the adapter.

```python
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter

from nexrag.v1.sources import DoclingParser, ParseLimits, TextSource, parse_source

converter = DocumentConverter(allowed_formats=[InputFormat.MD])
parser = DoclingParser(converter)
chunks = parse_source(
    TextSource("# Station\n\nParis", source="guide.md"),
    parser=parser,
    limits=ParseLimits(max_bytes=4096, chunk_chars=128),
)
assert chunks[0].text == "Station\n\nParis"
assert chunks[0].page is None
```

## Contract and limits

- NexRAG sends bytes and the source label to the converter in a document stream. The host selects allowed formats, configures any models, controls network access and owns the converter lifetime.
- A partial or failed Docling conversion rejects the source. The adapter exports text from the converted document. Text spans use zero-based Unicode code point offsets and an exclusive end within each extracted page. Markdown syntax, tables, images and original byte positions may change or disappear during conversion.
- The local test covers the Markdown converter in Docling Slim 2.159.2. The separate PDF test exercises pypdf 6.12.1 on a generated text PDF with an empty middle page. Docling PDF, OCR, tables and other formats still need workload-specific qualification.
- An injected parser implements `parse(data, *, source, limits)` and yields `Page` objects. Use one page with `page=None` for unpaginated content. Otherwise use increasing positive page numbers. Empty pages yield no chunks. For custom wrappers, preserve one original page per object.
- The splitter keeps every extracted character, uses no overlap, and refuses to split an extended grapheme cluster. A single cluster larger than the configured chunk size fails the source. Character limits are independent of model token limits.
- Byte, page, text and chunk checks bound what NexRAG accepts. A converter can allocate memory or perform I/O before yielding a page. Isolate untrusted inputs in a constrained worker, restrict paths to approved files and enforce process-level memory, CPU, time and egress limits. The SDK does not sandbox injected code.
