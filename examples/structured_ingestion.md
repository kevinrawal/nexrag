# Ingest explicit sources with provenance

Run the following in an empty directory with the preview wheel installed.

```sh
nexrag-v1 init
nexrag-v1 validate
nexrag-v1 doctor
printf 'Paris trains leave daily.' > guide.txt
nexrag-v1 ingest guide.txt --operation-key guide-1
nexrag-v1 receipt --operation-key guide-1
nexrag-v1 retrieve trains
```

The CLI creates a version 1 YAML file. Relative database paths are interpreted from the file's directory. Pass the same file to Python or construct Settings directly. The caller owns the returned client. For use in a running loop use build_async and async with.

```python
from pathlib import Path

from nexrag.v1 import FileSource, Settings, TextSource

settings = Settings.from_yaml("nexrag-v1.yaml")
with settings.build() as engine:
    outcomes = engine.ingest_batch([
        ("timetable-1", TextSource("Berlin evening express", "timetable")),
        ("rules-1", FileSource(Path("rules.pdf"))),
    ])
    for item in outcomes:
        print(item.receipt or item.error)
    for hit in engine.retrieve("express").evidence:
        print(hit.source, hit.page, hit.start, hit.end)
```

Use the pdf extra for text PDFs. A missing file produces an independent failure. Look up the operation key with receipt before resuming and retry failed items with the same stable bytes and parser configuration. Replaying a batch reopens and parses each source. An unavailable original file cannot be re-parsed. When a receipt exists, the original commit stands. Use a new key for a new intended document.

## Boundaries

- Batches accept up to 32 distinct keys and run serially. Each input is atomic. Parser output is fully validated before publication. Changes to raw bytes, labels, extracted text or provenance under the same key conflict.
- ParseLimits defaults to 8 MiB, 256 pages, 65,536 extracted code points, 1,024 chunks and 1,024 characters per chunk. Per-call limits can only tighten configured ceilings. The local catalog caps structured documents at 65,536 characters. Offsets are half-open code-point ranges in the extracted page. Source-only edits retain them. A plain text replacement uses the simple text profile.
- Pass trusted FileSource paths explicitly. The default parser handles plain UTF-8 text and Markdown. PDF text extraction uses pypdf. Scanned images need a suitable injected parser. [Docling example and qualification](docling.md). Injected parsers are borrowed. In-process parser limits cannot bound native memory consumption, model downloads or CPU. Isolate untrusted inputs at the host boundary.
- Keep credentials outside YAML. Configure secret references as `{env: API_KEY}` or `{backend: vault, key: model_key}` and resolve explicitly with a trusted mapping. Named cloud services require host adapters. The CLI deals with public documents and prints matching text.
- Opening the earlier preview catalog transactionally adds nullable provenance columns. Existing passages keep unknown page references. Back up the file first. Older clients refuse the upgraded schema.
