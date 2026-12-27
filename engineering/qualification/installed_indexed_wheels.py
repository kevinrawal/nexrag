"""Rehearse a public catalog upgrade and rollback across installed NexRAG wheels."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nexrag import NexRAG

ORIGINAL = "Station tram boarding"
REPLACEMENT = "Station bus boarding"
PUBLISHED_VERSION = "1.1.0"
PUBLISHED_PHASES = {"seed", "update", "delete"}


class TimetableEncoder:
    revision = "timetable-v1"

    def encode(self, text: str) -> tuple[float, ...]:
        return (0.0, 1.0) if "bus" in text else (1.0, 0.0)


def check_runtime(phase: str, wheel: Path) -> dict:
    import nexrag
    import nexrag.v1 as v1

    dist = distribution("nexrag")
    module = Path(nexrag.__file__).resolve()
    assert sys.flags.isolated
    assert module.is_relative_to(Path(sys.prefix).resolve()), module
    assert module == dist.locate_file("nexrag/__init__.py").resolve(), module
    assert nexrag.NexRAG is v1.NexRAG and dist.version == nexrag.__version__
    assert "nexrag.legacy" not in sys.modules and "numpy" not in sys.modules

    published = phase in PUBLISHED_PHASES
    indexed = not published and phase != "base"
    source = dist.read_text("direct_url.json")
    assert hasattr(nexrag, "SQLiteIndexProfile") != published
    assert hasattr(nexrag.NexRAG, "build_index") != published
    assert ("indexed" in dist.metadata.get_all("Provides-Extra", [])) != published
    assert (find_spec("numpy") is not None) == indexed
    if published:
        assert source is None and dist.version == PUBLISHED_VERSION
    else:
        assert source is not None and json.loads(source)["url"] == wheel.as_uri()

    core = []
    for requirement in dist.requires or ():
        spec, _, marker = requirement.partition(";")
        if not re.search(r"\bextra\b", marker):
            name = re.match(r"[a-zA-Z0-9._-]+", spec)
            assert name is not None, requirement
            core.append(re.sub(r"[-_.]+", "-", name[0].lower()))
    return {
        "phase": phase,
        "module": str(module),
        "nexrag": dist.version,
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "numpy": version("numpy") if indexed else None,
        "core_dependencies": sorted(core),
    }


def active_passage(client: NexRAG, operation: str, text: str) -> tuple[str, str, str]:
    receipt = client.receipt(operation)
    assert receipt is not None and receipt.active_revision is not None
    passage = receipt.document_id, receipt.active_revision, text
    (hit,) = client.search_exact("station", strategy="lexical").result.evidence
    assert (hit.document_id, hit.revision, hit.text) == passage
    return passage


def require_unavailable(client: NexRAG, encoder: TimetableEncoder) -> None:
    from nexrag import IndexUnavailable

    try:
        client.search_indexed("station", encoder=encoder)
    except IndexUnavailable:
        return
    raise AssertionError("Dense search accepted a missing or stale generation")


def run_phase(phase: str, catalog: Path, wheel: Path) -> dict:
    from nexrag import NexRAG

    report = check_runtime(phase, wheel)
    if phase == "base":
        with NexRAG() as client:
            client.ingest(ORIGINAL)
            assert [hit.text for hit in client.retrieve("station").evidence] == [ORIGINAL]
        assert "numpy" not in sys.modules
    elif phase in PUBLISHED_PHASES:
        with NexRAG(database=catalog) as client:
            if phase == "seed":
                client.ingest(ORIGINAL, operation_key="seed")
                active_passage(client, "seed", ORIGINAL)
            elif phase == "update":
                document, revision, _ = active_passage(client, "seed", ORIGINAL)
                client.update(
                    document, REPLACEMENT, expected_revision=revision, operation_key="edit"
                )
                active_passage(client, "edit", REPLACEMENT)
            else:
                document, revision, _ = active_passage(client, "edit", REPLACEMENT)
                client.delete(document, expected_revision=revision, operation_key="delete")
                assert client.search_exact("station", strategy="lexical").result.evidence == ()
    else:
        from nexrag import SQLiteIndexProfile

        encoder = TimetableEncoder()
        profile = SQLiteIndexProfile("qualification/timetable", encoder.revision, 2)
        with NexRAG(database=catalog, index_profile=profile) as client:
            if phase == "restore":
                client.reset_index_after_restore()
            require_unavailable(client, encoder)
            if phase == "after-delete":
                assert client.search_exact("station", strategy="lexical").result.evidence == ()
                expected = []
            elif phase == "after-update":
                expected = [active_passage(client, "edit", REPLACEMENT)]
            else:
                expected = [active_passage(client, "seed", ORIGINAL)]
            snapshot = client.build_index(encoder)
            assert snapshot.count == len(expected)
            hits = client.search_indexed("station", encoder=encoder).result.evidence
            assert [(hit.document_id, hit.revision, hit.text) for hit in hits] == expected
            if phase == "restore":
                assert client.cleanup_index()
            report.update(
                generation=snapshot.generation,
                incarnation=snapshot.version.incarnation,
                epoch=snapshot.version.epoch,
                count=snapshot.count,
            )
    return report


def copy_catalog(source: Path, destination: Path) -> None:
    with (
        closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original,
        closing(sqlite3.connect(destination)) as copy,
    ):
        original.backup(copy)


def rehearse(base: Path, indexed: Path, published: Path, wheel: Path) -> None:
    # Resolve the environment directories, since Unix venv executables may be symlinks.
    assert len({runtime.parent.resolve() for runtime in (base, indexed, published)}) == 3
    with TemporaryDirectory(prefix="nexrag-indexed-wheel-") as directory:
        catalog = Path(directory, "timetable.db")
        backup = Path(directory, "backup.db")

        def run(runtime: Path, phase: str) -> dict:
            result = subprocess.run(
                [
                    str(runtime),
                    "-I",
                    str(Path(__file__).resolve()),
                    "--phase",
                    phase,
                    str(catalog),
                    str(wheel),
                ],
                cwd=directory,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
                timeout=60,
            )
            print(result.stdout.strip(), flush=True)
            return json.loads(result.stdout)

        base_report = run(base, "base")
        seed = run(published, "seed")
        assert base_report["core_dependencies"] == seed["core_dependencies"]
        first = run(indexed, "upgrade")
        copy_catalog(catalog, backup)
        run(published, "update")
        edited = run(indexed, "after-update")
        run(published, "delete")
        deleted = run(indexed, "after-delete")
        copy_catalog(backup, catalog)
        restored = run(indexed, "restore")

        snapshots = (first, edited, deleted, restored)
        assert len({item["generation"] for item in snapshots}) == len(snapshots)
        assert len({item["incarnation"] for item in snapshots}) == 1
        assert [item["epoch"] - first["epoch"] for item in snapshots] == [0, 1, 2, 0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", help=argparse.SUPPRESS)
    parser.add_argument("paths", nargs="+", type=Path, metavar="PATH")
    args = parser.parse_args()
    if args.phase:
        catalog, wheel = args.paths
        print(json.dumps(run_phase(args.phase, catalog, wheel)))
    else:
        if len(args.paths) != 4:
            parser.error(
                "expected base Python, indexed Python, published Python, and candidate wheel"
            )
        rehearse(*(path.absolute() for path in args.paths))


if __name__ == "__main__":
    main()
