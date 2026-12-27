"""Verify a shared catalog with alternating candidate and published 1.0.0 wheels."""

import argparse
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

import nexrag
import nexrag.v1 as v1


class Encoder:
    revision = "qualification-v1"

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def encode(self, text: str) -> tuple[float, ...]:
        self.inputs.append(text)
        return (0.33, 0.58)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument(
        "phase",
        choices=(
            "seed",
            "original-cold",
            "original-warm",
            "old-write",
            "edited-cold",
            "edited-warm",
        ),
    )
    parser.add_argument(
        "--candidate-version",
        default="1.0.0",
        help="Expected package version for the candidate phases.",
    )
    args = parser.parse_args()
    phase = args.phase
    published = phase in ("seed", "old-write")
    expected_version = "1.0.0" if published else args.candidate_version
    assert nexrag.NexRAG is v1.NexRAG
    assert version("nexrag") == nexrag.__version__ == expected_version
    assert "nexrag.legacy" not in sys.modules

    if published:
        assert not hasattr(nexrag, "SQLiteVectorProfile")
        with nexrag.NexRAG(database=args.catalog) as client:
            if phase == "seed":
                client.ingest("station original", operation_key="create")
            else:
                old = client.receipt("create")
                assert old is not None and old.active_revision
                result = client.search_exact("station", strategy="lexical")
                assert [hit.text for hit in result.result.evidence] == ["station original"]
                client.update(
                    old.document_id,
                    "station edited",
                    expected_revision=old.active_revision,
                    operation_key="edit",
                )
    else:
        profile = nexrag.SQLiteVectorProfile("qualification/rollback", Encoder.revision, 2)
        with nexrag.NexRAG(database=args.catalog, vector_profile=profile) as client:
            encoder = Encoder()
            result = client.search_exact("station", encoder=encoder)
            text = "station edited" if phase.startswith("edited") else "station original"
            assert [hit.text for hit in result.result.evidence] == [text]
            assert encoder.inputs == (["station"] if phase.endswith("warm") else [text, "station"])
        with sqlite3.connect(args.catalog) as db:
            assert db.execute("SELECT count(*) FROM vector_cache_v1").fetchone() == (1,)

    print(f"{phase} passed (NexRAG {expected_version}, {nexrag.__file__})")


if __name__ == "__main__":
    main()
