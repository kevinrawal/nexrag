"""Command line for local public data. JSON results go to stdout and errors to stderr."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Never

from nexrag.exceptions import ConfigError, NexRAGError

from .config import Settings
from .contracts import CapabilityError, OperationConflictError
from .sources import FileSource

_TEMPLATE = """version: 1
access: public
database: ./nexrag.sqlite
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ConfigError("Invalid arguments. Use --help for command options.")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(prog="nexrag-v1", description="Inspect and search local public text.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("init", "Write a new local configuration without overwriting files."),
        ("validate", "Check the plan offline."),
        ("doctor", "Probe local SQLite support in memory."),
        ("ingest", "Index one local file and print the committed receipt."),
        ("receipt", "Check whether an operation committed."),
        ("retrieve", "Search committed passages."),
    ):
        command = commands.add_parser(name, help=help_text, allow_abbrev=False)
        command.add_argument("--config", type=Path, default=Path("nexrag-v1.yaml"))
        if name == "ingest":
            command.add_argument("file", type=Path)
        if name in ("ingest", "receipt"):
            command.add_argument("--operation-key", required=True)
        if name == "retrieve":
            command.add_argument("query")
            command.add_argument("--top-k", type=int, default=5)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> dict[str, object]:
    path: Path = args.config
    if args.command == "init":
        with path.open("x", encoding="utf-8") as stream:
            stream.write(_TEMPLATE)
        return {"created": str(path), "database": str(path.parent / "nexrag.sqlite")}

    settings = Settings.from_yaml(path)
    if args.command == "validate":
        return settings.describe()
    if args.command == "doctor":
        return settings.doctor()
    if settings.database is None:
        raise ConfigError("Set database to a local filename for cross-command storage.")
    with settings.build() as client:
        if args.command == "ingest":
            return asdict(
                client.ingest_source(
                    FileSource(args.file),
                    operation_key=args.operation_key,
                )
            )
        if args.command == "receipt":
            receipt = client.receipt(args.operation_key)
            return {"receipt": asdict(receipt) if receipt else None}
        result = client.retrieve(args.query, top_k=args.top_k)
        return {"status": result.status, **asdict(result)}


def _error(status: int, code: str, message: str) -> int:
    print(json.dumps({"error": code, "message": message}), file=sys.stderr)
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 on success, 2 for input, 3 for runtime and 4 for key conflicts."""
    try:
        result = _run(_arguments(argv))
    except ConfigError as exc:
        return _error(2, "configuration", str(exc))
    except FileExistsError:
        return _error(2, "exists", "Choose a new configuration filename.")
    except ValueError:
        return _error(2, "input", "Check input type, size, key and retrieval limit.")
    except OperationConflictError:
        return _error(4, "operation_conflict", "Use the original request or a new key.")
    except CapabilityError:
        return _error(3, "capability", "Check the catalog, FTS5 and optional parser support.")
    except (NexRAGError, OSError, sqlite3.Error):
        return _error(3, "operation", "Check source, permissions, limits and catalog access.")
    print(json.dumps(result))
    return 3 if result.get("available") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
