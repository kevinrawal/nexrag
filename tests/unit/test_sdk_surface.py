"""Public import boundaries for the v1 SDK and the preserved legacy facade."""

import subprocess
import sys
import textwrap


def test_v1_public_paths_share_client_and_base_error_without_optional_imports() -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        blocked = ("openai", "anthropic", "google", "groq", "ollama", "chromadb",
                   "pinecone", "sentence_transformers", "cohere", "presidio_analyzer", "numpy")

        class BlockProviders(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in blocked:
                    raise AssertionError(f"unexpected provider import: {fullname}")
                return None

        sys.meta_path.insert(0, BlockProviders())
        import nexrag
        import nexrag.v1 as v1
        from nexrag.exceptions import NexRAGError

        assert nexrag.NexRAG is v1.NexRAG
        assert nexrag.AsyncNexRAG is v1.AsyncNexRAG
        assert nexrag.NexRAGError is v1.NexRAGError is NexRAGError
        for name in ("CapabilityError", "CatalogError", "OperationConflictError",
                     "RevisionConflictError", "AccessDeniedError", "SQLiteIndexProfile", "Region",
                     "IndexSnapshot", "IndexUnavailable"):
            assert getattr(nexrag, name) is getattr(v1, name)
        assert "nexrag.legacy" not in sys.modules
        assert "nexrag._factory" not in sys.modules
        assert not any(name.startswith("nexrag.core") for name in sys.modules)
        assert issubclass(nexrag.IndexUnavailable, nexrag.CatalogError)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "catalog.db"
            profile = nexrag.SQLiteIndexProfile("transit", "v1", 2)
            with nexrag.NexRAG(database=path, index_profile=profile) as client:
                client.ingest("timetable", operation_key="notice")
                result = client.search_indexed("timetable", strategy="lexical", encoder=object())
                assert result.result.status == "ok"
                assert result.branch_ranks == ((1, None),)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_legacy_facade_remains_an_explicit_separate_import() -> None:
    script = textwrap.dedent(
        """
        import sys
        import nexrag
        assert "nexrag.legacy" not in sys.modules
        from nexrag.legacy import NexRAG as LegacyNexRAG
        from nexrag.v1 import NexRAG as V1NexRAG
        from nexrag.exceptions import NexRAGError
        assert LegacyNexRAG is not V1NexRAG
        assert issubclass(NexRAGError, Exception)
        client = LegacyNexRAG(ingestion=object(), query=object())
        assert client is not None
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
