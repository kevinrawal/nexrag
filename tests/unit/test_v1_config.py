"""Offline settings, credential handling and local command-line behavior."""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from nexrag.exceptions import ConfigError
from nexrag.v1.cli import main
from nexrag.v1.config import SecretRef, Settings
from nexrag.v1.sources import ParseLimits


def test_yaml_equivalence_and_late_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "trial.yaml"
    config.write_text(
        "version: 1\ndatabase: rail.sqlite\nlimits: {chunk_chars: 42}\n"
        "secrets: {encoder: {env: DEMO_KEY}}\n"
    )
    monkeypatch.delenv("DEMO_KEY", raising=False)
    typed = Settings(
        database=tmp_path / "rail.sqlite",
        limits=ParseLimits(chunk_chars=42),
        secrets={"encoder": SecretRef(env="DEMO_KEY")},
    )
    loaded = Settings.from_yaml(config)
    assert loaded == typed
    assert loaded.describe() == typed.describe()
    assert not (tmp_path / "rail.sqlite").exists()
    assert "DEMO_KEY" not in repr(loaded.describe())
    assert str(tmp_path) not in repr(loaded.describe())
    assert "env" in Settings.model_json_schema()["$defs"]["SecretRef"]["properties"]
    with pytest.raises(ConfigError):
        loaded.secrets["encoder"].resolve()
    monkeypatch.setenv("DEMO_KEY", "do-not-copy")
    key = loaded.secrets["encoder"].resolve()
    assert key.get_secret_value() == "do-not-copy"
    assert "do-not-copy" not in repr((key, loaded, loaded.describe(), loaded.to_yaml()))
    config.write_text(loaded.to_yaml())
    assert Settings.from_yaml(config) == typed
    with pytest.raises(TypeError):
        loaded.secrets["encoder"] = SecretRef(env="CHANGE")


def test_parent_paths_are_relative_to_declaring_file(tmp_path: Path) -> None:
    parent = tmp_path / "parent.yaml"
    parent.write_text("version: 1\ndatabase: parent.db\n")
    child = tmp_path / "profiles" / "child.yaml"
    child.parent.mkdir()
    child.write_text("version: 1\nextends: ../parent.yaml\n")
    assert Settings.from_yaml(child).database == tmp_path / "parent.db"
    child.write_text("version: 1\nextends: ../parent.yaml\ndatabase: child.db\n")
    assert Settings.from_yaml(child).database == child.parent / "child.db"
    override = tmp_path / "other.db"
    assert Settings.from_yaml(child, database=override).database == override
    parent.write_text("version: 1\nextends: profiles/child.yaml\n")
    with pytest.raises(ConfigError, match="cycles"):
        Settings.from_yaml(child)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "[1]",
        "version: 2",
        "version: true",
        "version: 1.0",
        "version: 1\nversion: 1",
        "version: 1\naccess: protected",
        "version: 1\ndatabase: ':memory:'",
        "version: 1\ndatabase: 32",
        "version: 1\nlimits: {chunk_chars: 0}",
        "version: 1\nlimits: {chunk_chars: '1'}",
        "version: 1\nlimits: {mystery: 1}",
        "version: 1\nlimits: &x {max_bytes: 1}\nother: *x",
        "version: 1\nsecrets: {encoder: do-not-copy}",
        "version: 1\nsecrets: {encoder: {env: DEMO, env: VALUE}}",
        "version: 1\nsecrets: {encoder: {env: 'do-not-copy!'}}",
        "version: 1\ndo-not-copy: hidden",
        "version: 1\ndatabase: !!python/object/apply:os.system ['do-not-copy']",
        "version: 1\n---\nversion: 1",
        "version: 1\nlimits: [do-not-copy",
        "version: 1\nlimits: " + "[" * 100 + "]" * 100,
        pytest.param("version: 1\n#" + "z" * 65536, id="oversized-yaml"),
    ],
)
def test_invalid_settings_exclude_raw_values(tmp_path: Path, content: str) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError) as caught:
        Settings.from_yaml(path)
    assert "do-not-copy" not in str(caught.value)


def test_python_rejects_untyped_credentials() -> None:
    with pytest.raises(ValidationError) as caught:
        Settings.model_validate({"secrets": {"model": "do-not-copy"}})
    assert "do-not-copy" not in str(caught.value)


def test_client_construction_does_not_connect(tmp_path: Path) -> None:
    path = tmp_path / "local.db"
    profile = Settings(database=path)
    with profile.build() as writer:
        assert not path.exists()
        first = writer.ingest("Rail", operation_key="entry")

    async def run() -> None:
        async with profile.build_async() as reader:
            assert await reader.receipt("entry") == first

    asyncio.run(run())


def test_cli_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert json.loads(capsys.readouterr().out)["database"] == "nexrag.sqlite"
    assert main(["init"]) == 2
    assert json.loads(capsys.readouterr().err)["error"] == "exists"
    assert main(["validate"]) == 0
    assert json.loads(capsys.readouterr().out)["storage"] == "sqlite_fts5"
    assert main(["doctor"]) == 0
    assert json.loads(capsys.readouterr().out)["available"]
    assert not Path("nexrag.sqlite").exists()

    Path("guide.txt").write_text("Rail guide to Paris.")
    args = ["ingest", "guide.txt", "--operation-key", "example"]
    assert main(args) == 0
    created = json.loads(capsys.readouterr().out)
    assert main(["receipt", "--operation-key", "example"]) == 0
    assert json.loads(capsys.readouterr().out)["receipt"] == created
    assert main(["retrieve", "Paris", "--top-k", "1"]) == 0
    hit = json.loads(capsys.readouterr().out)["evidence"][0]
    assert hit["document_id"] == created["document_id"]
    assert hit["text"] == "Rail guide to Paris."
    Path("guide.txt").write_text("Rome")
    assert main(args) == 4
    assert json.loads(capsys.readouterr().err)["error"] == "operation_conflict"
    assert main(["retrieve", "Rome"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "insufficient_evidence"


def test_offline_cli_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unavailable(*args: object) -> None:
        raise sqlite3.OperationalError("do-not-copy")

    monkeypatch.setattr(sqlite3, "connect", unavailable)
    path = tmp_path / "config.yaml"
    path.write_text("version: 1\ndatabase: example.db")
    opts = ["--config", str(path)]
    assert main(["validate", *opts]) == 0
    capsys.readouterr()
    assert main(["doctor", *opts]) == 3
    assert json.loads(capsys.readouterr().out)["available"] is False
    path.write_text("version: 1")
    assert main(["retrieve", "do-not-copy", *opts]) == 2
    assert main(["retrieve", "--bad-argument=do-not-copy"]) == 2
    path.write_text("version: 1\nsecrets: {test: do-not-copy}")
    assert main(["validate", *opts]) == 2
    assert "do-not-copy" not in capsys.readouterr().err


def test_borrowed_secret_binding_is_lazy_and_redacts_failure(tmp_path: Path) -> None:
    from nexrag.v1.config import ManagedSecretRef

    calls: list[str] = []

    class Borrowed:
        def get(self, key: str) -> str:
            calls.append(key)
            if len(calls) > 1:
                raise RuntimeError("do-not-copy")
            return "do-not-copy"

    config = tmp_path / "service.yaml"
    config.write_text(
        "version: 1\nsecrets: {encoder: {backend: tenant_store, key: provider/encoder}}"
    )
    profile = Settings.from_yaml(config)
    assert Settings.from_yaml(config) == profile
    assert "provider/encoder" not in str(profile.describe())
    assert not calls
    handle = profile.secrets["encoder"]
    assert isinstance(handle, ManagedSecretRef)
    backend = Borrowed()
    assert handle.resolve({"tenant_store": backend}).get_secret_value() == "do-not-copy"
    assert "do-not-copy" not in profile.to_yaml()
    with pytest.raises(ConfigError) as caught:
        handle.resolve({"tenant_store": backend})
    assert "do-not-copy" not in str(caught.value)
    assert calls == ["provider/encoder", "provider/encoder"]


def test_inherited_budgets_preserved(tmp_path: Path) -> None:
    parent = tmp_path / "base.yaml"
    parent.write_text("version: 1\nlimits: {max_bytes: 8}\n")
    child = tmp_path / "profile.yaml"
    child.write_text("version: 1\nextends: base.yaml\nlimits: {chunk_chars: 4}\n")
    settings = Settings.from_yaml(child, limits={"max_pages": 2})
    assert settings.limits == ParseLimits(max_bytes=8, max_pages=2, chunk_chars=4)


def test_cli_handles_input_and_runtime_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["validate"]) == 2
    assert main(["init"]) == 0
    assert main(["retrieve", "do-not-copy"]) == 3
    assert main(["ingest", "missing.txt", "--operation-key", "example"]) == 3
    assert main(["retrieve", "do-not-copy", "--top-k", "0"]) == 2
    assert "do-not-copy" not in capsys.readouterr().err


@pytest.mark.parametrize("name", [".", "..", "nested/..", "nested/.", "directory/", "\ud800"])
def test_database_path_parity(tmp_path: Path, name: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(f"version: 1\ndatabase: {json.dumps(name)}\n")
    with pytest.raises(ValidationError):
        Settings.model_validate({"database": name})
    with pytest.raises(ConfigError):
        Settings.from_yaml(path)
