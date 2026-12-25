"""Versioned local settings shared by the SDK and CLI. Loading never opens a catalog."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Hashable, Mapping
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_serializer,
    field_validator,
)
from yaml.nodes import MappingNode

from nexrag.exceptions import ConfigError

from ._clients import AsyncNexRAG, NexRAG
from .sources import ParseLimits

_MAX_BYTES = 65_536
_MAX_FILES = 8
_Name = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]{0,127}$")]


class _StrictLoader(yaml.SafeLoader):
    """Do not let duplicate or implicit non-string keys change the selected plan."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen = set()
        for key, _ in node.value:
            if key.tag != "tag:yaml.org,2002:str" or key.value in seen:
                raise ConfigError(f"Use unique text keys at line {key.start_mark.line + 1}.")
            seen.add(key.value)
        return super().construct_mapping(node, deep)


def _read(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            raise ConfigError("Select a readable YAML file.")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ConfigError(f"Limit each YAML file to {_MAX_BYTES} bytes.")
        data = raw.decode("utf-8")
        depth = 0
        for event in yaml.parse(data, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.ScalarEvent):
                event.value.encode("utf-8")
            if getattr(event, "anchor", None) or getattr(event, "tag", None):
                raise ConfigError("Remove YAML tags, anchors and aliases.")
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
                if depth > 12:
                    raise ConfigError("Reduce YAML nesting to at most 12 levels.")
            elif isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
        result = yaml.load(data, Loader=_StrictLoader)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark
        where = f" at line {mark.line + 1}" if mark else ""
        raise ConfigError(f"Fix malformed YAML{where}.") from None
    except (yaml.YAMLError, OSError, ValueError, OverflowError):
        raise ConfigError("Provide readable UTF-8 YAML with valid scalar values.") from None
    if not isinstance(result, dict) or "version" not in result:
        raise ConfigError("Use a single YAML mapping with version 1.")
    return result


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class SecretRef(_StrictModel):
    """Reference an environment variable and resolve only at point of use."""

    env: _Name

    def resolve(self, environ: Mapping[str, str] | None = None) -> SecretStr:
        value = (os.environ if environ is None else environ).get(self.env)
        if not isinstance(value, str) or not value:
            raise ConfigError("Set the referenced environment variable before use.")
        return SecretStr(value)


class SecretBackend(Protocol):
    """A trusted, host-owned secrets manager. The caller handles its lifecycle."""

    def get(self, key: str, /) -> str: ...


class ManagedSecretRef(_StrictModel):
    """Only a registered host binding may handle this secret address."""

    backend: _Name
    key: str = Field(min_length=1, max_length=1024, repr=False)

    def resolve(self, backends: Mapping[str, SecretBackend]) -> SecretStr:
        try:
            value = backends[self.backend].get(self.key)
        except Exception:
            raise ConfigError("Check the configured secret binding and its access.") from None
        if not isinstance(value, str) or not value:
            raise ConfigError("The secret binding must return a non-empty string.")
        return SecretStr(value)


class Settings(_StrictModel):
    """Public lexical profile. Relative Python paths are based on the current directory."""

    version: Literal[1] = 1
    access: Literal["public"] = "public"
    database: Path | None = None
    limits: ParseLimits = Field(default_factory=ParseLimits)
    secrets: Mapping[_Name, SecretRef | ManagedSecretRef] = Field(
        default_factory=dict, repr=False, validate_default=True
    )

    @field_validator("version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("Use integer version 1.")
        return value

    @field_validator("database", mode="before")
    @classmethod
    def _database(cls, value: object) -> Path | None:
        if value is None:
            return None
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Provide a local database filename.")
        filename = str(value)
        filename.encode("utf-8")
        if "\x00" in filename or os.path.basename(filename) in {"", ".", "..", ":memory:"}:
            raise ValueError("Provide a local database filename.")
        return Path(value).absolute()

    @field_validator("limits", mode="before")
    @classmethod
    def _limits(cls, value: object) -> object:
        if isinstance(value, dict):
            try:
                return ParseLimits(**value)
            except (TypeError, ValueError):
                raise ValueError("Use known fields and positive integer parser limits.") from None
        return value

    @field_validator("secrets")
    @classmethod
    def _freeze(
        cls, value: Mapping[str, SecretRef | ManagedSecretRef]
    ) -> Mapping[str, SecretRef | ManagedSecretRef]:
        return MappingProxyType(dict(value))

    @field_serializer("secrets")
    def _references(
        self, value: Mapping[str, SecretRef | ManagedSecretRef]
    ) -> dict[str, dict[str, str]]:
        return {name: ref.model_dump() for name, ref in value.items()}

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: object) -> Self:
        """Overlay parent, child and Python fields in that order. Parser limits merge by key."""
        seen: set[Path] = set()

        def overlay(base: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
            result = base | current
            if isinstance(base.get("limits"), dict) and isinstance(current.get("limits"), dict):
                result["limits"] = base["limits"] | current["limits"]
            return result

        def resolve(file: Path) -> dict[str, Any]:
            try:
                file = file.resolve()
            except (OSError, RuntimeError, ValueError):
                raise ConfigError("Provide a valid configuration path.") from None
            if file in seen or len(seen) >= _MAX_FILES:
                raise ConfigError("Remove parent cycles and use at most eight files.")
            seen.add(file)
            fields = _read(file)
            parent = fields.pop("extends", None)
            if parent is not None:
                if not isinstance(parent, str) or not parent.strip():
                    raise ConfigError("Set extends to one parent filename.")
                fields = overlay(resolve(file.parent / parent), fields)
            database = fields.get("database")
            if isinstance(database, str):
                try:
                    cls._database(database)
                except ValueError:
                    raise ConfigError("Provide a valid local database filename.") from None
                fields["database"] = file.parent / database
            cls.model_validate(fields)
            return fields

        try:
            return cls.model_validate(overlay(resolve(Path(path)), overrides))
        except ValidationError as exc:
            error = exc.errors(include_input=False)[0]
            first = error["loc"][0] if error["loc"] else ""
            field = first if first in cls.model_fields else "unknown field"
            raise ConfigError(f"Check {field} against the version 1 settings schema.") from None

    def to_yaml(self) -> str:
        """Export resolved settings with absolute paths and unresolved secret references."""
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

    def describe(self) -> dict[str, object]:
        """Inspect the plan offline without displaying paths, environment names or secrets."""
        plan = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return {
            "version": self.version,
            "access": self.access,
            "storage": "sqlite_fts5" if self.database else "memory",
            "limits": asdict(self.limits),
            "fingerprint": hashlib.sha256(plan.encode()).hexdigest(),
        }

    def doctor(self) -> dict[str, object]:
        """Probe local FTS5 availability in memory. Never touch the configured file."""
        available = True
        if self.database:
            try:
                with closing(sqlite3.connect(":memory:")) as conn:
                    conn.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
            except sqlite3.Error:
                available = False
        return {**self.describe(), "available": available}

    def build(self) -> NexRAG:
        """The caller owns this new client."""
        return NexRAG(database=self.database, limits=self.limits)

    def build_async(self) -> AsyncNexRAG:
        """The caller owns this new asynchronous client."""
        return AsyncNexRAG(database=self.database, limits=self.limits)
