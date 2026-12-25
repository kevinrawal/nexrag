"""Two clients, one collection, a cached answer source and a revoked reader."""

from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag.v1 import AccessDeniedError, Action, EvidenceCache, Grant, NexRAG, Scope, SessionStore


class GuidePolicy:
    def __init__(self) -> None:
        self.published: str | None = None
        self.revoked = False

    def authorize(self, scope: Scope, action: Action) -> Grant:
        if scope.tenant == "rail" and scope.collection == "guide":
            if scope.principal == "editor":
                return Grant("editor-1")
            if (
                scope.principal == "reader"
                and not self.revoked
                and self.published
                and action in {"retrieve", "session"}
            ):
                return Grant("reader-1", frozenset({self.published}))
        raise AccessDeniedError()


def run(path: Path) -> None:
    policy = GuidePolicy()
    with (
        NexRAG(database=path, scope=Scope("rail", "guide", "editor"), policy=policy) as editor,
        NexRAG(
            database=path,
            scope=Scope("rail", "guide", "reader"),
            policy=policy,
            cache=EvidenceCache(),
            sessions=SessionStore(),
        ) as reader,
    ):
        policy.published = editor.ingest("Paris trains", operation_key="a").document_id
        editor.ingest("Berlin trains", operation_key="b")
        first = reader.retrieve("trains")
        cached = reader.retrieve("trains")
        assert first.trace_id != cached.trace_id
        assert [e.text for e in cached.evidence] == ["Paris trains"]
        reader.remember("trip", "trains", cached, expected_version=0)
        policy.revoked = True
        try:
            reader.retrieve("trains")
        except AccessDeniedError:
            print("Revoked reader cannot reuse cached evidence.")
        else:
            raise AssertionError
        try:
            reader.history("trip")
        except AccessDeniedError:
            print("Revoked reader cannot replay history.")
        else:
            raise AssertionError
        print("Editor still sees", len(editor.retrieve("trains").evidence), "passages.")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        run(Path(folder) / "trains.db")
