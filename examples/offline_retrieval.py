"""Sprint 1 demo. Run with the preview wheel installed. No external services."""

from nexrag.v1 import NexRAG, RevisionConflictError


def main() -> None:
    with NexRAG() as rag:
        first = rag.ingest("Paris hosts the cycling festival.", source="events")
        assert first.active_revision
        print("Before edit:", rag.retrieve("festival").evidence[0].text)
        current = rag.update(
            first.document_id,
            "Berlin hosts the cycling festival.",
            expected_revision=first.active_revision,
        )
        assert current.active_revision
        print("After edit:", rag.retrieve("festival").evidence[0].text)
        print("Search for Paris:", rag.retrieve("Paris").status)
        try:
            rag.delete(first.document_id, expected_revision=first.active_revision)
        except RevisionConflictError:
            print("Stale delete rejected. Current version preserved.")
        else:
            raise AssertionError("The stale delete should have failed")
        assert rag.retrieve("Berlin").evidence[0].revision == current.active_revision
        rag.delete(first.document_id, expected_revision=current.active_revision)
        print("After deletion:", rag.retrieve("festival").status)


if __name__ == "__main__":
    main()
