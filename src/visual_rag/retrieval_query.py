"""Typed ChromaDB query and page-ranking helpers."""
from __future__ import annotations
from typing import Any


def query_chunks(
    collection: Any,
    vector: list[float],
    n_results: int,
    scope: str,
    document_id: str,
) -> tuple[list[str], list[Any], list[Any]]:
    """Query Chroma with explicit branches to preserve argument types."""
    if scope == "document":
        result = collection.query(
            query_embeddings=[vector], n_results=n_results,
            where={"document_id": document_id},
            include=["metadatas", "distances"],
        )
    else:
        result = collection.query(
            query_embeddings=[vector], n_results=n_results,
            include=["metadatas", "distances"],
        )

    ids_by_query = result.get("ids")
    metadata_by_query = result.get("metadatas")
    distances_by_query = result.get("distances")
    if not ids_by_query or not ids_by_query[0]:
        raise RuntimeError("ChromaDB returned no IDs.")
    if not metadata_by_query or metadata_by_query[0] is None:
        raise RuntimeError("ChromaDB returned no metadata.")
    if not distances_by_query or distances_by_query[0] is None:
        raise RuntimeError("ChromaDB returned no distances.")
    return ids_by_query[0], metadata_by_query[0], distances_by_query[0]


def rank_unique_pages(
    chunk_ids: list[str], metadata_rows: list[Any], distances: list[Any],
) -> list[dict[str, Any]]:
    """Keep each page once, choosing its closest matching chunk."""
    best: dict[tuple[str, int], dict[str, Any]] = {}
    for chunk_id, metadata, distance_value in zip(chunk_ids, metadata_rows, distances):
        if metadata is None or distance_value is None:
            continue
        doc_value, page_value = metadata.get("document_id"), metadata.get("page_number")
        if doc_value is None or page_value is None:
            continue
        try:
            page_number, distance = int(page_value), float(distance_value)
        except (TypeError, ValueError):
            continue
        if page_number < 1:
            continue
        key = (str(doc_value), page_number)
        candidate = {"key": key, "chunk_id": chunk_id, "distance": distance}
        if key not in best or distance < best[key]["distance"]:
            best[key] = candidate
    return sorted(best.values(), key=lambda row: row["distance"])


def fetch_chunk_text(collection: Any, selected: list[dict[str, Any]]) -> dict[str, str]:
    """Fetch chunk text while tolerating absent optional response fields."""
    if not selected:
        return {}
    fetched = collection.get(
        ids=[str(row["chunk_id"]) for row in selected], include=["documents"]
    )
    ids = fetched.get("ids") or []
    documents = fetched.get("documents") or []
    return {
        str(chunk_id): text for chunk_id, text in zip(ids, documents)
        if chunk_id is not None and text is not None
    }
