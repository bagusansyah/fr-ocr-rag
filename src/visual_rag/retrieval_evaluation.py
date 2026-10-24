"""Run a page-level Text RAG retrieval benchmark."""
from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from .text_rag import DEFAULT_COLLECTION, DEFAULT_EMBEDDING_MODEL
from .retrieval_metrics import score_page_retrieval, save_benchmark_outputs
from .retrieval_query import query_chunks, rank_unique_pages, fetch_chunk_text


def load_tasks(path: Path) -> list[dict[str, str]]:
    """Load and validate the reviewed pilot tasks."""
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        tasks = list(csv.DictReader(file))
    if not tasks:
        raise ValueError(f"No tasks in {path}")
    required = {"task_id", "document_id", "question", "evidence_page"}
    missing = required - set(tasks[0])
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for task in tasks:
        if task.get("annotation_status") != "VERIFIED_VISUAL":
            raise ValueError(f"Task not verified: {task['task_id']}")
        if not task["question"].strip() or int(task["evidence_page"]) < 1:
            raise ValueError(f"Invalid task: {task['task_id']}")
    return tasks


def run_benchmark(
    ground_truth_path: Path,
    persist_dir: Path,
    output_dir: Path,
    top_k: int = 5,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    scope: str = "global",
) -> dict[str, Any]:
    """Run page ranking for each task and save reproducible outputs."""
    if top_k < 1 or scope not in {"global", "document"}:
        raise ValueError("Invalid top_k or scope")
    tasks = load_tasks(ground_truth_path)
    collection = chromadb.PersistentClient(path=str(persist_dir)).get_collection(
        DEFAULT_COLLECTION
    )
    item_count = collection.count()
    if item_count < 1:
        raise ValueError("Text RAG index is empty; build it first.")

    model = SentenceTransformer(embedding_model, device="cpu")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for task in tasks:
        started = time.perf_counter()
        error_type = error_message = ""
        ranked_pages: list[dict[str, Any]] = []
        try:
            vector = model.encode(
                [task["question"]], convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )[0].tolist()
            ids, metadata, distances = query_chunks(
                collection, vector, item_count, scope, task["document_id"]
            )
            ranked_pages = rank_unique_pages(ids, metadata, distances)
            selected = ranked_pages[:top_k]
            fetched = collection.get(
                ids=ids,
                include=["documents"]
            )
            fetched_ids = fetched.get("ids") or []
            fetched_documents = fetched.get("documents") or []

            text_by_id = {
                chunk_id: document
                for chunk_id, document in zip(fetched_ids, fetched_documents)
                if chunk_id is not None and document is not None
            }
            gold = (task["document_id"], int(task["evidence_page"]))
            for rank, row in enumerate(selected, start=1):
                doc_id, page = row["key"]
                raw_rows.append({
                    "run_id": run_id, "scope": scope, "task_id": task["task_id"],
                    "query": task["question"], "rank": rank,
                    "chunk_id": row["chunk_id"], "retrieved_document_id": doc_id,
                    "retrieved_page": page,
                    "page_relevant": str(row["key"] == gold).lower(),
                    "distance": row["distance"],
                    "chunk_text": text_by_id.get(str(row["chunk_id"]), ""),
                    "gold_document_id": task["document_id"],
                    "gold_page": task["evidence_page"], "error_type": "",
                    "error_message": "", "query_latency_ms": "",
                })
        except Exception as exc:
            error_type, error_message = type(exc).__name__, str(exc)

        latency = round((time.perf_counter() - started) * 1000, 2)
        ranked_keys = [row["key"] for row in ranked_pages]
        gold_page = (task["document_id"], int(task["evidence_page"]))
        scores = score_page_retrieval(gold_page, ranked_keys, top_k)
        metric_rows.append({
            "run_id": run_id, "task_id": task["task_id"],
            "document_id": task["document_id"], "scope": scope,
            "top_k": top_k, **scores, "query_latency_ms": latency,
            "error_type": error_type, "error_message": error_message,
        })
        print(
            f"{task['task_id']}: hit@{top_k}={scores['hit_at_k']} "
            f"gold_page_rank={scores['gold_page_rank']} latency={latency}ms"
        )

    config = {
        "scope": scope, "top_k": top_k, "collection": DEFAULT_COLLECTION,
        "embedding_model": embedding_model, "ground_truth_path": str(ground_truth_path),
        "latency_scope": "query embedding, vector search, and evidence fetch; model loading excluded",
    }
    return save_benchmark_outputs(output_dir, run_id, raw_rows, metric_rows, config)
