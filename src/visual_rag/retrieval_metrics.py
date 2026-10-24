"""Page-level retrieval metrics and output utilities."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


def score_page_retrieval(
    gold_page: tuple[str, int],
    ranked_pages: list[tuple[str, int]],
    top_k: int,
) -> dict:
    """Score a ranked list of unique pages against one gold page."""
    try:
        rank = ranked_pages.index(gold_page) + 1
    except ValueError:
        rank = None

    hit = int(rank is not None and rank <= top_k)
    precision = hit / top_k
    recall = float(hit)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "hit_at_k": hit,
        "gold_page_rank": rank,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": f1,
        "reciprocal_rank": 1 / rank if rank else 0.0,
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def save_benchmark_outputs(
    output_dir: Path,
    run_id: str,
    raw_rows: list[dict],
    metric_rows: list[dict],
    config: dict,
) -> dict:
    """Save raw page retrieval, per-task metrics, and summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_fields = [
        "run_id", "scope", "task_id", "query", "rank", "chunk_id",
        "retrieved_document_id", "retrieved_page", "page_relevant",
        "distance", "chunk_text", "gold_document_id", "gold_page",
        "error_type", "error_message", "query_latency_ms",
    ]
    _write_csv(
        output_dir / "text_rag_retrieval_raw.csv",
        raw_rows, raw_fields,
    )

    metric_fields = list(metric_rows[0]) if metric_rows else []
    _write_csv(
        output_dir / "text_rag_retrieval_metrics.csv",
        metric_rows, metric_fields,
    )

    valid = [r for r in metric_rows if not r["error_type"]]
    names = [
        "precision_at_k", "recall_at_k", "f1_at_k",
        "reciprocal_rank", "hit_at_k", "query_latency_ms",
    ]
    averages = {
        f"mean_{name}": (
            mean(float(r[name]) for r in valid) if valid else None
        )
        for name in names
    }

    summary = {
        "run_id": run_id,
        "tasks_total": len(metric_rows),
        "tasks_scored": len(valid),
        "tasks_failed": len(metric_rows) - len(valid),
        **config,
        **averages,
        "metric_unit": "unique document-page",
        "ranking_rule": "best matching chunk distance per unique page",
        "relevance_rule": "document_id and page_number match gold evidence",
        "metric_note": (
            "One annotated gold page per task. Validate annotation "
            "coverage and metric definitions before final thesis reporting."
        ),
    }

    (output_dir / "text_rag_retrieval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary