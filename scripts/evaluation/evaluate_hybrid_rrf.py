"""Fuse Text RAG and Visual RAG page rankings using RRF."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
TEXT_RAW = ROOT / (
    "reports/evaluation/baselines/text_rag_global_v2/"
    "text_rag_retrieval_raw.csv"
)
VISUAL_RAW = ROOT / (
    "reports/evaluation/visual_retrieval_full_pilot/"
    "visual_retrieval_raw.csv"
)
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
OUTPUT = ROOT / "reports/evaluation/hybrid_rrf"
RRF_K = 60
TOP_K = 5


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def page_key(row, source):
    if source == "text":
        return (
            row["retrieved_document_id"],
            int(row["retrieved_page"]),
        )
    return row["document_id"], int(row["page_number"])


def ranked_pages(rows, source):
    """Deduplicate pages while preserving their first retrieval rank."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)

    result = {}
    for task_id, candidates in grouped.items():
        candidates.sort(key=lambda row: int(row["rank"]))
        unique_pages = []
        seen = set()

        for row in candidates:
            key = page_key(row, source)
            if key not in seen:
                unique_pages.append(key)
                seen.add(key)

        result[task_id] = unique_pages
    return result


def evaluate(ranks, tasks):
    hits, reciprocal_ranks = [], []
    for task in tasks:
        gold = (
            task["document_id"],
            int(task["evidence_page"]),
        )
        rank = ranks.get(task["task_id"], {}).get(gold)
        hits.append(int(rank is not None and rank <= TOP_K))
        reciprocal_ranks.append(1 / rank if rank else 0)

    return {
        "hit_at_5": mean(hits),
        "mrr": mean(reciprocal_ranks),
        "tasks": len(tasks),
    }


def main():
    text_rows = read_csv(TEXT_RAW)
    visual_rows = read_csv(VISUAL_RAW)
    tasks = read_csv(GROUND_TRUTH)

    text_pages = ranked_pages(text_rows, "text")
    visual_pages = ranked_pages(visual_rows, "visual")
    task_ids = {task["task_id"] for task in tasks}

    if len(tasks) != 25:
        raise ValueError(f"Expected 25 tasks, got {len(tasks)}")
    if set(text_pages) != task_ids or set(visual_pages) != task_ids:
        raise ValueError("Task IDs do not match across the three inputs.")

    all_results = []
    candidate_rows = []

    for task in tasks:
        task_id = task["task_id"]
        gold = (task["document_id"], int(task["evidence_page"]))
        text_list = text_pages[task_id]
        visual_list = visual_pages[task_id]

        text_rank = {page: i for i, page in enumerate(text_list, 1)}
        visual_rank = {page: i for i, page in enumerate(visual_list, 1)}

        scores = defaultdict(float)
        for page, rank in text_rank.items():
            scores[page] += 1 / (RRF_K + rank)
        for page, rank in visual_rank.items():
            scores[page] += 1 / (RRF_K + rank)

        fused = sorted(
            scores,
            key=lambda page: (-scores[page], page[0], page[1]),
        )
        fused_rank = {page: i for i, page in enumerate(fused, 1)}

        ranks_by_method = {
            "text": text_rank,
            "visual": visual_rank,
            "rrf": fused_rank,
        }

        result = {"task_id": task_id}
        for method, ranking in ranks_by_method.items():
            rank = ranking.get(gold)
            result[f"{method}_gold_rank"] = rank or ""
            result[f"{method}_hit_at_5"] = int(
                rank is not None and rank <= TOP_K
            )
            result[f"{method}_reciprocal_rank"] = (
                1 / rank if rank else 0
            )
        all_results.append(result)

        for rank, page in enumerate(fused[:TOP_K], 1):
            candidate_rows.append({
                "task_id": task_id,
                "rank": rank,
                "document_id": page[0],
                "page_number": page[1],
                "rrf_score": round(scores[page], 8),
                "is_gold": str(page == gold).lower(),
            })

        print(
            f'{task_id}: text={result["text_gold_rank"] or "miss"}, '
            f'visual={result["visual_gold_rank"] or "miss"}, '
            f'RRF={result["rrf_gold_rank"] or "miss"}'
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in [
        ("hybrid_rrf_metrics.csv", all_results),
        ("hybrid_rrf_top5.csv", candidate_rows),
    ]:
        with (OUTPUT / filename).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "method": "Reciprocal Rank Fusion",
        "rrf_constant": RRF_K,
        "candidate_depth_per_retriever": 5,
        "candidate_pages_per_task": "Union of deduplicated Text and Visual top-5",
        "metrics": {
            method: evaluate(
                {
                    row["task_id"]: {
                        (
                            task["document_id"],
                            int(task["evidence_page"]),
                        ): int(row[f"{method}_gold_rank"])
                        for task in tasks
                        if row["task_id"] == task["task_id"]
                        and row[f"{method}_gold_rank"] != ""
                    }
                    for row in all_results
                },
                tasks,
            )
            for method in ("text", "visual", "rrf")
        },
        "note": (
            "Exploratory 25-task pilot. RRF can only rerank pages found in "
            "at least one input list; this is not the full-corpus result."
        ),
    }
    (OUTPUT / "hybrid_rrf_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== HYBRID RRF SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
