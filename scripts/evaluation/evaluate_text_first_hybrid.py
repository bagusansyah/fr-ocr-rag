import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/evaluation/hybrid_top50"
TEXT_FILE = BASE / "text/text_rag_retrieval_raw.csv"
VISUAL_FILE = BASE / "visual_top50.csv"
GROUND_FILE = ROOT / "reports/evaluation/ground_truth_pilot.csv"
OUT = BASE / "text_first_protected"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_pages(rows, source):
    grouped = {}
    for row in rows:
        task = row["task_id"]
        page = (
            (row["retrieved_document_id"], int(row["retrieved_page"]))
            if source == "text"
            else (row["document_id"], int(row["page_number"]))
        )
        grouped.setdefault(task, []).append((int(row["rank"]), page))

    result = {}
    for task, candidates in grouped.items():
        candidates.sort()
        result[task] = list(dict.fromkeys(p for _, p in candidates))[:50]
    return result


def metrics(ranking, gold):
    positions = {page: rank for rank, page in enumerate(ranking, 1)}
    rank = positions.get(gold)
    return {
        "gold_rank": rank,
        "hit_at_5": int(rank is not None and rank <= 5),
        "hit_at_10": int(rank is not None and rank <= 10),
        "mrr_at_50": 1 / rank if rank is not None and rank <= 50 else 0,
        "gold_in_top50": int(rank is not None and rank <= 50),
    }


def main():
    tasks = read_csv(GROUND_FILE)
    text = get_pages(read_csv(TEXT_FILE), "text")
    visual = get_pages(read_csv(VISUAL_FILE), "visual")

    if len(tasks) != 25 or len(text) != 25 or len(visual) != 25:
        raise ValueError("Expected 25 tasks in all input files.")

    rows = []
    for task in tasks:
        tid = task["task_id"]
        gold = (task["document_id"], int(task["evidence_page"]))
        text_pages = text[tid]
        visual_pages = visual[tid]

        text_rank = {p: r for r, p in enumerate(text_pages, 1)}
        visual_rank = {p: r for r, p in enumerate(visual_pages, 1)}
        rrf_scores: dict[tuple[str,int],float] = {}

        for page, rank in text_rank.items():
            rrf_scores[page] = rrf_scores.get(page, 0) + 1 / (60 + rank)
        for page, rank in visual_rank.items():
            rrf_scores[page] = rrf_scores.get(page, 0) + 1 / (60 + rank)

        rrf = sorted(
            rrf_scores,
            key=lambda p: (-rrf_scores[p], p[0], p[1])
        )

        # Protect the original Text RAG Top-5, then fill from RRF.
        protected = text_pages[:5]
        combined = protected + [p for p in rrf if p not in protected]
        combined = combined[:50]

        record = {"task_id": tid}
        for name, ranking in [
            ("text", text_pages),
            ("visual", visual_pages),
            ("rrf", rrf),
            ("text_first", combined),
        ]:
            for metric, value in metrics(ranking, gold).items():
                record[f"{name}_{metric}"] = value
        rows.append(record)

        print(
            f'{tid}: text={record["text_gold_rank"] or "miss"}, '
            f'RRF={record["rrf_gold_rank"] or "miss"}, '
            f'protected={record["text_first_gold_rank"] or "miss"}'
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_task.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {}

    for method in ("text", "visual", "rrf", "text_first"):
        summary[method] = {
            metric: mean(
                float(row[f"{method}_{metric}"])
                for row in rows
            )
            for metric in (
                "hit_at_5",
                "hit_at_10",
                "mrr_at_50",
                "gold_in_top50",
            )
        }

    summary["note"] = (
        "Pilot ablation over 25 tasks. Text-first protects the Text RAG "
        "Top-5 by design; this is not an independent performance gain."
    )
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== TEXT-FIRST HYBRID SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()