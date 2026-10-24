"""Resumable answer-generation benchmark for the 25-task pilot."""
import argparse
import csv
import json
import re
import string
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
GROUND = ROOT / "reports/evaluation/ground_truth_pilot.csv"
OUT = ROOT / "reports/evaluation/answer_generation_pilot"
CHECKPOINT = OUT / "checkpoint.jsonl"
ERRORS = OUT / "errors.jsonl"
TOP_K = 3


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_text(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(value.split())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def anls(prediction, reference):
    """Single-reference normalized Levenshtein similarity, threshold 0.5."""
    pred, ref = norm_text(prediction), norm_text(reference)
    if not pred or not ref:
        return float(pred == ref)
    score = 1 - edit_distance(pred, ref) / max(len(pred), len(ref))
    return score if score >= 0.5 else 0.0


def tokens(value):
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in text
    )
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def token_f1(prediction, reference):
    pred, ref = Counter(tokens(prediction)), Counter(tokens(reference))
    if not pred or not ref:
        return float(not pred and not ref)
    common = sum((pred & ref).values())
    precision, recall = common / sum(pred.values()), common / sum(ref.values())
    return 2 * precision * recall / (precision + recall) if common else 0.0


def load_successes():
    successes = {}
    if CHECKPOINT.is_file():
        with CHECKPOINT.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if row.get("status") == "ok":
                        successes[(row["task_id"], row["mode"])] = row
                except (json.JSONDecodeError, KeyError):
                    continue
    return successes


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def page_metrics(evidence, task):
    gold = (task["document_id"], int(task["evidence_page"]))
    pages = [
        (e["document_id"], int(e["page_number"])) for e in evidence
    ]
    hit = int(gold in pages)
    precision = hit / len(pages) if pages else 0.0
    recall = float(hit)  # One annotated gold page per task.
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "retrieved_gold_page_rank": pages.index(gold) + 1 if hit else "",
        "retrieval_hit_at_k": hit,
        "retrieval_precision_at_k": precision,
        "retrieval_recall_at_k": recall,
        "retrieval_f1_at_k": f1,
        "gold_document_in_top_k": int(
            any(e["document_id"] == task["document_id"] for e in evidence)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "visual", "both"], default="text")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--max-requests", type=int, default=0,
                        help="Maximum new API requests; 0 means no limit.")
    args = parser.parse_args()
    if args.top_k < 1 or args.delay < 0:
        raise ValueError("top-k must be positive and delay non-negative.")

    from visual_rag.evidence_retrieval import (
        SigLIPPageRetriever, retrieve_text_pages,
    )
    from visual_rag.generation import OpenAICompatibleGenerator

    OUT.mkdir(parents=True, exist_ok=True)
    tasks = read_csv(GROUND)
    if len(tasks) != 25:
        raise ValueError(f"Expected 25 pilot tasks, found {len(tasks)}.")

    modes = ["text", "visual"] if args.mode == "both" else [args.mode]
    completed = load_successes()
    generator = OpenAICompatibleGenerator()
    visual_retriever = SigLIPPageRetriever() if "visual" in modes else None
    new_requests = 0

    for task in tasks:
        if task.get("annotation_status") != "VERIFIED_VISUAL":
            raise ValueError(f"Ground truth not visually verified: {task['task_id']}")

        for mode in modes:
            key = (task["task_id"], mode)
            if key in completed:
                print(f'{task["task_id"]} [{mode}]: already complete; skipping')
                continue
            if args.max_requests and new_requests >= args.max_requests:
                break

            try:
                start = time.perf_counter()
                if mode == "text":
                    evidence = retrieve_text_pages(
                        task["question"], top_k=args.top_k
                    )
                else:
                    evidence = visual_retriever.retrieve(
                        task["question"], top_k=args.top_k
                    )
                retrieval_ms = round((time.perf_counter() - start) * 1000, 2)

                start = time.perf_counter()
                response = generator.generate(
                    task["question"], evidence,
                    include_images=(mode == "visual"),
                )
                generation_ms = round((time.perf_counter() - start) * 1000, 2)
                new_requests += 1

                answer = response.get("answer", "")
                reference = task.get("reference_answer", "")
                citations = response.get("citations", [])
                gold = (task["document_id"], int(task["evidence_page"]))
                cited_pages = {
                    (c.get("document_id"), int(c["page_number"]))
                    for c in citations if c.get("page_number") is not None
                }
                usage = response.get("usage") or {}

                row = {
                    "status": "ok",
                    "task_id": task["task_id"],
                    "mode": mode,
                    "question": task["question"],
                    "reference_answer": reference,
                    "expected_value": task.get("expected_value", ""),
                    "answer": answer,
                    "answer_anls": anls(answer, reference),
                    "answer_token_f1": token_f1(answer, reference),
                    **page_metrics(evidence, task),
                    "abstained": response.get("abstained", False),
                    "citation_count": len(citations),
                    "citation_document_match": int(any(
                        c.get("document_id") == task["document_id"]
                        for c in citations
                    )),
                    "citation_exact_gold_page": int(gold in cited_pages),
                    "retrieval_latency_ms": retrieval_ms,
                    "generation_latency_ms": generation_ms,
                    "total_latency_ms": round(retrieval_ms + generation_ms, 2),
                    "model": response.get("model", ""),
                    "requested_model": response.get("requested_model", ""),
                    "prompt_tokens": usage.get("prompt_tokens", ""),
                    "completion_tokens": usage.get("completion_tokens", ""),
                    "total_tokens": usage.get("total_tokens", ""),
                    "reported_cost_usd": usage.get("cost", ""),
                    "citations": citations,
                    "retrieved_evidence": [{
                        k: e.get(k) for k in (
                            "rank", "document_id", "page_number",
                            "source_filename", "evidence_type", "score",
                            "text", "image_path",
                        )
                    } for e in evidence],
                }
                append_jsonl(CHECKPOINT, row)
                completed[key] = row
                print(
                    f'{task["task_id"]} [{mode}]: '
                    f'ANLS={row["answer_anls"]:.3f}, '
                    f'F1={row["answer_token_f1"]:.3f}, '
                    f'cost={row["reported_cost_usd"]}'
                )
                time.sleep(args.delay)

            except Exception as exc:
                error = {
                    "task_id": task["task_id"],
                    "mode": mode,
                    "error": f"{type(exc).__name__}: {exc}",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(ERRORS, error)
                print(f'{task["task_id"]} [{mode}] FAILED: {error["error"]}')

        if args.max_requests and new_requests >= args.max_requests:
            break

    rows = list(completed.values())
    csv_fields = [
        "task_id", "mode", "answer", "reference_answer", "answer_anls",
        "answer_token_f1", "retrieval_hit_at_k", "retrieval_f1_at_k",
        "gold_document_in_top_k", "citation_document_match",
        "citation_exact_gold_page", "abstained", "retrieval_latency_ms",
        "generation_latency_ms", "total_latency_ms", "model",
        "requested_model", "prompt_tokens", "completion_tokens",
        "total_tokens", "reported_cost_usd",
    ]
    with (OUT / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in csv_fields} for r in rows)

    summary = {
        "tasks_in_ground_truth": len(tasks),
        "retrieval_top_k": args.top_k,
        "anls_definition": "Single-reference character ANLS; normalized Levenshtein, threshold 0.5.",
        "token_f1_definition": "Token overlap F1 after case/punctuation/article normalization.",
        "modes": {},
        "note": (
            "Exact gold-page metrics use the current single annotated page per task. "
            "Alternative valid evidence pages may be undercounted."
        ),
    }
    for mode in ("text", "visual"):
        group = [r for r in rows if r["mode"] == mode and r["status"] == "ok"]
        if not group:
            summary["modes"][mode] = {"completed": 0}
            continue
        summary["modes"][mode] = {
            "completed": len(group),
            "anls_mean": mean(r["answer_anls"] for r in group),
            "answer_token_f1_mean": mean(r["answer_token_f1"] for r in group),
            "retrieval_hit_at_k": mean(r["retrieval_hit_at_k"] for r in group),
            "retrieval_f1_at_k": mean(r["retrieval_f1_at_k"] for r in group),
            "gold_document_in_top_k": mean(r["gold_document_in_top_k"] for r in group),
            "citation_document_match": mean(r["citation_document_match"] for r in group),
            "citation_exact_gold_page": mean(r["citation_exact_gold_page"] for r in group),
            "abstention_rate": mean(bool(r["abstained"]) for r in group),
            "mean_total_latency_ms": mean(r["total_latency_ms"] for r in group),
            "total_tokens": sum(int(r["total_tokens"] or 0) for r in group),
            "reported_cost_usd": sum(float(r["reported_cost_usd"] or 0) for r in group),
            "models": dict(Counter(r["model"] for r in group)),
        }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== ANSWER GENERATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
