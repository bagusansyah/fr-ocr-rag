"""Evaluate Text/Visual RAG fusion using top-50 unique pages each."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL = "google/siglip2-base-patch16-naflex"
MANIFEST = ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
GROUND = ROOT / "reports/evaluation/ground_truth_pilot.csv"
CACHE = ROOT / "data/visual_embeddings/full_pilot"
TEXT_RAW = ROOT / "reports/evaluation/hybrid_top50/text/text_rag_retrieval_raw.csv"
OUT = ROOT / "reports/evaluation/hybrid_top50"
K, DEPTH = 60, 50


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deduplicate(rows, source):
    grouped = defaultdict(list)
    for row in rows:
        task = row["task_id"]
        if source == "text":
            page = (row["retrieved_document_id"],
                    int(row["retrieved_page"]))
        else:
            page = (row["document_id"], int(row["page_number"]))
        grouped[task].append((int(row["rank"]), page))
    result = {}
    for task, candidates in grouped.items():
        candidates.sort()
        unique = []
        seen = set()
        for rank, page in candidates:
            if page not in seen:
                seen.add(page)
                unique.append(page)
        result[task] = unique[:DEPTH]
    return result


def rank_metrics(ranking, gold):
    rank = ranking.get(gold)
    return {
        "rank": rank or "",
        "hit_at_5": int(rank is not None and rank <= 5),
        "hit_at_10": int(rank is not None and rank <= 10),
        "mrr_at_50": 1 / rank if rank is not None and rank <= 50 else 0,
        "gold_in_top50": int(rank is not None and rank <= 50),
    }


def main():
    torch.set_num_threads(2)
    tasks = read_csv(GROUND)
    text_rows = read_csv(TEXT_RAW)
    images = read_csv(MANIFEST)
    if len(tasks) != 25 or len(images) != 1295:
        raise ValueError("Unexpected pilot task or image count.")

    # Validate that the cached image embeddings match this exact manifest.
    metadata = json.loads((CACHE / "metadata.json").read_text())
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if metadata.get("model") != MODEL:
        raise ValueError("Embedding model mismatch.")
    if metadata.get("manifest_sha256") != manifest_hash:
        raise ValueError("Embedding manifest mismatch.")

    vectors = np.load(CACHE / "embeddings.npy", mmap_mode="r")
    completed = np.load(CACHE / "completed.npy", mmap_mode="r")
    if not completed.all() or vectors.shape[0] != len(images):
        raise ValueError("Visual embedding cache is incomplete.")

    text_ranked = deduplicate(text_rows, "text")
    task_ids = {t["task_id"] for t in tasks}
    if set(text_ranked) != task_ids:
        raise ValueError("Text RAG task IDs do not match ground truth.")

    print("Encoding 25 queries for visual Top-50...")
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(
        MODEL, attn_implementation="sdpa"
    ).eval()
    image_matrix = torch.from_numpy(np.array(vectors, copy=True))

    visual_rows = []
    for task in tasks:
        inputs = processor(
            text=[task["question"]],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model.get_text_features(**inputs)
            query = F.normalize(
                output.pooler_output.float(), p=2, dim=-1
            )
            scores = (image_matrix @ query.squeeze(0)).numpy()

        top_indices = np.argsort(-scores)[:DEPTH]
        gold = (task["document_id"], int(task["evidence_page"]))
        for rank, index in enumerate(top_indices, 1):
            page = images[int(index)]
            visual_rows.append({
                "task_id": task["task_id"],
                "rank": rank,
                "document_id": page["document_id"],
                "page_number": page["page_number"],
                "cosine_similarity": round(float(scores[index]), 7),
                "is_gold": str(
                    (page["document_id"], int(page["page_number"])) == gold
                ).lower(),
            })
        print(f'{task["task_id"]}: visual Top-{DEPTH} generated')

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "visual_top50.csv", visual_rows)
    visual_ranked = deduplicate(visual_rows, "visual")

    metric_rows = []
    fused_rows = []
    for task in tasks:
        task_id = task["task_id"]
        gold = (task["document_id"], int(task["evidence_page"]))
        tpages, vpages = text_ranked[task_id], visual_ranked[task_id]
        trank = {page: rank for rank, page in enumerate(tpages, 1)}
        vrank = {page: rank for rank, page in enumerate(vpages, 1)}

        scores = defaultdict(float)
        for page, rank in trank.items():
            scores[page] += 1 / (K + rank)
        for page, rank in vrank.items():
            scores[page] += 1 / (K + rank)

        fused = sorted(
            scores, key=lambda page: (-scores[page], page[0], page[1])
        )
        frank = {page: rank for rank, page in enumerate(fused, 1)}
        methods = {"text": trank, "visual": vrank, "rrf": frank}

        row = {"task_id": task_id}
        for method, ranking in methods.items():
            for metric, value in rank_metrics(ranking, gold).items():
                row[f"{method}_{metric}"] = value
        metric_rows.append(row)

        for rank, page in enumerate(fused[:10], 1):
            fused_rows.append({
                "task_id": task_id, "rank": rank,
                "document_id": page[0], "page_number": page[1],
                "rrf_score": round(scores[page], 8),
                "is_gold": str(page == gold).lower(),
            })

        print(
            f'{task_id}: text={row["text_rank"] or "miss"}, '
            f'visual={row["visual_rank"] or "miss"}, '
            f'RRF={row["rrf_rank"] or "miss"}'
        )

    write_csv(OUT / "hybrid_top50_metrics.csv", metric_rows)
    write_csv(OUT / "hybrid_top50_fused_top10.csv", fused_rows)

    summary = {
        "model": MODEL,
        "tasks": len(tasks),
        "candidate_pages": len(images),
        "per_retriever_depth": DEPTH,
        "rrf_constant": K,
        "rrf_union_max_pages": DEPTH * 2,
        "metrics": {},
        "note": (
            "Pilot evaluation. MRR is truncated at rank 50 for all methods. "
            "RRF ranks are computed over the union of both top-50 lists."
        ),
    }
    for method in ("text", "visual", "rrf"):
        summary["metrics"][method] = {
            metric: mean(row[f"{method}_{metric}"] for row in metric_rows)
            for metric in ("hit_at_5", "hit_at_10", "mrr_at_50",
                           "gold_in_top50")
        }

    (OUT / "hybrid_top50_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== HYBRID TOP-50 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
