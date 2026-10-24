"""Compare document aggregation and two-stage visual retrieval."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/siglip2-base-patch16-naflex"
MANIFEST = ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
CACHE = ROOT / "data/visual_embeddings/full_pilot"
OUTPUT = ROOT / "reports/evaluation/visual_two_stage"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(2)
    images = read_csv(MANIFEST)
    tasks = read_csv(GROUND_TRUTH)

    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    metadata = json.loads(
        (CACHE / "metadata.json").read_text(encoding="utf-8")
    )
    if (
        metadata["model"] != MODEL_ID
        or metadata["manifest_sha256"] != manifest_hash
    ):
        raise ValueError("Embedding cache does not match model/manifest.")

    vectors = np.load(CACHE / "embeddings.npy", mmap_mode="r")
    completed = np.load(CACHE / "completed.npy", mmap_mode="r")
    if not completed.all() or len(images) != len(vectors):
        raise ValueError("Embedding cache is incomplete or inconsistent.")

    keys = [
        (r["document_id"], int(r["page_number"])) for r in images
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate document-page entries.")

    key_to_index = {key: i for i, key in enumerate(keys)}
    doc_indices = {}
    for i, row in enumerate(images):
        doc_indices.setdefault(row["document_id"], []).append(i)

    if len(tasks) != 25:
        raise ValueError(f"Expected 25 tasks, found {len(tasks)}")

    image_matrix = torch.from_numpy(np.array(vectors, copy=True))
    print("Loading SigLIP 2 for query encoding...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, attn_implementation="sdpa"
    ).eval()

    results = []
    for task in tasks:
        query_inputs = processor(
            text=[task["question"]],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model.get_text_features(**query_inputs)
            query = F.normalize(
                output.pooler_output.float(), p=2, dim=-1
            )
            scores = (image_matrix @ query.squeeze(0)).numpy()

        gold_key = (
            task["document_id"], int(task["evidence_page"])
        )
        gold_index = key_to_index[gold_key]
        global_rank = int(
            np.where(np.argsort(-scores) == gold_index)[0][0]
        ) + 1

        aggregates = {}
        for doc_id, indices in doc_indices.items():
            doc_scores = scores[indices]
            descending = np.sort(doc_scores)[::-1]
            aggregates[doc_id] = {
                "max": float(descending[0]),
                "top3_mean": float(descending[:3].mean()),
                "top5_mean": float(descending[:5].mean()),
            }

        doc_orders = {
            method: sorted(
                aggregates,
                key=lambda doc: aggregates[doc][method],
                reverse=True,
            )
            for method in ("max", "top3_mean", "top5_mean")
        }

        gold_doc = task["document_id"]
        oracle_indices = doc_indices[gold_doc]
        oracle_order = sorted(
            oracle_indices, key=lambda i: scores[i], reverse=True
        )
        oracle_rank = oracle_order.index(gold_index) + 1

        result = {
            "task_id": task["task_id"],
            "global_page_rank": global_rank,
            "oracle_page_rank": oracle_rank,
        }
        for method, order in doc_orders.items():
            result[f"gold_doc_rank_{method}"] = order.index(gold_doc) + 1

        # End-to-end two-stage tests use top3_mean to rank documents.
        chosen_order = doc_orders["top3_mean"]
        for number in (1, 3, 5):
            selected_docs = chosen_order[:number]
            result[f"doc_recall_at_{number}"] = int(
                gold_doc in selected_docs
            )

            if gold_doc not in selected_docs:
                result[f"stage{number}_page_rank"] = ""
                result[f"stage{number}_page_hit5"] = 0
                continue

            candidates = [
                i for doc_id in selected_docs for i in doc_indices[doc_id]
            ]
            ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)
            rank = ranked.index(gold_index) + 1
            result[f"stage{number}_page_rank"] = rank
            result[f"stage{number}_page_hit5"] = int(rank <= 5)

        results.append(result)
        print(
            f'{task["task_id"]}: global={global_rank}, '
            f'oracle={oracle_rank}, '
            f'doc-top3-mean={result["gold_doc_rank_top3_mean"]}'
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUTPUT / "visual_two_stage_per_task.csv", results)

    summary = {
        "model": MODEL_ID,
        "documents": len(doc_indices),
        "candidate_pages": len(images),
        "tasks": len(tasks),
        "global_page_hit_at_5": mean(
            int(r["global_page_rank"] <= 5) for r in results
        ),
        "oracle_page_hit_at_5": mean(
            int(r["oracle_page_rank"] <= 5) for r in results
        ),
        "document_ranking_hit_at_5": {
            method: mean(
                int(r[f"gold_doc_rank_{method}"] <= 5) for r in results
            )
            for method in ("max", "top3_mean", "top5_mean")
        },
        "two_stage_document_recall": {
            str(n): mean(r[f"doc_recall_at_{n}"] for r in results)
            for n in (1, 3, 5)
        },
        "two_stage_page_hit_at_5": {
            str(n): mean(r[f"stage{n}_page_hit5"] for r in results)
            for n in (1, 3, 5)
        },
        "note": (
            "Pilot diagnostic over 10 documents; aggregation methods and "
            "two-stage retrieval are exploratory, not final evaluation."
        ),
    }
    (OUTPUT / "visual_two_stage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== TWO-STAGE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
