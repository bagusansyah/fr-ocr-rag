"""Diagnose global page ranking versus oracle document-scoped ranking."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/siglip2-base-patch16-naflex"
MANIFEST = ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
CACHE = ROOT / "data/visual_embeddings/full_pilot"
OUTPUT = ROOT / "reports/evaluation/visual_retrieval_diagnostic.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    torch.set_num_threads(2)
    images = read_csv(MANIFEST)
    tasks = read_csv(GROUND_TRUTH)
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    metadata = json.loads(
        (CACHE / "metadata.json").read_text(encoding="utf-8")
    )

    if metadata["model"] != MODEL_ID:
        raise ValueError("Cached embedding model does not match.")
    if metadata["manifest_sha256"] != manifest_hash:
        raise ValueError("Cached embeddings belong to another manifest.")

    vectors = np.load(CACHE / "embeddings.npy", mmap_mode="r")
    if len(images) != 1295 or vectors.shape[0] != len(images):
        raise ValueError("Unexpected image manifest or embedding size.")

    keys = [
        (r["document_id"], int(r["page_number"])) for r in images
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate document-page entries.")
    key_to_index = {key: i for i, key in enumerate(keys)}

    document_indices = {}
    for i, row in enumerate(images):
        document_indices.setdefault(row["document_id"], []).append(i)

    print("Loading SigLIP 2 for 25 query embeddings...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, attn_implementation="sdpa"
    ).eval()

    image_matrix = torch.from_numpy(np.array(vectors, copy=True))
    results = []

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

        gold_key = (
            task["document_id"], int(task["evidence_page"])
        )
        gold_index = key_to_index[gold_key]

        global_rank = int(
            np.where(np.argsort(-scores) == gold_index)[0][0]
        ) + 1

        # Diagnostic only: search pages within the known gold document.
        local = document_indices[task["document_id"]]
        local_order = sorted(local, key=lambda i: scores[i], reverse=True)
        oracle_rank = local_order.index(gold_index) + 1

        # Diagnostic document rank by best matching page.
        best_by_doc = {
            doc_id: max(scores[i] for i in indices)
            for doc_id, indices in document_indices.items()
        }
        document_order = sorted(
            best_by_doc, key=best_by_doc.get, reverse=True
        )
        document_rank = document_order.index(task["document_id"]) + 1

        results.append({
            "task_id": task["task_id"],
            "global_gold_page_rank": global_rank,
            "oracle_gold_page_rank": oracle_rank,
            "gold_document_rank_by_best_page": document_rank,
            "oracle_hit_at_5": int(oracle_rank <= 5),
            "oracle_reciprocal_rank": 1 / oracle_rank,
        })

        print(
            f'{task["task_id"]}: global={global_rank}, '
            f'oracle={oracle_rank}, document_rank={document_rank}'
        )

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("\n=== ORACLE DIAGNOSTIC SUMMARY ===")
    print("Tasks:", len(results))
    print("Global page Hit@5:", sum(
        r["global_gold_page_rank"] <= 5 for r in results
    ) / len(results))
    print("Oracle page Hit@5:", sum(
        r["oracle_hit_at_5"] for r in results
    ) / len(results))
    print("Oracle page MRR:", np.mean([
        r["oracle_reciprocal_rank"] for r in results
    ]))
    print("Document rank Hit@5:", sum(
        r["gold_document_rank_by_best_page"] <= 5 for r in results
    ) / len(results))
    print("Saved:", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
