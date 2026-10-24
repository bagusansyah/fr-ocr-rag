"""Diagnostic score-fusion ablation for SigLIP 2 page retrieval."""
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
OUTPUT = ROOT / "reports/evaluation/visual_score_fusion"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def zscore(values):
    values = np.asarray(values, dtype=np.float32)
    return (values - values.mean()) / (values.std() + 1e-8)


def main():
    torch.set_num_threads(2)
    images = read_csv(MANIFEST)
    tasks = read_csv(GROUND_TRUTH)
    metadata = json.loads(
        (CACHE / "metadata.json").read_text(encoding="utf-8")
    )
    expected_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()

    if metadata["model"] != MODEL_ID:
        raise ValueError("Embedding model mismatch.")
    if metadata["manifest_sha256"] != expected_hash:
        raise ValueError("Embedding manifest mismatch.")

    vectors = np.load(CACHE / "embeddings.npy", mmap_mode="r")
    completed = np.load(CACHE / "completed.npy", mmap_mode="r")
    if len(images) != 1295 or not completed.all():
        raise ValueError("Expected 1,295 completed page embeddings.")
    if len(tasks) != 25 or vectors.shape[0] != len(images):
        raise ValueError("Unexpected task count or embedding dimensions.")

    keys = [
        (r["document_id"], int(r["page_number"])) for r in images
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate document-page keys.")

    key_to_index = {key: i for i, key in enumerate(keys)}
    doc_indices = {}
    for i, row in enumerate(images):
        doc_indices.setdefault(row["document_id"], []).append(i)

    image_matrix = torch.from_numpy(np.array(vectors, copy=True))
    print("Loading SigLIP 2 to encode query embeddings...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, attn_implementation="sdpa"
    ).eval()

    output_rows = []
    rank_values = {
        name: [] for name in [
            "raw_page_score",
            "within_doc_z",
            "global_z_doc_0.5",
            "global_z_doc_1.0",
            "within_doc_z_doc_0.5",
            "within_doc_z_doc_1.0",
            "within_doc_z_doc_2.0",
        ]
    }

    for task in tasks:
        gold_key = (
            task["document_id"], int(task["evidence_page"])
        )
        if gold_key not in key_to_index:
            raise ValueError(f"Missing gold page: {task['task_id']}")
        gold_index = key_to_index[gold_key]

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

        doc_score = {
            doc: np.sort(scores[indices])[-3:].mean()
            for doc, indices in doc_indices.items()
        }
        doc_z = zscore(list(doc_score.values()))
        doc_order = list(doc_score)
        doc_z_map = dict(zip(doc_order, doc_z))

        page_doc_prior = np.empty(len(images), dtype=np.float32)
        within_doc = np.empty(len(images), dtype=np.float32)
        for doc, indices in doc_indices.items():
            page_doc_prior[indices] = doc_z_map[doc]
            within_doc[indices] = zscore(scores[indices])

        global_page_z = zscore(scores)
        variants = {
            "raw_page_score": scores,
            "within_doc_z": within_doc,
            "global_z_doc_0.5": global_page_z + 0.5 * page_doc_prior,
            "global_z_doc_1.0": global_page_z + page_doc_prior,
            "within_doc_z_doc_0.5": within_doc + 0.5 * page_doc_prior,
            "within_doc_z_doc_1.0": within_doc + page_doc_prior,
            "within_doc_z_doc_2.0": within_doc + 2.0 * page_doc_prior,
        }

        result = {"task_id": task["task_id"]}
        for method, fused_scores in variants.items():
            rank = int(
                np.where(np.argsort(-fused_scores) == gold_index)[0][0]
            ) + 1
            rank_values[method].append(rank)
            result[f"{method}_rank"] = rank
        output_rows.append(result)

        print(
            f'{task["task_id"]}: raw rank='
            f'{result["raw_page_score_rank"]}'
        )

    summary = {
        "model": MODEL_ID,
        "candidate_pages": len(images),
        "tasks": len(tasks),
        "methods": {},
        "note": (
            "Exploratory pilot ablation on the same 25 tasks. "
            "Do not treat the best alpha as independently validated."
        ),
    }
    for method, ranks in rank_values.items():
        ranks = np.asarray(ranks)
        summary["methods"][method] = {
            "hit_at_1": float(np.mean(ranks <= 1)),
            "hit_at_3": float(np.mean(ranks <= 3)),
            "hit_at_5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1 / ranks)),
            "mean_gold_rank": float(np.mean(ranks)),
        }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "score_fusion_per_task.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    (OUTPUT / "score_fusion_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== SCORE FUSION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
