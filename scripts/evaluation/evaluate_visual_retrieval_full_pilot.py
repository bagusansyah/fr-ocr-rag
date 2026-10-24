"""Evaluate SigLIP 2 retrieval over all 1,295 pilot pages."""
import csv
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/siglip2-base-patch16-naflex"
IMAGE_MANIFEST = ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
CACHE = ROOT / "data/visual_embeddings/full_pilot"
OUTPUT = ROOT / "reports/evaluation/visual_retrieval_full_pilot"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(2)
    images = read_csv(IMAGE_MANIFEST)
    tasks = read_csv(GROUND_TRUTH)

    if len(images) != 1295 or len(tasks) != 25:
        raise ValueError(
            f"Expected 1295 pages and 25 tasks; "
            f"found {len(images)} pages and {len(tasks)} tasks"
        )

    image_keys = [
        (r["document_id"], int(r["page_number"])) for r in images
    ]
    if len(set(image_keys)) != len(image_keys):
        raise ValueError("Duplicate document-page entries in manifest")

    key_to_index = {key: i for i, key in enumerate(image_keys)}
    for task in tasks:
        gold = (task["document_id"], int(task["evidence_page"]))
        if gold not in key_to_index:
            raise ValueError(f"Gold page missing for task {task['task_id']}")

    manifest_hash = hashlib.sha256(IMAGE_MANIFEST.read_bytes()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    embedding_path = CACHE / "embeddings.npy"
    done_path = CACHE / "completed.npy"
    meta_path = CACHE / "metadata.json"

    print("Loading cached SigLIP 2 model on CPU...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, attn_implementation="sdpa"
    ).eval()
    dimension = model.config.vision_config.hidden_size

    expected_meta = {
        "model": MODEL_ID,
        "manifest_sha256": manifest_hash,
        "image_count": len(images),
        "embedding_dimension": dimension,
    }
    valid_cache = False
    if embedding_path.exists() and done_path.exists() and meta_path.exists():
        try:
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            embeddings = np.load(embedding_path, mmap_mode="r+")
            completed = np.load(done_path, mmap_mode="r+")
            valid_cache = (
                saved_meta == expected_meta
                and embeddings.shape == (len(images), dimension)
                and completed.shape == (len(images),)
            )
        except (ValueError, OSError, json.JSONDecodeError):
            valid_cache = False

    if not valid_cache:
        embeddings = np.lib.format.open_memmap(
            embedding_path, mode="w+", dtype=np.float32,
            shape=(len(images), dimension),
        )
        completed = np.lib.format.open_memmap(
            done_path, mode="w+", dtype=np.bool_, shape=(len(images),)
        )
        embeddings[:] = 0
        completed[:] = False
        embeddings.flush()
        completed.flush()
        meta_path.write_text(
            json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8"
        )

    pending = int((~completed).sum())
    print(f"Pages: {len(images)} | cached: {len(images)-pending} | pending: {pending}")

    for i, row in enumerate(images):
        if completed[i]:
            continue

        path = Path(row["image_path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as source:
            image = source.convert("RGB")
        inputs = processor(images=[image], return_tensors="pt")

        with torch.inference_mode():
            output = model.get_image_features(**inputs)
            vector = F.normalize(output.pooler_output.float(), p=2, dim=-1)

        embeddings[i] = vector.squeeze(0).cpu().numpy()
        completed[i] = True

        if (i + 1) % 25 == 0 or i == len(images) - 1:
            embeddings.flush()
            completed.flush()
            print(f"Processed row {i+1}/{len(images)}")

    # This matrix is small: 1,295 x 768 float32 values.
    image_matrix = torch.from_numpy(np.array(embeddings, copy=True))
    raw_rows, metric_rows = [], []

    for task in tasks:
        started = time.perf_counter()
        inputs = processor(
            text=[task["question"]],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model.get_text_features(**inputs)
            query = F.normalize(output.pooler_output.float(), p=2, dim=-1)
            scores = (image_matrix @ query.squeeze(0)).cpu().numpy()

        ranking = np.argsort(-scores)
        gold_key = (task["document_id"], int(task["evidence_page"]))
        gold_index = key_to_index[gold_key]
        gold_rank = int(np.where(ranking == gold_index)[0][0]) + 1
        latency = round((time.perf_counter() - started) * 1000, 2)
        hit5 = int(gold_rank <= 5)
        precision5 = hit5 / 5
        recall5 = hit5
        f1_5 = (
            2 * precision5 * recall5 / (precision5 + recall5)
            if precision5 + recall5 else 0
        )

        metric_rows.append({
            "task_id": task["task_id"],
            "gold_rank": gold_rank,
            "hit_at_5": hit5,
            "precision_at_5": precision5,
            "recall_at_5": recall5,
            "f1_at_5": f1_5,
            "reciprocal_rank": 1 / gold_rank,
            "query_latency_ms": latency,
        })

        for rank, idx in enumerate(ranking[:5], start=1):
            row = images[int(idx)]
            raw_rows.append({
                "task_id": task["task_id"],
                "rank": rank,
                "document_id": row["document_id"],
                "page_number": row["page_number"],
                "cosine_similarity": round(float(scores[idx]), 6),
                "is_gold": str(int(idx) == gold_index).lower(),
            })

        print(f"{task['task_id']}: rank={gold_rank}, hit@5={hit5}")

    write_csv(OUTPUT / "visual_retrieval_raw.csv", raw_rows)
    write_csv(OUTPUT / "visual_retrieval_metrics.csv", metric_rows)

    summary = {
        **expected_meta,
        "candidate_pages": len(images),
        "tasks_total": len(tasks),
        "mean_hit_at_5": mean(r["hit_at_5"] for r in metric_rows),
        "mean_precision_at_5": mean(r["precision_at_5"] for r in metric_rows),
        "mean_recall_at_5": mean(r["recall_at_5"] for r in metric_rows),
        "mean_f1_at_5": mean(r["f1_at_5"] for r in metric_rows),
        "mean_reciprocal_rank": mean(
            r["reciprocal_rank"] for r in metric_rows
        ),
        "mean_query_latency_ms": mean(
            r["query_latency_ms"] for r in metric_rows
        ),
        "scope_note": (
            "Preliminary evaluation over 1,295 pages from 10 pilot documents; "
            "not the full 175-PDF corpus."
        ),
    }
    (OUTPUT / "visual_retrieval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
