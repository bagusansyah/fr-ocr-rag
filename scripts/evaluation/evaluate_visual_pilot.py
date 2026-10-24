"""Evaluate SigLIP 2 retrieval on the 13-page visual pilot."""
import csv
import json
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/siglip2-base-patch16-naflex"
IMAGE_MANIFEST = ROOT / "reports/evaluation/visual_page_pilot_manifest.csv"
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
OUTPUT_DIR = ROOT / "reports/evaluation/visual_encoder_pilot"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    torch.set_num_threads(2)

    images = read_csv(IMAGE_MANIFEST)
    tasks = read_csv(GROUND_TRUTH)

    if len(images) != 13:
        raise ValueError(f"Expected 13 image pages, found {len(images)}")

    print("Loading cached SigLIP 2 model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(
        MODEL_ID, attn_implementation="sdpa"
    ).eval()

    image_vectors = []

    # Encode each image once. Keep memory use low on CPU.
    for row in images:
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = ROOT / path

        with Image.open(path) as source:
            image = source.convert("RGB")

        inputs = processor(images=[image], return_tensors="pt")
        with torch.inference_mode():
            output = model.get_image_features(**inputs)
            vector = output.pooler_output

        image_vectors.append(
            F.normalize(vector.float(), p=2, dim=-1).squeeze(0)
        )
        print(f"Encoded {row['document_id']} page {row['page_number']}")

    image_matrix = torch.stack(image_vectors)
    raw_rows, metric_rows = [], []

    # Rank the 13 visual evidence pages for every pilot question.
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
            query_vector = F.normalize(
                output.pooler_output.float(), p=2, dim=-1
            )
            scores = (image_matrix @ query_vector.squeeze(0)).tolist()

        ranked_indices = sorted(
            range(len(images)), key=lambda i: scores[i], reverse=True
        )
        gold = (task["document_id"], int(task["evidence_page"]))
        gold_rank = next(
            (
                rank for rank, idx in enumerate(ranked_indices, start=1)
                if (
                    images[idx]["document_id"],
                    int(images[idx]["page_number"]),
                ) == gold
            ),
            None,
        )

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        hit5 = int(gold_rank is not None and gold_rank <= 5)

        metric_rows.append({
            "task_id": task["task_id"],
            "gold_rank": gold_rank,
            "hit_at_5": hit5,
            "reciprocal_rank": 1 / gold_rank if gold_rank else 0,
            "query_latency_ms": latency_ms,
        })

        for rank, idx in enumerate(ranked_indices[:5], start=1):
            page = images[idx]
            raw_rows.append({
                "task_id": task["task_id"],
                "rank": rank,
                "document_id": page["document_id"],
                "page_number": page["page_number"],
                "cosine_similarity": round(scores[idx], 6),
                "is_gold": str(
                    (page["document_id"], int(page["page_number"])) == gold
                ).lower(),
            })

        print(f"{task['task_id']}: gold_rank={gold_rank}, hit@5={hit5}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, rows in [
        ("visual_pilot_raw.csv", raw_rows),
        ("visual_pilot_metrics.csv", metric_rows),
    ]:
        with (OUTPUT_DIR / filename).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "model": MODEL_ID,
        "candidate_pages": len(images),
        "tasks_total": len(tasks),
        "mean_hit_at_5": mean(r["hit_at_5"] for r in metric_rows),
        "mean_reciprocal_rank": mean(
            r["reciprocal_rank"] for r in metric_rows
        ),
        "mean_query_latency_ms": mean(
            r["query_latency_ms"] for r in metric_rows
        ),
        "scope_note": (
            "Preliminary ranking against 13 annotated evidence pages only; "
            "not a full-corpus Visual RAG evaluation."
        ),
    }
    (OUTPUT_DIR / "visual_pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()