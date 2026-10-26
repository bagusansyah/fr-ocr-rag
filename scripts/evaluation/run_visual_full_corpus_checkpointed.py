"""Checkpointed full-corpus page rendering, SigLIP2 embedding, validation, and retrieval.

Every output is scoped to --run-dir. The script rejects incomplete, mismatched, or
corrupt checkpoints instead of rebuilding them in place. It never writes to a
source PDF, existing pilot artifact, Text index, or ground-truth file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "google/siglip2-base-patch16-naflex"
DEFAULT_MANIFEST = ROOT / "reports/evaluation/evaluation_manifest.csv"
DEFAULT_GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
PAGE_FIELDS = [
    "document_id", "source_filename", "source_path", "physical_page_number",
    "image_path", "image_width", "image_height", "render_dpi",
    "selection_reason", "selection_method", "status",
]
K_VALUES = (5, 10, 20, 25, 50, 100)


class ControlledInterruption(RuntimeError):
    """Intentional interruption used exclusively to verify resume safety."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid checkpoint JSON on line {line_number}: {path}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Checkpoint entry is not an object on line {line_number}: {path}")
            records.append(value)
    return records


def relative_or_absolute(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def resolved(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def git_value(*arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def setup_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("visual_full_corpus")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "logs" / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger


def validate_source_rows(rows: list[dict[str, str]]) -> None:
    required = {"document_id", "sha256", "filename", "relative_path", "page_count", "evaluation_included"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Evaluation manifest is empty or missing required columns.")
    ids = [row["document_id"] for row in rows]
    hashes = [row["sha256"].lower() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Target manifest has duplicate document_id values.")
    if len(hashes) != len(set(hashes)):
        raise ValueError("Target manifest is not deduplicated by SHA-256.")
    for row in rows:
        pdf_path = resolved(row["relative_path"])
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Manifest PDF missing: {pdf_path}")
        if int(row["page_count"]) < 1:
            raise ValueError(f"Invalid page count for {row['document_id']}")


def image_is_valid(path: Path, expected_width: int, expected_height: int) -> bool:
    try:
        with Image.open(path) as image:
            image.load()
            return image.mode == "RGB" and image.size == (expected_width, expected_height)
    except Exception:
        return False


def validate_render_checkpoint(records: list[dict[str, Any]], run_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        key = (str(record.get("document_id", "")), int(record.get("physical_page_number", 0)))
        if not key[0] or key[1] < 1:
            raise ValueError("Render checkpoint contains an invalid document/page key.")
        if key in indexed:
            raise ValueError(f"Duplicate render checkpoint entry for {key}.")
        if record.get("status") != "rendered":
            raise ValueError(f"Unexpected render checkpoint status for {key}: {record.get('status')}")
        image_path = run_dir / record["image_path"]
        if not image_is_valid(image_path, int(record["image_width"]), int(record["image_height"])):
            raise ValueError(f"Invalid rendered checkpoint image for {key}: {image_path}")
        indexed[key] = record
    return indexed


def expected_page_keys(rows: list[dict[str, str]]) -> list[tuple[str, int]]:
    return [
        (row["document_id"], page)
        for row in rows
        for page in range(1, int(row["page_count"]) + 1)
    ]


def initialize_run(args: argparse.Namespace, rows: list[dict[str, str]]) -> dict[str, Any]:
    run_dir = args.run_dir
    required_dirs = ("logs", "metadata", "manifests", "source_data", "tables", "figures", "scripts", "images", "embedding")
    preexisting = run_dir.exists() and any(run_dir.iterdir())
    run_dir.mkdir(parents=True, exist_ok=True)
    for directory in required_dirs:
        (run_dir / directory).mkdir(exist_ok=True)
    metadata_path = run_dir / "metadata" / "run_metadata.json"
    expected = {
        "schema_version": 1,
        "source_manifest": relative_or_absolute(args.manifest),
        "source_manifest_sha256": sha256_file(args.manifest),
        "ground_truth": relative_or_absolute(args.ground_truth),
        "ground_truth_sha256": sha256_file(args.ground_truth),
        "target_documents": len(rows),
        "target_physical_pages": sum(int(row["page_count"]) for row in rows),
        "model": MODEL_ID,
        "render_dpi": args.render_dpi,
        "embedding_batch_size": args.batch_size,
        "torch_cpu_threads": args.torch_cpu_threads,
        "embedding_dimension": 768,
        "normalization": "L2 normalization on pooler_output, float32",
    }
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        mismatch = {key: (existing.get(key), value) for key, value in expected.items() if existing.get(key) != value}
        if mismatch:
            raise ValueError(f"Run metadata does not match requested inputs/configuration: {mismatch}")
        return existing
    if preexisting:
        raise ValueError(f"Run directory is non-empty without metadata; refusing to adopt it: {run_dir}")
    metadata = {
        **expected,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git_value("rev-parse", "HEAD"),
        "repository_branch": git_value("branch", "--show-current"),
        "repository_status_at_start": git_value("status", "--short"),
        "source_manifest_row_count": len(rows),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "torch_cuda_available": torch.cuda.is_available(),
            "transformers": __import__("transformers").__version__,
            "pymupdf": pymupdf.VersionBind,
            "pillow": Image.__version__,
        },
        "free_disk_bytes_at_start": shutil.disk_usage(run_dir).free,
    }
    write_json_atomic(metadata_path, metadata)
    shutil.copy2(args.manifest, run_dir / "manifests" / "evaluation_manifest_snapshot.csv")
    shutil.copy2(args.ground_truth, run_dir / "manifests" / "ground_truth_snapshot.csv")
    shutil.copy2(Path(__file__), run_dir / "scripts" / Path(__file__).name)
    return metadata


def update_status(run_dir: Path, phase: str, **details: Any) -> None:
    path = run_dir / "metadata" / "status.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    write_json_atomic(path, {**old, "phase": phase, "updated_at_utc": datetime.now(timezone.utc).isoformat(), **details})


def render_pages(args: argparse.Namespace, rows: list[dict[str, str]], logger: logging.Logger) -> list[dict[str, Any]]:
    run_dir = args.run_dir
    checkpoint_path = run_dir / "manifests" / "rendered_pages.jsonl"
    indexed = validate_render_checkpoint(load_jsonl(checkpoint_path), run_dir)
    expected = expected_page_keys(rows)
    unexpected = set(indexed).difference(expected)
    if unexpected:
        raise ValueError(f"Render checkpoint has pages outside the target manifest: {sorted(unexpected)[:3]}")
    logger.info("Rendering checkpoint: %d/%d pages verified", len(indexed), len(expected))
    update_status(run_dir, "rendering", rendered_pages=len(indexed), target_pages=len(expected))
    rendered_now = 0
    matrix = pymupdf.Matrix(args.render_dpi / 72, args.render_dpi / 72)
    for document_position, row in enumerate(rows, start=1):
        document_id = row["document_id"]
        pdf_path = resolved(row["relative_path"])
        with pymupdf.open(pdf_path) as pdf:
            if len(pdf) != int(row["page_count"]):
                raise ValueError(f"PDF page count changed: {pdf_path}; {len(pdf)} != {row['page_count']}")
            output_dir = run_dir / "images" / document_id
            output_dir.mkdir(exist_ok=True)
            for page_index in range(len(pdf)):
                key = (document_id, page_index + 1)
                if key in indexed:
                    continue
                try:
                    page = pdf.load_page(page_index)
                    pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
                    output_path = output_dir / f"page_{page_index + 1:04d}.jpg"
                    temporary = output_path.with_suffix(".tmp.jpg")
                    pixmap.save(str(temporary), jpg_quality=85)
                    temporary.replace(output_path)
                    record = {
                        "document_id": document_id,
                        "source_filename": row["filename"],
                        "source_path": row["relative_path"],
                        "physical_page_number": page_index + 1,
                        "image_path": output_path.relative_to(run_dir).as_posix(),
                        "image_width": pixmap.width,
                        "image_height": pixmap.height,
                        "render_dpi": args.render_dpi,
                        "selection_reason": "all pages in deduplicated 175-PDF corpus",
                        "selection_method": "full-corpus manifest inclusion",
                        "status": "rendered",
                    }
                    if not image_is_valid(output_path, pixmap.width, pixmap.height):
                        raise ValueError(f"Rendered image validation failed: {output_path}")
                    append_jsonl(checkpoint_path, record)
                    indexed[key] = record
                    rendered_now += 1
                except Exception as error:
                    append_jsonl(run_dir / "logs" / "render_errors.jsonl", {
                        "document_id": document_id,
                        "source_filename": row["filename"],
                        "source_path": row["relative_path"],
                        "physical_page_number": page_index + 1,
                        "exception_type": type(error).__name__,
                        "message": str(error),
                        "occurred_at_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    raise
                if args.interrupt_after_rendered_pages and rendered_now >= args.interrupt_after_rendered_pages:
                    update_status(run_dir, "interrupted_render", rendered_pages=len(indexed), target_pages=len(expected))
                    raise ControlledInterruption("Controlled interruption after rendering checkpoint update.")
                if len(indexed) % args.checkpoint_every == 0:
                    update_status(run_dir, "rendering", rendered_pages=len(indexed), target_pages=len(expected))
                    logger.info("Rendering checkpoint: %d/%d pages", len(indexed), len(expected))
        logger.info("Rendered/verified document %d/%d: %s", document_position, len(rows), document_id)
    if len(indexed) != len(expected):
        raise ValueError(f"Rendering ended incomplete: {len(indexed)}/{len(expected)}")
    ordered = [indexed[key] for key in expected]
    write_csv_atomic(run_dir / "manifests" / "visual_page_manifest.csv", ordered, PAGE_FIELDS)
    update_status(run_dir, "render_complete", rendered_pages=len(ordered), target_pages=len(expected))
    logger.info("Rendering complete: %d pages", len(ordered))
    return ordered


def load_page_manifest(run_dir: Path, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    path = run_dir / "manifests" / "visual_page_manifest.csv"
    if not path.exists():
        raise ValueError("Rendered page manifest is absent; rendering has not completed.")
    pages = read_csv(path)
    expected = expected_page_keys(rows)
    if len(pages) != len(expected):
        raise ValueError(f"Page manifest count mismatch: {len(pages)} != {len(expected)}")
    actual = [(row["document_id"], int(row["physical_page_number"])) for row in pages]
    if actual != expected:
        raise ValueError("Page manifest has missing, duplicate, reordered, or unexpected provenance keys.")
    for row in pages:
        image_path = run_dir / row["image_path"]
        if not image_is_valid(image_path, int(row["image_width"]), int(row["image_height"])):
            raise ValueError(f"Invalid page image in manifest: {image_path}")
    return pages


def embedding_paths(run_dir: Path) -> dict[str, Path]:
    base = run_dir / "embedding"
    return {
        "vectors": base / "embeddings.npy",
        "completed": base / "completed.npy",
        "metadata": base / "embedding_metadata.json",
    }


def prepare_embeddings(run_dir: Path, pages: list[dict[str, Any]]) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    paths = embedding_paths(run_dir)
    page_manifest = run_dir / "manifests" / "visual_page_manifest.csv"
    expected = {
        "model": MODEL_ID,
        "manifest_sha256": sha256_file(page_manifest),
        "image_count": len(pages),
        "embedding_dimension": 768,
        "dtype": "float32",
        "normalization": "L2 normalization on pooler_output, float32",
    }
    present = [path.exists() for path in paths.values()]
    if any(present) and not all(present):
        raise ValueError("Partial embedding checkpoint files found; refusing to recreate or overwrite them.")
    if all(present):
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if metadata != expected:
            raise ValueError("Embedding checkpoint metadata mismatch.")
        vectors = np.load(paths["vectors"], mmap_mode="r+")
        completed = np.load(paths["completed"], mmap_mode="r+")
        if vectors.shape != (len(pages), 768) or vectors.dtype != np.float32:
            raise ValueError("Embedding checkpoint vector shape or dtype mismatch.")
        if completed.shape != (len(pages),) or completed.dtype != np.bool_:
            raise ValueError("Embedding completion checkpoint shape or dtype mismatch.")
    else:
        vectors = np.lib.format.open_memmap(paths["vectors"], mode="w+", dtype=np.float32, shape=(len(pages), 768))
        completed = np.lib.format.open_memmap(paths["completed"], mode="w+", dtype=np.bool_, shape=(len(pages),))
        vectors[:] = 0
        completed[:] = False
        vectors.flush()
        completed.flush()
        write_json_atomic(paths["metadata"], expected)
    completed_indices = np.flatnonzero(completed)
    if completed_indices.size:
        values = np.asarray(vectors[completed_indices])
        norms = np.linalg.norm(values, axis=1)
        if not np.isfinite(values).all() or not np.all((norms > 0.999) & (norms < 1.001)):
            raise ValueError("Completed embedding checkpoint contains non-finite or non-normalized vectors.")
    return vectors, completed, expected


def load_siglip() -> tuple[Any, Any]:
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True, attn_implementation="sdpa").eval()
    except Exception as error:
        raise RuntimeError("SigLIP2 is absent from local cache; refusing network download during the full run.") from error
    dimension = model.config.vision_config.hidden_size
    if dimension != 768:
        raise ValueError(f"Unexpected SigLIP2 visual embedding dimension: {dimension}")
    return processor, model


def embed_pages(args: argparse.Namespace, pages: list[dict[str, Any]], logger: logging.Logger) -> None:
    vectors, completed, _ = prepare_embeddings(args.run_dir, pages)
    pending = np.flatnonzero(~completed)
    logger.info("Embedding checkpoint: %d/%d pages verified", len(pages) - len(pending), len(pages))
    if not len(pending):
        update_status(args.run_dir, "embedding_complete", embedded_pages=len(pages), target_pages=len(pages))
        return
    update_status(args.run_dir, "embedding", embedded_pages=len(pages) - len(pending), target_pages=len(pages))
    processor, model = load_siglip()
    embedded_now = 0
    last_status_checkpoint = int(completed.sum())
    batch: list[int] = []
    for index in pending:
        batch.append(int(index))
        if len(batch) < args.batch_size and index != pending[-1]:
            continue
        images = []
        for item in batch:
            image_path = args.run_dir / pages[item]["image_path"]
            with Image.open(image_path) as source:
                images.append(source.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            output = model.get_image_features(**inputs)
            encoded = F.normalize(output.pooler_output.float(), p=2, dim=-1).cpu().numpy().astype(np.float32, copy=False)
        if encoded.shape != (len(batch), 768) or not np.isfinite(encoded).all():
            raise ValueError("Encoder returned invalid embedding batch.")
        norms = np.linalg.norm(encoded, axis=1)
        if not np.all((norms > 0.999) & (norms < 1.001)):
            raise ValueError("Encoder returned non-normalized embedding batch.")
        vectors[batch] = encoded
        completed[batch] = True
        embedded_now += len(batch)
        # The vector and completion flag are a single recoverable batch unit.
        vectors.flush()
        completed.flush()
        if embedded_now >= args.interrupt_after_embedded_pages > 0:
            update_status(args.run_dir, "interrupted_embedding", embedded_pages=int(completed.sum()), target_pages=len(pages))
            raise ControlledInterruption("Controlled interruption after embedding checkpoint flush.")
        completed_count = int(completed.sum())
        if completed_count - last_status_checkpoint >= args.checkpoint_every or len(batch) != args.batch_size:
            update_status(args.run_dir, "embedding", embedded_pages=completed_count, target_pages=len(pages))
            logger.info("Embedding checkpoint: %d/%d pages", completed_count, len(pages))
            last_status_checkpoint = completed_count
        batch = []
    vectors.flush()
    completed.flush()
    if not completed.all():
        raise ValueError("Embedding loop completed but completion map is incomplete.")
    update_status(args.run_dir, "embedding_complete", embedded_pages=len(pages), target_pages=len(pages))
    logger.info("Embedding complete: %d pages", len(pages))


def validate_run(args: argparse.Namespace, rows: list[dict[str, str]], logger: logging.Logger) -> dict[str, Any]:
    pages = load_page_manifest(args.run_dir, rows)
    vectors, completed, embedding_metadata = prepare_embeddings(args.run_dir, pages)
    if not completed.all():
        raise ValueError(f"Embedding completion map has {int(completed.sum())}/{len(completed)} completed entries.")
    values = np.asarray(vectors)
    norms = np.linalg.norm(values, axis=1)
    source_paths = {row["relative_path"] for row in rows}
    provenance_ok = all(
        page["source_path"] in source_paths
        and 1 <= int(page["physical_page_number"]) <= int(next(row["page_count"] for row in rows if row["document_id"] == page["document_id"]))
        for page in pages
    )
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "target_documents": len(rows),
        "target_physical_pages": sum(int(row["page_count"]) for row in rows),
        "manifest_pages": len(pages),
        "unique_document_page_pairs": len({(page["document_id"], page["physical_page_number"]) for page in pages}),
        "rendered_images_validated": len(pages),
        "embedding_shape": list(values.shape),
        "embedding_dtype": str(values.dtype),
        "completed_embeddings": int(completed.sum()),
        "all_embeddings_finite": bool(np.isfinite(values).all()),
        "embedding_norm_min": float(norms.min()),
        "embedding_norm_max": float(norms.max()),
        "normalization_tolerance": [0.999, 1.001],
        "provenance_valid": provenance_ok,
        "embedding_metadata": embedding_metadata,
    }
    if (
        report["target_physical_pages"] != report["manifest_pages"]
        or report["manifest_pages"] != report["unique_document_page_pairs"]
        or not report["all_embeddings_finite"]
        or not (0.999 < report["embedding_norm_min"] < 1.001)
        or not (0.999 < report["embedding_norm_max"] < 1.001)
        or not report["provenance_valid"]
    ):
        raise ValueError(f"Final validation failed: {report}")
    write_json_atomic(args.run_dir / "metadata" / "validation_report.json", report)
    update_status(args.run_dir, "validated", validated_pages=len(pages), target_pages=len(pages))
    logger.info("Validation passed: %d document-pages, shape=%s", len(pages), values.shape)
    return report


def evaluate_retrieval(args: argparse.Namespace, rows: list[dict[str, str]], logger: logging.Logger) -> None:
    pages = load_page_manifest(args.run_dir, rows)
    vectors, completed, _ = prepare_embeddings(args.run_dir, pages)
    if not completed.all():
        raise ValueError("Cannot evaluate incomplete embeddings.")
    tasks = read_csv(args.ground_truth)
    key_to_index = {(page["document_id"], int(page["physical_page_number"])): index for index, page in enumerate(pages)}
    for task in tasks:
        gold = (task["document_id"], int(task["evidence_page"]))
        if gold not in key_to_index:
            raise ValueError(f"Ground-truth page absent from full visual manifest: {task['task_id']} {gold}")
    processor, model = load_siglip()
    matrix = torch.from_numpy(np.array(vectors, copy=True))
    per_task: list[dict[str, Any]] = []
    ranked_rows: list[dict[str, Any]] = []
    for task in tasks:
        inputs = processor(text=[task["question"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.get_text_features(**inputs)
            query = F.normalize(output.pooler_output.float(), p=2, dim=-1)
            scores = (matrix @ query.squeeze(0)).numpy()
        ranking = np.argsort(-scores)
        gold_index = key_to_index[(task["document_id"], int(task["evidence_page"]))]
        gold_rank = int(np.flatnonzero(ranking == gold_index)[0]) + 1
        row = {"task_id": task["task_id"], "gold_document_id": task["document_id"], "gold_physical_page_number": int(task["evidence_page"]), "gold_rank": gold_rank, "reciprocal_rank": 1 / gold_rank, "query_latency_ms": round((time.perf_counter() - started) * 1000, 3)}
        for k in K_VALUES:
            hit = int(gold_rank <= k)
            precision = hit / k
            row.update({f"hit_at_{k}": hit, f"recall_at_{k}": hit, f"precision_at_{k}": precision, f"f1_at_{k}": 2 * precision * hit / (precision + hit) if hit else 0.0})
        per_task.append(row)
        for rank, page_index in enumerate(ranking[: max(K_VALUES)], start=1):
            page = pages[int(page_index)]
            ranked_rows.append({"task_id": task["task_id"], "rank": rank, "document_id": page["document_id"], "physical_page_number": page["physical_page_number"], "source_filename": page["source_filename"], "cosine_similarity": float(scores[page_index]), "is_gold": bool(page_index == gold_index)})
    metric_rows = []
    for k in K_VALUES:
        metric_rows.append({"k": k, "tasks_total": len(tasks), "hit_at_k": float(np.mean([row[f"hit_at_{k}"] for row in per_task])), "recall_at_k": float(np.mean([row[f"recall_at_{k}"] for row in per_task])), "precision_at_k": float(np.mean([row[f"precision_at_{k}"] for row in per_task])), "f1_at_k": float(np.mean([row[f"f1_at_{k}"] for row in per_task]))})
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "global retrieval across all rendered pages from 175 unique PDFs", "model": MODEL_ID, "similarity": "cosine similarity of L2-normalized float32 embeddings", "candidate_pages": len(pages), "tasks_total": len(tasks), "evidence_unit": "(document_id, physical_page_number)", "mrr": float(np.mean([row["reciprocal_rank"] for row in per_task])), "mean_query_latency_ms": float(np.mean([row["query_latency_ms"] for row in per_task])), "metrics": metric_rows}
    write_csv_atomic(args.run_dir / "source_data" / "visual_full_retrieval_per_task.csv", per_task, list(per_task[0]))
    write_csv_atomic(args.run_dir / "source_data" / "visual_full_retrieval_ranked_pages.csv", ranked_rows, list(ranked_rows[0]))
    write_csv_atomic(args.run_dir / "tables" / "visual_full_retrieval_metrics.csv", metric_rows, list(metric_rows[0]))
    write_json_atomic(args.run_dir / "tables" / "visual_full_retrieval_summary.json", summary)
    update_status(args.run_dir, "retrieval_evaluated", retrieval_tasks=len(tasks), candidate_pages=len(pages))
    logger.info("Retrieval evaluated: Hit@5=%.4f MRR=%.4f", metric_rows[0]["hit_at_k"], summary["mrr"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--render-dpi", type=int, default=144)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--torch-cpu-threads", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--document-id", action="append", default=[], help="Testing only; process explicit manifest document IDs.")
    parser.add_argument("--limit-documents", type=int, default=0, help="Testing only; run first N manifest rows.")
    parser.add_argument("--stop-after-render", action="store_true", help="Testing only; stop cleanly after render stage.")
    parser.add_argument("--interrupt-after-rendered-pages", type=int, default=0, help="Testing only; interrupt after checkpointing N new renders.")
    parser.add_argument("--interrupt-after-embedded-pages", type=int, default=0, help="Testing only; interrupt after flushing N new embeddings.")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.manifest = args.manifest.resolve()
    args.ground_truth = args.ground_truth.resolve()
    if args.render_dpi < 72 or args.batch_size < 1 or args.checkpoint_every < 1 or args.torch_cpu_threads < 1:
        parser.error("render DPI must be >=72, and batch, checkpoint, and CPU thread values must be positive.")
    return args


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.torch_cpu_threads)
    if not args.manifest.is_file() or not args.ground_truth.is_file():
        raise FileNotFoundError("Manifest or ground truth is missing.")
    all_rows = read_csv(args.manifest)
    rows = [row for row in all_rows if row["evaluation_included"].lower() == "true"]
    if args.document_id:
        requested = set(args.document_id)
        rows = [row for row in rows if row["document_id"] in requested]
        if {row["document_id"] for row in rows} != requested:
            raise ValueError("One or more --document-id values are absent from the included manifest rows.")
    if args.limit_documents:
        rows = rows[: args.limit_documents]
    validate_source_rows(rows)
    metadata = initialize_run(args, rows)
    logger = setup_logger(args.run_dir)
    logger.info("Run initialized: %d documents, %d physical pages", metadata["target_documents"], metadata["target_physical_pages"])
    try:
        if args.validate_only:
            validate_run(args, rows, logger)
        else:
            pages = render_pages(args, rows, logger)
            if args.stop_after_render:
                logger.info("Stopped after completed render stage as requested.")
                return 0
            embed_pages(args, pages, logger)
            validate_run(args, rows, logger)
            if args.evaluate:
                evaluate_retrieval(args, rows, logger)
        logger.info("Run completed successfully.")
        return 0
    except ControlledInterruption as error:
        logger.warning("%s", error)
        return 75
    except Exception:
        logger.exception("Run stopped after validation/checkpoint error; existing artifacts were preserved.")
        update_status(args.run_dir, "failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
