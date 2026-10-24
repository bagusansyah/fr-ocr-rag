"""Reusable page-level evidence retrieval for Text and Visual RAG."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .text_rag import DEFAULT_EMBEDDING_MODEL, query_text_index

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_INDEX = ROOT / "data/vector_db/text"
DEFAULT_VISUAL_MANIFEST = (
    ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
)
DEFAULT_VISUAL_CACHE = ROOT / "data/visual_embeddings/full_pilot"
SIGLIP_MODEL = "google/siglip2-base-patch16-naflex"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_image_metadata(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    result = {}
    for row in read_csv(path):
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = ROOT / image_path
        key = (row["document_id"], int(row["page_number"]))
        result[key] = {
            **row,
            "image_path": str(image_path.resolve()),
        }
    return result


def retrieve_text_pages(
    question: str,
    *,
    top_k: int = 5,
    persist_dir: Path = DEFAULT_TEXT_INDEX,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    image_metadata_path: Path = DEFAULT_VISUAL_MANIFEST,
    chunk_candidates: int = 200,
) -> list[dict[str, Any]]:
    """Retrieve unique pages, retaining the closest matching chunk per page."""
    if not question.strip() or top_k < 1 or chunk_candidates < 1:
        raise ValueError("Question, top_k, and chunk_candidates must be valid.")

    chunks = query_text_index(
        query=question,
        persist_dir=persist_dir,
        top_k=chunk_candidates,
        embedding_model=embedding_model,
    )
    image_lookup = (
        load_image_metadata(image_metadata_path)
        if image_metadata_path.is_file() else {}
    )

    best: dict[tuple[str, int], dict[str, Any]] = {}
    for chunk in chunks:
        if not chunk.get("document_id") or not chunk.get("page_number"):
            continue
        key = (str(chunk["document_id"]), int(chunk["page_number"]))
        distance = float(chunk.get("distance", float("inf")))
        if key not in best or distance < float(best[key]["distance"]):
            best[key] = {**chunk, "distance": distance}

    ranked = sorted(best.items(), key=lambda item: item[1]["distance"])
    evidence = []
    for rank, (key, chunk) in enumerate(ranked[:top_k], start=1):
        image = image_lookup.get(key, {})
        evidence.append({
            "rank": rank,
            "document_id": key[0],
            "page_number": key[1],
            "source_filename": chunk.get("source_filename", image.get("source_filename", "")),
            "source_path": chunk.get("source_path", image.get("source_path", "")),
            "evidence_type": "text_chunk",
            "score_type": "cosine_distance",
            "score": chunk["distance"],
            "text": chunk.get("text", ""),
            "image_path": image.get("image_path"),
        })
    return evidence


class SigLIPPageRetriever:
    """Query the precomputed visual page embeddings from the pilot corpus."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_VISUAL_MANIFEST,
        cache_dir: Path = DEFAULT_VISUAL_CACHE,
        model_id: str = SIGLIP_MODEL,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.images = read_csv(manifest_path)
        self.cache_dir = cache_dir

        metadata = json.loads(
            (cache_dir / "metadata.json").read_text(encoding="utf-8")
        )
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if metadata.get("model") != model_id:
            raise ValueError("Visual embedding model mismatch.")
        if metadata.get("manifest_sha256") != digest:
            raise ValueError("Visual embedding manifest mismatch.")

        self.vectors = np.load(cache_dir / "embeddings.npy", mmap_mode="r")
        completed = np.load(cache_dir / "completed.npy", mmap_mode="r")
        if len(self.images) != len(self.vectors) or not completed.all():
            raise ValueError("Visual embedding cache is incomplete.")

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id, attn_implementation="sdpa"
        ).eval()

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not question.strip() or top_k < 1:
            raise ValueError("Question must not be empty and top_k must be >= 1.")

        torch = self.torch
        inputs = self.processor(
            text=[question],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = self.model.get_text_features(**inputs)
            query = torch.nn.functional.normalize(
                output.pooler_output.float(), p=2, dim=-1
            )
        query_vector = query.squeeze(0).cpu().numpy()
        scores = np.asarray(self.vectors) @ query_vector
        indices = np.argsort(-scores)[:top_k]

        evidence = []
        for rank, index in enumerate(indices, start=1):
            row = self.images[int(index)]
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = ROOT / image_path
            evidence.append({
                "rank": rank,
                "document_id": row["document_id"],
                "page_number": int(row["page_number"]),
                "source_filename": row["source_filename"],
                "source_path": row["source_path"],
                "evidence_type": "page_image",
                "score_type": "cosine_similarity",
                "score": float(scores[index]),
                "text": "",
                "image_path": str(image_path.resolve()),
            })
        return evidence

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .text_rag import DEFAULT_EMBEDDING_MODEL, query_text_index

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_INDEX = ROOT / "data/vector_db/text"
DEFAULT_VISUAL_MANIFEST = (
    ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
)
DEFAULT_VISUAL_CACHE = ROOT / "data/visual_embeddings/full_pilot"
SIGLIP_MODEL = "google/siglip2-base-patch16-naflex"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_image_metadata(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    result = {}
    for row in read_csv(path):
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = ROOT / image_path
        key = (row["document_id"], int(row["page_number"]))
        result[key] = {
            **row,
            "image_path": str(image_path.resolve()),
        }
    return result


def retrieve_text_pages(
    question: str,
    *,
    top_k: int = 5,
    persist_dir: Path = DEFAULT_TEXT_INDEX,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    image_metadata_path: Path = DEFAULT_VISUAL_MANIFEST,
    chunk_candidates: int = 200,
) -> list[dict[str, Any]]:
    """Retrieve unique pages, retaining the closest matching chunk per page."""
    if not question.strip() or top_k < 1 or chunk_candidates < 1:
        raise ValueError("Question, top_k, and chunk_candidates must be valid.")

    chunks = query_text_index(
        query=question,
        persist_dir=persist_dir,
        top_k=chunk_candidates,
        embedding_model=embedding_model,
    )
    image_lookup = (
        load_image_metadata(image_metadata_path)
        if image_metadata_path.is_file() else {}
    )

    best: dict[tuple[str, int], dict[str, Any]] = {}
    for chunk in chunks:
        if not chunk.get("document_id") or not chunk.get("page_number"):
            continue
        key = (str(chunk["document_id"]), int(chunk["page_number"]))
        distance = float(chunk.get("distance", float("inf")))
        if key not in best or distance < float(best[key]["distance"]):
            best[key] = {**chunk, "distance": distance}

    ranked = sorted(best.items(), key=lambda item: item[1]["distance"])
    evidence = []
    for rank, (key, chunk) in enumerate(ranked[:top_k], start=1):
        image = image_lookup.get(key, {})
        evidence.append({
            "rank": rank,
            "document_id": key[0],
            "page_number": key[1],
            "source_filename": chunk.get("source_filename", image.get("source_filename", "")),
            "source_path": chunk.get("source_path", image.get("source_path", "")),
            "evidence_type": "text_chunk",
            "score_type": "cosine_distance",
            "score": chunk["distance"],
            "text": chunk.get("text", ""),
            "image_path": image.get("image_path"),
        })
    return evidence


class SigLIPPageRetriever:
    """Query the precomputed visual page embeddings from the pilot corpus."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_VISUAL_MANIFEST,
        cache_dir: Path = DEFAULT_VISUAL_CACHE,
        model_id: str = SIGLIP_MODEL,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.images = read_csv(manifest_path)
        self.cache_dir = cache_dir

        metadata = json.loads(
            (cache_dir / "metadata.json").read_text(encoding="utf-8")
        )
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if metadata.get("model") != model_id:
            raise ValueError("Visual embedding model mismatch.")
        if metadata.get("manifest_sha256") != digest:
            raise ValueError("Visual embedding manifest mismatch.")

        self.vectors = np.load(cache_dir / "embeddings.npy", mmap_mode="r")
        completed = np.load(cache_dir / "completed.npy", mmap_mode="r")
        if len(self.images) != len(self.vectors) or not completed.all():
            raise ValueError("Visual embedding cache is incomplete.")

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id, attn_implementation="sdpa"
        ).eval()

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not question.strip() or top_k < 1:
            raise ValueError("Question must not be empty and top_k must be >= 1.")

        torch = self.torch
        inputs = self.processor(
            text=[question],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = self.model.get_text_features(**inputs)
            query = torch.nn.functional.normalize(
                output.pooler_output.float(), p=2, dim=-1
            )
        query_vector = query.squeeze(0).cpu().numpy()
        scores = np.asarray(self.vectors) @ query_vector
        indices = np.argsort(-scores)[:top_k]

        evidence = []
        for rank, index in enumerate(indices, start=1):
            row = self.images[int(index)]
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = ROOT / image_path
            evidence.append({
                "rank": rank,
                "document_id": row["document_id"],
                "page_number": int(row["page_number"]),
                "source_filename": row["source_filename"],
                "source_path": row["source_path"],
                "evidence_type": "page_image",
                "score_type": "cosine_similarity",
                "score": float(scores[index]),
                "text": "",
                "image_path": str(image_path.resolve()),
            })
        return evidence
