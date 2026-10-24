"""Page-aware Text RAG indexing and retrieval for financial-report PDFs.

The module deliberately stops at retrieval. Answer generation/provider integration
is a later phase so that the same retrieval results can be benchmarked consistently.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_COLLECTION = "text_rag_pages"


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    document_id: str
    source_filename: str
    source_path: str
    page_number: int
    chunk_index: int
    text: str

    def metadata(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_filename": self.source_filename,
            "source_path": self.source_path,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "evidence_type": "text_chunk",
        }


def stable_chunk_id(document_id: str, page_number: int, chunk_index: int, text: str) -> str:
    """Return a deterministic ID so identical runs produce identical chunk IDs."""
    payload = f"{document_id}\0{page_number}\0{chunk_index}\0{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def chunk_page_text(
    text: str,
    *,
    document_id: str,
    source_filename: str,
    source_path: str,
    page_number: int,
    chunk_size: int = 1200,
    overlap: int = 180,
) -> list[TextChunk]:
    """Split one page only, preserving page provenance and most line breaks.

    Chunks do not cross PDF page boundaries. This makes evidence page numbers
    stable and directly comparable with the experiment's ground-truth labels.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    cleaned = "\n".join(line.rstrip() for line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip()
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer to stop at a line break, preserving table rows when possible.
            candidate = cleaned.rfind("\n", start + int(chunk_size * 0.60), end)
            if candidate > start:
                end = candidate
        fragment = cleaned[start:end].strip()
        if fragment:
            index = len(chunks)
            chunks.append(TextChunk(
                chunk_id=stable_chunk_id(document_id, page_number, index, fragment),
                document_id=document_id,
                source_filename=source_filename,
                source_path=source_path,
                page_number=page_number,
                chunk_index=index,
                text=fragment,
            ))
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _ocr_page(page: Any, lang: str = "eng+ind") -> str:
    """OCR one PyMuPDF page. Requires Pillow, pytesseract, and Tesseract binary."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "OCR dibutuhkan untuk halaman tanpa teks, tetapi dependensi OCR belum ada. "
            "Install pytesseract dan Pillow; pastikan binary Tesseract juga terpasang."
        ) from exc

    pix = page.get_pixmap(matrix=__import__("fitz").Matrix(2, 2), alpha=False)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    try:
        return str(pytesseract.image_to_string(image, lang=lang))
    except Exception as exc:
        raise RuntimeError(
            f"OCR gagal pada halaman PDF {page.number + 1}. Periksa instalasi Tesseract "
            f"dan bahasa OCR '{lang}'. Detail: {exc}"
        ) from exc


def extract_pdf_pages(
    pdf_path: Path,
    *,
    enable_ocr: bool = True,
    ocr_min_chars: int = 30,
    ocr_lang: str = "eng+ind",
) -> Iterable[dict[str, Any]]:
    """Yield one record per PDF page, using OCR when native text is too sparse."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF belum terpasang. Jalankan pip install -r requirements.txt") from exc

    with fitz.open(pdf_path) as document:
        for page_idx, page in enumerate(document, start=1):
            raw_text = page.get_text("text")
            native_text = str(raw_text) if raw_text else ""
            text = native_text
            extraction_method = "native_text"
            if enable_ocr and len(native_text.strip()) < ocr_min_chars:
                ocr_text = _ocr_page(page, lang=ocr_lang)
                if len(ocr_text.strip()) > len(native_text.strip()):
                    text = ocr_text
                    extraction_method = "ocr"
            yield {
                "page_number": page_idx,
                "text": text,
                "extraction_method": extraction_method,
                "native_text_chars": len(native_text.strip()),
                "extracted_text_chars": len(text.strip()),
            }


def _read_manifest(manifest_path: Path, root: Path, ground_truth_path: Path | None = None) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Manifest kosong: {manifest_path}")

    # When the manifest contains the inclusion flag, honor it. For the pilot,
    # filter to document IDs referenced by the reviewed ground-truth CSV.
    if any("evaluation_included" in r for r in rows):
        rows = [r for r in rows if (r.get("evaluation_included", "").lower() == "true")]
    if ground_truth_path:
        with ground_truth_path.open("r", encoding="utf-8-sig", newline="") as fh:
            tasks = list(csv.DictReader(fh))
        gold_ids = {r.get("document_id", "").strip() for r in tasks if r.get("document_id", "").strip()}
        rows = [r for r in rows if r.get("document_id", "").strip() in gold_ids]
        missing_ids = gold_ids - {r.get("document_id", "").strip() for r in rows}
        if missing_ids:
            raise ValueError("Dokumen ground truth tidak ditemukan di manifest/included set: " + ", ".join(sorted(missing_ids)))

    selected = []
    for row in rows:
        rel = (row.get("relative_path") or row.get("file_path") or "").strip()
        if not rel:
            continue
        source = Path(rel)
        if not source.is_absolute():
            source = root / source
        if not source.is_file():
            raise FileNotFoundError(f"File PDF dari manifest tidak ditemukan: {source}")
        doc_id = (row.get("document_id") or "").strip()
        if not doc_id:
            sha = (row.get("sha256") or "").strip().lower()
            if not sha:
                raise ValueError(f"document_id dan sha256 kosong untuk {rel}")
            doc_id = "doc_" + sha[:16]
        selected.append({
            "document_id": doc_id,
            "source_filename": (row.get("filename") or source.name).strip(),
            "source_path": source.relative_to(root).as_posix() if source.is_relative_to(root) else str(source),
            "absolute_path": source,
        })
    if not selected:
        raise ValueError("Tidak ada PDF yang terpilih. Periksa manifest, evaluation_included, dan ground truth.")
    # Prevent duplicate content identities from being indexed twice.
    unique: dict[str, dict[str, Any]] = {}
    for row in selected:
        doc_id = str(row["document_id"])
        unique.setdefault(doc_id, row)
    return list(unique.values())


def build_text_index(
    *,
    root: Path,
    manifest_path: Path,
    persist_dir: Path,
    ground_truth_path: Path | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 1200,
    overlap: int = 180,
    batch_size: int = 64,
    enable_ocr: bool = True,
    ocr_lang: str = "eng+ind",
) -> dict[str, Any]:
    """Build a fresh persistent Chroma index from manifest PDF rows."""
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Dependensi Text RAG belum terpasang. Jalankan pip install -r requirements.txt") from exc

    root = root.resolve()
    persist_dir.mkdir(parents=True, exist_ok=True)
    selected = _read_manifest(manifest_path, root, ground_truth_path)
    model = SentenceTransformer(embedding_model, device="cpu")
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(DEFAULT_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=DEFAULT_COLLECTION,
        metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
    )

    totals: dict[str, Any] = {"documents": len(selected), "pages": 0, "chunks": 0, "ocr_pages": 0, "empty_pages": 0}
    for document in selected:
        chunks: list[TextChunk] = []
        for page in extract_pdf_pages(Path(document["absolute_path"]), enable_ocr=enable_ocr, ocr_lang=ocr_lang):
            totals["pages"] += 1
            if page["extraction_method"] == "ocr":
                totals["ocr_pages"] += 1
            if not page["text"].strip():
                totals["empty_pages"] += 1
                continue
            chunks.extend(chunk_page_text(
                page["text"], document_id=document["document_id"],
                source_filename=document["source_filename"], source_path=document["source_path"],
                page_number=page["page_number"], chunk_size=chunk_size, overlap=overlap,
            ))
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]
            embeddings = model.encode(
                [c.text for c in batch], convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            )
            collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
                embeddings=embeddings.tolist(),
            )
        totals["chunks"] += len(chunks)
        print(f"Indexed {document['source_filename']}: {len(chunks)} chunks")

    totals["collection"] = DEFAULT_COLLECTION
    totals["embedding_model"] = embedding_model
    totals["persist_dir"] = str(persist_dir)
    (persist_dir / "build_summary.json").write_text(json.dumps(totals, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return totals


def query_text_index(
    *,
    query: str,
    persist_dir: Path,
    top_k: int = 5,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """Retrieve text chunks and their source-page metadata from Chroma."""
    if not query.strip():
        raise ValueError("Query tidak boleh kosong")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Dependensi Text RAG belum terpasang. Jalankan pip install -r requirements.txt") from exc

    model = SentenceTransformer(embedding_model, device="cpu")
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        collection = client.get_collection(DEFAULT_COLLECTION)
    except Exception as exc:
        raise RuntimeError(f"Indeks '{DEFAULT_COLLECTION}' belum ada. Jalankan perintah build dulu.") from exc
    count = collection.count()
    if count == 0:
        return []
    embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0].tolist()
    result = collection.query(
        query_embeddings=[embedding], n_results=min(top_k, count), include=["documents", "metadatas", "distances"],
    )
    ids = (result.get("ids") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    records = []
    for i, chunk_id in enumerate(ids):
        metadata = metadatas[i] if i < len(metadatas) and metadatas[i] is not None else {}
        records.append({
            "chunk_id": chunk_id,
            "text": documents[i] if i < len(documents) else "",
            "distance": distances[i] if i < len(distances) else 0.0,
            **metadata,
        })
    return records
