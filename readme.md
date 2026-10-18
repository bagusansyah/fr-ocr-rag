# Phase 2 — Text RAG starter

This patch adds the first retrieval-only baseline. It does **not** call any LLM API and does not implement Visual RAG yet.

## Files
- `src/visual_rag/text_rag.py`: PDF page extraction, OCR fallback, page-local chunking, multilingual embeddings, persistent Chroma storage, retrieval.
- `scripts/text_rag.py`: build and query CLI.
- `tests/test_text.py`: unit tests for stable chunk IDs and page provenance.
- `requirements.txt`: dependencies for the first baseline.

## Apply to the repository
Extract/copy these files into the root of the `phase-2` checkout. The existing `requirements.txt` and empty `tests/test_text.py` are intended to be replaced; the new `src/` and `scripts/text_rag.py` paths are added.

## Install (Fedora/Linux)
```bash
cd "/run/media/sug/D/BACKUP/linux/DATA/SEMESTER 7/Tugas Akhir/Source Code/visual-rag-ta"
source .venv/bin/activate
python -m pip install -r requirements.txt
```

OCR fallback needs the system Tesseract binary plus English and Indonesian language packs. On Fedora, check availability with:
```bash
tesseract --version
tesseract --list-langs
```
If `eng` and `ind` are absent, install the corresponding Tesseract language packages with Fedora's package manager before building. To test only native PDF text first, pass `--no-ocr`.

## Unit tests
```bash
PYTHONPATH=src pytest -q tests/test_text.py
```

## Build the reviewed 10-document pilot index
```bash
python scripts/text_rag.py build \
  --manifest reports/evaluation/evaluation_manifest.csv \
  --ground-truth reports/evaluation/ground_truth_pilot.csv
```

The `--ground-truth` flag filters the manifest to documents referenced by the pilot ground-truth tasks. By default OCR fallback is enabled. For a quick native-text-only smoke test, add `--no-ocr`.

## Query the index
```bash
python scripts/text_rag.py query "What was total revenue in 2025?" --top-k 5
```

Retrieved results include `document_id`, `page_number`, `source_filename`, `source_path`, `chunk_id`, distance, and text. Index rebuild currently recreates the Text RAG collection, so it is safe to rerun but replaces the existing index at `data/vector_db/text`.

## Notes
- The embedding model downloads on first use and runs on CPU. Expect a larger first install and model download.
- `data/vector_db/text/` is generated output and should not be committed to Git.
- This stage stops before answer generation. Later, the selected AI provider can consume these retrieved chunks while preserving the evidence-page metadata.
- The pilot output is for pipeline debugging, not a final thesis score. Full evaluation should wait until both Text RAG and Visual RAG are available.
