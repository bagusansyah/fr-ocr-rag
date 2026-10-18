#!/usr/bin/env python3
"""Build/query the Phase 2 Text RAG baseline."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visual_rag.text_rag import build_text_index, query_text_index, DEFAULT_EMBEDDING_MODEL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Build/rebuild local Text RAG index")
    build.add_argument("--manifest", type=Path, default=ROOT / "reports/evaluation/evaluation_manifest.csv")
    build.add_argument("--ground-truth", type=Path, default=None, help="Filter to documents referenced by reviewed ground-truth CSV")
    build.add_argument("--persist-dir", type=Path, default=ROOT / "data/vector_db/text")
    build.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    build.add_argument("--chunk-size", type=int, default=1200)
    build.add_argument("--overlap", type=int, default=180)
    build.add_argument("--batch-size", type=int, default=64)
    build.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback for text-empty/sparse pages")
    build.add_argument("--ocr-lang", default="eng+ind")

    query = sub.add_parser("query", help="Retrieve matching text chunks")
    query.add_argument("question")
    query.add_argument("--persist-dir", type=Path, default=ROOT / "data/vector_db/text")
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    try:
        if args.command == "build":
            manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
            gt = args.ground_truth
            if gt is not None and not gt.is_absolute():
                gt = ROOT / gt
            persist = args.persist_dir if args.persist_dir.is_absolute() else ROOT / args.persist_dir
            result = build_text_index(
                root=ROOT, manifest_path=manifest, persist_dir=persist,
                ground_truth_path=gt, embedding_model=args.embedding_model,
                chunk_size=args.chunk_size, overlap=args.overlap, batch_size=args.batch_size,
                enable_ocr=not args.no_ocr, ocr_lang=args.ocr_lang,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        persist = args.persist_dir if args.persist_dir.is_absolute() else ROOT / args.persist_dir
        results = query_text_index(query=args.question, persist_dir=persist, top_k=args.top_k, embedding_model=args.embedding_model)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
