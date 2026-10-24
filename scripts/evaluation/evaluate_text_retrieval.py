#!/usr/bin/env python3
"""Run the Text RAG page-level retrieval benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from visual_rag.retrieval_evaluation import run_benchmark
from visual_rag.text_rag import DEFAULT_EMBEDDING_MODEL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=ROOT / "reports/evaluation/ground_truth_pilot.csv",
    )
    parser.add_argument(
        "--persist-dir", type=Path, default=ROOT / "data/vector_db/text"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--scope", choices=["global", "document"], default="global"
    )
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING_MODEL
    )
    args = parser.parse_args()

    for name in ("ground_truth", "persist_dir", "output_dir"):
        value = getattr(args, name)
        if value is not None and not value.is_absolute():
            setattr(args, name, ROOT / value)

    output_dir = args.output_dir or (
        ROOT / "reports/evaluation/metrics_v2" / args.scope
    )

    try:
        summary = run_benchmark(
            ground_truth_path=args.ground_truth,
            persist_dir=args.persist_dir,
            output_dir=output_dir,
            top_k=args.top_k,
            embedding_model=args.embedding_model,
            scope=args.scope,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())