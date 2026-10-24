#!/usr/bin/env python3
"""Query page-level evidence from the Text or Visual RAG pilot."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visual_rag.evidence_retrieval import (
    SigLIPPageRetriever,
    retrieve_text_pages,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "visual"], required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    try:
        if args.mode == "text":
            results = retrieve_text_pages(
                args.question, top_k=args.top_k
            )
        else:
            retriever = SigLIPPageRetriever()
            results = retriever.retrieve(
                args.question, top_k=args.top_k
            )

        print(json.dumps({
            "question": args.question,
            "mode": args.mode,
            "results": results,
        }, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
