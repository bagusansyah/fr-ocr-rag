#!/usr/bin/env python3
"""Retrieve evidence and generate a grounded financial-report answer."""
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
from visual_rag.generation import OpenAICompatibleGenerator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["text", "visual"], required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    try:
        generator = OpenAICompatibleGenerator()

        if args.mode == "text":
            evidence = retrieve_text_pages(
                args.question, top_k=args.top_k
            )
        else:
            retriever = SigLIPPageRetriever()
            evidence = retriever.retrieve(
                args.question, top_k=args.top_k
            )

        result = generator.generate(
            args.question,
            evidence,
            include_images=args.mode == "visual",
        )
        result["question"] = args.question
        result["retrieval_mode"] = args.mode
        result["retrieved_evidence_count"] = len(evidence)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
