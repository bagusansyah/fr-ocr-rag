# Phase 2 Evaluation Artifacts

Primary thesis experiment scope: PDF only. Multi-format upload and conversion are application features and remain outside the primary experiment unless separately evaluated.

Run from repository root:

```bash
python scripts/evaluation/build_pdf_manifest.py
```

Outputs:
- `reports/evaluation/pdf_file_inventory.csv`: all PDF paths discovered in the Phase 1 inventory, retaining duplicates and market metadata.
- `reports/evaluation/evaluation_manifest.csv`: one representative row per unique SHA-256.
- `reports/evaluation/manifest_summary.json`: inventory and validation summary.

The script uses the Python standard library and never modifies source documents. Ground-truth and result templates are populated after annotation and system integration.

## Answer-generation evaluation

The answer-generation artifacts are kept separate from retrieval-only artifacts:

- [Answer-generation evaluation artifacts](answer_generation_evaluation/README.md)

They report ANLS and Answer Token F1 only from successful existing API responses. Failed requests are counted separately, and no API requests are made while building the artifacts.
