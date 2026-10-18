# Phase 2 — Evaluation Protocol (Draft)

## Scope and unit
- Primary format: PDF only for the thesis comparison.
- Evaluation unit: one unique content identity keyed by SHA-256.
- DOCX, email, and other formats are outside the primary experiment. Multi-format upload and conversion may be built as application functionality, but should not be mixed into the PDF-only comparison without a separately defined experiment.
- Keep every physical PDF path in the inventory. Identical hashes across NASDAQ/SP500 are not independent observations in pooled results.

## Paired comparison
Run Visual RAG and Text RAG on the same deduplicated PDF set, with the same tasks and reference answers. Fix shared model, embedding, chunking, top-k, and generation settings where architecture permits; document intrinsic differences.

## Document-level task design
A document is the aggregation unit. A document may have multiple predeclared tasks, such as questions about financial values, reporting period, or company information. Define aggregation rules before the full experiment. Every reference answer must be checked against the source PDF and include page/section evidence.

For numeric financial answers, specify rules for units, currency, period, rounding, signs, and missing or ambiguous values.

## Candidate metrics
1. Retrieval Recall@k, if gold evidence units and retrieved evidence IDs can be defined.
2. Answer correctness against the reference, with explicit numeric normalization.
3. Evidence support/faithfulness: whether the cited or retrieved evidence supports the answer.
4. Processing latency as a secondary systems metric with consistent timing boundaries.

Do not report a metric without the required annotation or instrumentation. Compare paired document-level scores. Select statistical tests only after inspecting score type, distribution, and data dependencies.

## Special dataset handling
- Keep PDFs with `NO_TEXT`; zero extracted characters does not mean the document is blank.
- Two IHSG PDFs marked `NO_TEXT` by the initial pypdf audit are `LAPORAN-PUBLIKASI-BULAN-OKT-2022.pdf` and `LAPORAN-PUBLIKASI-NOV-2022.pdf`. Check visual rendering and OCR behavior, and document failures rather than silently excluding them.
- `TEXT_FOUND` means some text was extracted, not that all text or tables were extracted correctly.
- Report counts of physical file paths and unique hashes separately.

## Reproducibility
Record manifest version, repository commit, system configuration, model/embedding version, chunking, top-k, prompt, generation settings, random seeds where relevant, and execution environment. Preserve raw outputs before calculating aggregate metrics.

## Exit criteria
- [ ] Generate PDF inventory and unique-hash manifest; reconcile counts with Phase 1.
- [ ] Normalize paths relative to the dataset root.
- [ ] Flag missing files and hashes.
- [ ] Annotate ground-truth tasks and evidence references.
- [ ] Freeze metric definitions and aggregation rules.
- [ ] Smoke-test both pipelines on a varied PDF sample.
- [ ] Document OCR/render behavior for both `NO_TEXT` PDFs.

## Current status
This protocol and the manifest generator are initial Phase 2 scaffolding. Ground truth, RAG runs, and quality metrics have not yet been produced.
