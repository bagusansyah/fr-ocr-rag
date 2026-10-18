# Phase 2 — Pilot Ground Truth Draft Review Notes

## Status

This is a **draft annotation set**, not a finalized ground-truth dataset. The candidate facts below were prepared from the uploaded `pilot_content_review.md` excerpts. The original PDF pages have not been independently inspected in this conversation. Every non-empty reference value must be checked against the source PDF before it is frozen for evaluation.

## Pilot coverage

- Eight documents with extracted text have candidate QA tasks.
- Two IHSG PDFs with no extracted text are included as pending visual/OCR annotation rows. Their reference answers are intentionally blank.
- Tasks are keyed to the document IDs recorded in the manifest and use the PDF page index reported by the inspection script, not necessarily the printed page label.
- Financial values preserve the units shown in the extracted source. Do not normalize million to billion or change currency without a documented normalization rule.

## Manual validation required

1. Verify every answer and evidence quote against the original PDF page.
2. For tables, verify header-to-column and row-to-value mapping in the rendered page. This is especially important for the BSI monthly reports, Cisco revenue table, Bank of America Global Markets table, and Eli Lilly product revenue table.
3. Confirm PDF page index versus printed page number and document the convention consistently.
4. For the two `NO_TEXT` files, render the pages and perform OCR for the Text RAG baseline, while retaining the original page images for Visual RAG. Record OCR status and the evidence page.
5. Freeze the ground truth only after source verification; do not train or tune either system on these reference answers.

## Suggested pilot scoring

Use several tasks per document, but aggregate task outcomes into one score per document and system to match the chosen document-level unit of evaluation. Maintain raw task-level records so individual failures are auditable.
