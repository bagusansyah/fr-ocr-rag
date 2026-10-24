"""Render ground-truth pages for the Visual RAG pilot."""
import csv
from pathlib import Path

from visual_rag.visual_pages import iter_rendered_pages

ROOT = Path(__file__).resolve().parents[2]
GT_PATH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
MANIFEST_PATH = ROOT / "reports/evaluation/evaluation_manifest.csv"
OUTPUT_ROOT = ROOT / "data/visual_pages/pilot"
OUTPUT_CSV = ROOT / "reports/evaluation/visual_page_pilot_manifest.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main() -> int:
    tasks = read_csv(GT_PATH)
    manifest = read_csv(MANIFEST_PATH)

    documents = {
        row["document_id"]: row
        for row in manifest
        if row.get("document_id")
    }

    evidence_pages = {
        (row["document_id"], int(row["evidence_page"]))
        for row in tasks
    }

    records = []

    for document_id, page_number in sorted(evidence_pages):
        row = documents.get(document_id)

        if row is None:
            raise ValueError(
                f"Document {document_id} is absent from the manifest."
            )

        relative_path = row.get("relative_path", "").strip()
        pdf_path = Path(relative_path)

        if not pdf_path.is_absolute():
            pdf_path = ROOT / pdf_path

        rendered = iter_rendered_pages(
            pdf_path=pdf_path,
            document_id=document_id,
            output_root=OUTPUT_ROOT,
            dpi=144,
            page_numbers=[page_number],
        )

        for record in rendered:
            record["source_path"] = relative_path
            record["image_path"] = str(
                Path(record["image_path"]).relative_to(ROOT)
            )
            records.append(record)

        print(f"Rendered {document_id}, page {page_number}")

    if not records:
        raise RuntimeError("No evidence pages were rendered.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fields = list(records[0].keys())
    with OUTPUT_CSV.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nUnique evidence pages: {len(records)}")
    print(f"Manifest: {OUTPUT_CSV.relative_to(ROOT)}")
    print(f"Images: {OUTPUT_ROOT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())