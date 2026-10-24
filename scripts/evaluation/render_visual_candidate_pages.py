"""Render all pages from the 10-document Visual RAG pilot."""
import csv
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EVALUATION_MANIFEST = (
    ROOT / "reports/evaluation/evaluation_manifest.csv"
)
GROUND_TRUTH = ROOT / "reports/evaluation/ground_truth_pilot.csv"
OUTPUT_DIR = ROOT / "data/visual_pages/full_pilot"
OUTPUT_MANIFEST = (
    ROOT / "reports/evaluation/visual_page_full_pilot_manifest.csv"
)
DPI = 144


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    documents = read_csv(EVALUATION_MANIFEST)
    tasks = read_csv(GROUND_TRUTH)

    document_ids = list(dict.fromkeys(
        task["document_id"] for task in tasks
    ))
    document_map = {
        row["document_id"]: row for row in documents
    }

    if len(document_ids) != 10:
        raise ValueError(
            f"Expected 10 pilot documents, got {len(document_ids)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    total_pages = 0
    matrix = pymupdf.Matrix(DPI / 72, DPI / 72)

    for doc_index, document_id in enumerate(document_ids, start=1):
        row = document_map.get(document_id)
        if row is None:
            raise ValueError(f"Document missing from manifest: {document_id}")

        source_path = ROOT / row["relative_path"]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        pdf = pymupdf.open(str(source_path))
        try:
            expected_pages = int(row["page_count"])
            if len(pdf) != expected_pages:
                raise ValueError(
                    f"Page count mismatch for {document_id}: "
                    f"{len(pdf)} != {expected_pages}"
                )

            doc_output = OUTPUT_DIR / document_id
            doc_output.mkdir(parents=True, exist_ok=True)

            for index in range(len(pdf)):
                page_number = index + 1
                image_path = (
                    doc_output / f"page_{page_number:04d}.jpg"
                )

                # Reuse valid renders when resuming an interrupted run.
                valid_existing = False
                if image_path.is_file():
                    try:
                        with Image.open(image_path) as image:
                            image.load()
                            width, height = image.size
                        valid_existing = True
                    except Exception:
                        valid_existing = False

                if not valid_existing:
                    page = pdf.load_page(index)
                    pixmap = page.get_pixmap(
                        matrix=matrix,
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                    )
                    pixmap.save(str(image_path), jpg_quality=85)
                    width, height = pixmap.width, pixmap.height

                manifest_rows.append({
                    "document_id": document_id,
                    "source_filename": row["filename"],
                    "source_path": row["relative_path"],
                    "page_number": page_number,
                    "image_path": image_path.relative_to(ROOT).as_posix(),
                    "image_width": width,
                    "image_height": height,
                    "render_dpi": DPI,
                    "evidence_type": "page_image",
                })
                total_pages += 1

                if total_pages % 100 == 0:
                    print(f"Rendered/validated {total_pages} pages...")

        finally:
            pdf.close()

        print(
            f"[{doc_index}/10] {row['filename']}: "
            f"{expected_pages} pages"
        )

    temporary_path = OUTPUT_MANIFEST.with_suffix(".csv.tmp")
    with temporary_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        fields = list(manifest_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    temporary_path.replace(OUTPUT_MANIFEST)

    print("\n=== RENDER SUMMARY ===")
    print(f"Documents: {len(document_ids)}")
    print(f"Pages: {len(manifest_rows)}")
    print(f"Output images: {OUTPUT_DIR.relative_to(ROOT)}")
    print(f"Manifest: {OUTPUT_MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
