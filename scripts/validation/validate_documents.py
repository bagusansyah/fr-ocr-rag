from pathlib import Path
from collections import Counter
import csv
import hashlib

from validators import (
    validate_pdf,
    validate_docx,
    validate_html_or_mime
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset" / "original"
AUDIT_FILE = PROJECT_ROOT / "reports" / "audit" / "audit_detail.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "validation"
OUTPUT_FILE = OUTPUT_DIR / "document_content_validation.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    with AUDIT_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        audit_rows = list(csv.DictReader(file))

    output_rows = []

    for index, row in enumerate(audit_rows, start=1):
        print(
            f"[{index}/{len(audit_rows)}] "
            f"{row['filename']}",
            flush=True
        )
        relative_path = row["relative_path"]
        path = Path(relative_path)

        result = {
            "market_group": row["market_group"],
            "filename": row["filename"],
            "relative_path": relative_path,
            "extension": row["extension"],
            "sha256": row["sha256"],
            "file_exists": path.is_file(),
            "text_chars": 0,
            "page_count": "",
            "empty_text_pages": "",
            "pages_with_text": "",
            "table_count": 0,
            "image_count": 0,
            "read_status": "MISSING",
            "content_status": "",
            "error": "",
        }

        if path.is_file():
            ext = path.suffix.lower()

            if ext == ".pdf":
                result.update(validate_pdf(path))
            elif ext == ".docx":
                result.update(validate_docx(path))
            else:
                result.update(validate_html_or_mime(path))

        chars = result["text_chars"]

        if result["read_status"] == "ERROR":
            result["content_status"] = "READ_ERROR"
        elif not result["file_exists"]:
            result["content_status"] = "FILE_MISSING"
        elif chars == 0:
            result["content_status"] = "NO_TEXT"
        elif chars < 200:
            result["content_status"] = "REVIEW_SHORT_TEXT"
        else:
            result["content_status"] = "TEXT_FOUND"

        if index % 25 == 0 or index == len(audit_rows):
            print(f"{index}/{len(audit_rows)} selesai")

        output_rows.append(result)

    fieldnames = list(output_rows[0].keys()) if output_rows else []

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n=== VALIDASI ISI SELESAI ===")
    print(f"Total entri: {len(output_rows)}")
    print(f"Laporan: {OUTPUT_FILE}")

    print("\nRingkasan status:")
    counts = Counter(row["content_status"] for row in output_rows)

    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")


if __name__ == "__main__":
    main()