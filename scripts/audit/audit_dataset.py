from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import subprocess
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = PROJECT_ROOT / "dataset" / "original"

GROUPS = {
    "IHSG": ROOT / "ihsg",
    "NASDAQ": ROOT / "nasdaq",
    "SP500": ROOT / "sp500",
}

REPORT_DIR = PROJECT_ROOT / "reports" / "audit"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_OUT = REPORT_DIR / "audit_detail.csv"
DUP_OUT = REPORT_DIR / "duplicate_groups.csv"
SUMMARY_OUT = REPORT_DIR / "audit_summary.csv"

DETAIL_FIELDS = [
    "market_group", "filename", "relative_path", "extension",
    "detected_mime", "size_bytes", "sha256", "pdf_signature",
    "pdf_parse_status", "page_count", "encrypted", "error",
]

rows = []

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def detect_mime(path):
    try:
        result = subprocess.run(
            ["file", "--brief", "--mime-type", str(path)],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"

for group, folder in GROUPS.items():
    if not folder.is_dir():
        print(f"PERINGATAN: folder tidak ditemukan: {folder}")
        continue

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    print(f"Memeriksa {group}: {len(files)} file")

    for i, path in enumerate(files, 1):
        mime = detect_mime(path)
        size = path.stat().st_size
        digest = sha256_file(path)

        try:
            with path.open("rb") as f:
                signature = f.read(1024).find(b"%PDF-") >= 0
        except Exception:
            signature = False

        parse_status = "not_pdf"
        page_count = ""
        encrypted = ""
        error = ""

        # Coba parsing jika terdeteksi PDF atau memiliki signature PDF.
        if mime == "application/pdf" or signature:
            try:
                reader = PdfReader(str(path), strict=False)
                encrypted = reader.is_encrypted

                if reader.is_encrypted:
                    try:
                        if not reader.decrypt(""):
                            raise ValueError("PDF terenkripsi; password diperlukan")
                    except Exception as exc:
                        raise ValueError(f"Tidak dapat membuka PDF terenkripsi: {exc}")

                page_count = len(reader.pages)
                parse_status = "readable" if page_count > 0 else "zero_pages"

            except Exception as exc:
                parse_status = "parse_error"
                error = str(exc).replace("\n", " ")[:300]

        rows.append({
            "market_group": group,
            "filename": path.name,
            "relative_path": str(path),
            "extension": path.suffix.lower(),
            "detected_mime": mime,
            "size_bytes": size,
            "sha256": digest,
            "pdf_signature": signature,
            "pdf_parse_status": parse_status,
            "page_count": page_count,
            "encrypted": encrypted,
            "error": error,
        })

        if i % 25 == 0:
            print(f"  {i}/{len(files)} selesai")

with DETAIL_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
    writer.writeheader()
    writer.writerows(rows)

# Duplikat identik: satu baris per hash yang ditemukan di lebih dari satu lokasi.
by_hash = defaultdict(list)
for row in rows:
    by_hash[row["sha256"]].append(row)

duplicate_rows = []
for digest, matches in by_hash.items():
    if len(matches) > 1:
        duplicate_rows.append({
            "sha256": digest,
            "copies": len(matches),
            "market_groups": ";".join(sorted({
                r["market_group"] for r in matches
            })),
            "file_paths": " | ".join(r["relative_path"] for r in matches),
        })

with DUP_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    fields = ["sha256", "copies", "market_groups", "file_paths"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(duplicate_rows)

# Ringkasan per kelompok dan MIME.
summary_rows = []
for group in GROUPS:
    group_rows = [r for r in rows if r["market_group"] == group]
    mime_counts = Counter(r["detected_mime"] for r in group_rows)

    summary_rows.append({
        "market_group": group,
        "total_files": len(group_rows),
        "readable_pdfs": sum(
            r["pdf_parse_status"] == "readable" for r in group_rows
        ),
        "pdf_parse_errors": sum(
            r["pdf_parse_status"] == "parse_error" for r in group_rows
        ),
        "not_pdf_by_detection": sum(
            r["pdf_parse_status"] == "not_pdf" for r in group_rows
        ),
        "unique_hashes": len({r["sha256"] for r in group_rows}),
        "duplicate_file_copies": sum(
            r["sha256"] in {
                h for h, matches in by_hash.items() if len(matches) > 1
            } for r in group_rows
        ),
        "mime_breakdown": "; ".join(
            f"{mime}={count}" for mime, count in sorted(mime_counts.items())
        ),
    })

with SUMMARY_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    fields = [
        "market_group", "total_files", "readable_pdfs",
        "pdf_parse_errors", "not_pdf_by_detection", "unique_hashes",
        "duplicate_file_copies", "mime_breakdown",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n=== AUDIT SELESAI ===")
print(f"Detail: {DETAIL_OUT.resolve()}")
print(f"Duplikat: {DUP_OUT.resolve()}")
print(f"Ringkasan: {SUMMARY_OUT.resolve()}")
print(f"Total entri diperiksa: {len(rows)}")
print(f"Kelompok hash duplikat: {len(duplicate_rows)}")
