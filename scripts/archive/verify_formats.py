from pathlib import Path
import csv
import hashlib
import subprocess

ROOT = Path("dataset/original/nasdaq")
OUT = Path("format_verification.csv")
rows = []
seen = set()

for path in sorted(ROOT.rglob("*")):
    if not path.is_file():
        continue

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen:
        continue
    seen.add(digest)

    with path.open("rb") as f:
        head = f.read(8192)

    result = subprocess.run(
        ["file", "--brief", "--mime-type", str(path)],
        capture_output=True, text=True
    )
    mime = result.stdout.strip() or "unknown"

    if head.startswith(b"%PDF-"):
        fmt = "PDF"
    elif head.startswith(b"PK\x03\x04"):
        fmt = "ZIP/DOCX/XLSX candidate"
    elif head.startswith(b"\xD0\xCF\x11\xE0"):
        fmt = "OLE document candidate"
    elif head.lstrip().lower().startswith(
        (b"<!doctype html", b"<html", b"<?xml")
    ):
        fmt = "HTML/XML candidate"
    elif b"\nFrom:" in head or head.startswith(b"From:"):
        fmt = "Email/MIME candidate"
    else:
        fmt = "Other; inspect file output"

    rows.append({
        "filename": path.name,
        "sha256": digest,
        "mime_from_file": mime,
        "signature_guess": fmt,
        "first_16_bytes_hex": head[:16].hex()
    })

with OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("File unik diperiksa:", len(rows))
print("Laporan:", OUT.resolve())
