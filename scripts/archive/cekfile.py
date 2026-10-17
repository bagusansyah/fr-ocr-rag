from pathlib import Path
import csv
import hashlib
import subprocess

groups = {
    "IHSG": Path("/run/media/sug/D/BACKUP/linux/DATA/SEMESTER 7/Tugas Akhir/Source Code/visual-rag-ta/dataset/original/ihsg"),
    "NASDAQ": Path("/run/media/sug/D/BACKUP/linux/DATA/SEMESTER 7/Tugas Akhir/Source Code/visual-rag-ta/dataset/original/nasdaq"),
    "SP500": Path("/run/media/sug/D/BACKUP/linux/DATA/SEMESTER 7/Tugas Akhir/Source Code/visual-rag-ta/dataset/original/sp500"),
}

output = Path("dataset_audit.csv")
rows = []

for group, folder in groups.items():
    if not folder.exists():
        print(f"Folder tidak ditemukan: {folder}")
        continue

    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        try:
            result = subprocess.run(
                ["file", "--brief", "--mime-type", str(path)],
                capture_output=True,
                text=True,
                check=True,
            )
            mime = result.stdout.strip()
        except Exception:
            mime = "unknown"

        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)

        rows.append({
            "market_group": group,
            "filename": path.name,
            "relative_path": str(path),
            "extension": path.suffix.lower(),
            "mime_type": mime,
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })

fieldnames = [
    "market_group",
    "filename",
    "relative_path",
    "extension",
    "mime_type",
    "size_bytes",
    "sha256",
]

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"File terinventarisasi: {len(rows)}")
print(f"Laporan: {output.resolve()}")
print("\nJumlah per kelompok:")
for group in groups:
    print(group, sum(r["market_group"] == group for r in rows))

print("\nJenis file:")
for mime in sorted({r["mime_type"] for r in rows}):
    print(mime, sum(r["mime_type"] == mime for r in rows))

print("\nFile identik berdasarkan SHA-256:")
hashes = {}
for row in rows:
    hashes.setdefault(row["sha256"], []).append(row["relative_path"])
for paths in hashes.values():
    if len(paths) > 1:
        print(" | ".join(paths))