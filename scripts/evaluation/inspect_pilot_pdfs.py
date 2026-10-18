import csv
import re
from pathlib import Path
from pypdf import PdfReader

ROOT = Path.cwd()
SAMPLE = ROOT / "reports/evaluation/pilot_sample.csv"
OUTPUT = ROOT / "reports/evaluation/pilot_content_review.md"

KEYWORDS = [
    "revenue", "net income", "total assets", "total liabilities",
    "cash flows", "income statement", "balance sheet",
    "operating income", "total equity", "profit",
    "pendapatan", "laba bersih", "jumlah aset", "total aset",
    "jumlah liabilitas", "arus kas", "laporan laba rugi",
    "laporan posisi keuangan"
]

def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()

with SAMPLE.open(encoding="utf-8", newline="") as f:
    documents = list(csv.DictReader(f))

report = [
    "# Pilot PDF Content Review",
    "",
    "Tujuan: inspeksi awal untuk menyiapkan anotasi ground truth.",
    "Cuplikan teks bukan ground truth dan harus diverifikasi ke PDF asli.",
    ""
]

for doc in documents:
    path = ROOT / doc["relative_path"]
    report += [
        "---",
        "",
        f'## {doc["filename"]}',
        "",
        f'- Document ID: `{doc["document_id"]}`',
        f'- Kelompok: {doc["market_group"]}',
        f'- Status audit: {doc["content_status"]}',
        f'- Path: `{doc["relative_path"]}`',
        ""
    ]

    if not path.is_file():
        report += ["**ERROR:** File tidak ditemukan pada path tersebut.", ""]
        continue

    try:
        reader = PdfReader(str(path))
        report.append(f"- Jumlah halaman: {len(reader.pages)}")
        pages = []

        for i, page in enumerate(reader.pages, start=1):
            text = clean(page.extract_text() or "")
            if text:
                hits = sum(
                    len(re.findall(re.escape(word), text, re.IGNORECASE))
                    for word in KEYWORDS
                )
                pages.append({
                    "page": i,
                    "text": text,
                    "hits": hits
                })

        report.append(f"- Halaman dengan teks hasil ekstraksi: {len(pages)}")
        report.append("")

        if not pages:
            report += [
                "**Tidak ada teks yang berhasil diekstrak.**",
                "Perlu pemeriksaan visual halaman dan uji OCR; ini tidak membuktikan PDF kosong.",
                ""
            ]
            continue

        # Tampilkan halaman awal untuk konteks dan halaman berisi
        # istilah keuangan sebagai kandidat untuk inspeksi lanjutan.
        selected = {p["page"]: p for p in pages if p["page"] <= 2}
        ranked = sorted(
            pages,
            key=lambda p: (p["hits"], len(p["text"])),
            reverse=True
        )

        for p in ranked:
            if len(selected) >= 8:
                break
            selected[p["page"]] = p

        for p in sorted(selected.values(), key=lambda x: x["page"]):
            report += [
                f'### Halaman {p["page"]} (cocok istilah keuangan: {p["hits"]})',
                "",
                p["text"][:1400],
                ""
            ]

    except Exception as exc:
        report += [
            f"**ERROR saat membaca file:** `{type(exc).__name__}: {exc}`",
            "Periksa format file dan apakah kontennya benar-benar PDF.",
            ""
        ]

OUTPUT.write_text("\n".join(report), encoding="utf-8")
print(f"Laporan dibuat: {OUTPUT}")
print(f"Dokumen diperiksa: {len(documents)}")