#!/usr/bin/env python3
"""Create a PDF-only Phase 2 evaluation manifest using only the standard library.

This script does not modify, move, or copy the source dataset.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]

def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

def normalize_path(raw: str, filename: str) -> str:
    path = Path(raw)
    if not path.is_absolute():
        return path.as_posix()
    parts = path.parts
    try:
        idx = parts.index("dataset")
        return PurePosixPath(*parts[idx:]).as_posix()
    except ValueError:
        return filename

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    root = parser.parse_args().root.resolve()
    audit = read_csv(root / "reports/audit/dataset_audit.csv")
    validation = read_csv(root / "reports/validation/document_content_validation.csv")
    validation_index = {(r.get("sha256", "").strip().lower(), r.get("filename", "").strip()): r for r in validation}
    pdfs = []
    for row in audit:
        filename = (row.get("filename") or "").strip()
        ext = (row.get("extension") or Path(filename).suffix).strip().lower()
        mime = (row.get("mime_type") or "").strip().lower()
        if ext != ".pdf" and mime != "application/pdf":
            continue
        sha = (row.get("sha256") or "").strip().lower()
        val = validation_index.get((sha, filename), {})
        raw_path = (row.get("relative_path") or row.get("file_path") or "").strip()
        relpath = normalize_path(raw_path, filename)
        exists_value = (val.get("file_exists") or "").strip().lower()
        exists = exists_value in {"true", "1", "yes"} if exists_value else (root / relpath).is_file()
        pdfs.append({
            "document_id": "doc_" + sha[:16] if sha else "",
            "sha256": sha,
            "market_group": (row.get("market_group") or val.get("market_group") or "").strip().upper(),
            "filename": filename, "relative_path": relpath, "extension": ".pdf",
            "mime_type": mime or "application/pdf", "size_bytes": (row.get("size_bytes") or "").strip(),
            "page_count": (val.get("page_count") or "").strip(), "text_chars": (val.get("text_chars") or "").strip(),
            "read_status": (val.get("read_status") or "NOT_VALIDATED").strip(),
            "content_status": (val.get("content_status") or "NOT_VALIDATED").strip(),
            "file_exists": str(exists).lower(), "is_hash_duplicate": "false",
            "duplicate_market_groups": "", "evaluation_included": "false", "exclusion_reason": ""
        })
    if not pdfs:
        raise ValueError("No PDF rows found; inspect the Phase 1 audit schema.")
    groups = defaultdict(list)
    for row in pdfs:
        if row["sha256"]:
            groups[row["sha256"]].append(row)
    for rows in groups.values():
        markets = sorted({r["market_group"] for r in rows if r["market_group"]})
        for row in rows:
            row["is_hash_duplicate"] = str(len(rows) > 1).lower()
            row["duplicate_market_groups"] = ";".join(markets) if len(rows) > 1 else row["market_group"]
    priority = {"IHSG": 0, "NASDAQ": 1, "SP500": 2}
    manifest = []
    for sha, rows in sorted(groups.items()):
        representative = sorted(rows, key=lambda r: (priority.get(r["market_group"], 99), r["relative_path"]))[0].copy()
        included = representative["file_exists"] == "true"
        representative["evaluation_included"] = str(included).lower()
        if not included:
            representative["exclusion_reason"] = "SOURCE_FILE_NOT_FOUND"
        elif representative["content_status"] == "NO_TEXT":
            representative["exclusion_reason"] = "REQUIRES_OCR_OR_VISUAL_REVIEW_FOR_TEXT_BASELINE"
        manifest.append(representative)
    for row in pdfs:
        if not row["sha256"]:
            row["exclusion_reason"] = "MISSING_SHA256"
    fields = ["document_id","sha256","market_group","filename","relative_path","extension","mime_type","size_bytes","page_count","text_chars","read_status","content_status","file_exists","is_hash_duplicate","duplicate_market_groups","evaluation_included","exclusion_reason"]
    out_dir = root / "reports/evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(sorted(rows, key=lambda r: (r["market_group"], r["relative_path"])))
    write_csv(out_dir / "pdf_file_inventory.csv", pdfs)
    write_csv(out_dir / "evaluation_manifest.csv", manifest)
    summary = {
        "scope": "PDF only", "source_inventory_rows": len(audit), "pdf_file_paths": len(pdfs),
        "unique_pdf_hashes": len(groups), "duplicate_pdf_paths_beyond_first_copy": sum(max(0, len(v)-1) for v in groups.values()),
        "pdf_rows_missing_sha256": sum(not r["sha256"] for r in pdfs), "manifest_rows": len(manifest),
        "included_rows": sum(r["evaluation_included"] == "true" for r in manifest),
        "content_status": dict(Counter(r["content_status"] for r in pdfs)),
        "file_exists": dict(Counter(r["file_exists"] for r in pdfs)),
        "note": "Inventory preparation only; no ground truth or RAG quality scores are generated."
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
