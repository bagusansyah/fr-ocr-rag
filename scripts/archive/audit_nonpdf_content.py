from pathlib import Path
from email import policy
from email.parser import BytesParser
from zipfile import ZipFile
import hashlib
import csv
import re
import xml.etree.ElementTree as ET

ROOT = Path("dataset/original/nasdaq")
OUT = Path("nonpdf_content_audit.csv")
rows = []
seen_hashes = set()

for path in sorted(ROOT.rglob("*")):
    if not path.is_file():
        continue

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen_hashes:
        continue
    seen_hashes.add(digest)

    row = {
        "filename": path.name,
        "sha256": digest,
        "detected_type": "",
        "subject": "",
        "sender": "",
        "body_preview": "",
        "attachments": "",
        "docx_text_preview": "",
        "error": "",
    }

    try:
        with path.open("rb") as f:
            head = f.read(1024)

        if head.startswith(b"PK"):
            row["detected_type"] = "ZIP/DOCX candidate"
            with ZipFile(path) as z:
                if "word/document.xml" in z.namelist():
                    row["detected_type"] = "DOCX"
                    root = ET.fromstring(z.read("word/document.xml"))
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    text = " ".join(
                        t.text or "" for t in root.findall(".//w:t", ns)
                    )
                    row["docx_text_preview"] = text[:500]

        else:
            msg = BytesParser(policy=policy.default).parsebytes(
                path.read_bytes()
            )
            if msg.get("Subject") or msg.get_content_type() == "multipart/*" or msg.is_multipart():
                row["detected_type"] = "RFC822/email"
                row["subject"] = str(msg.get("Subject", ""))[:300]
                row["sender"] = str(msg.get("From", ""))[:200]

                attachments = []
                previews = []

                for part in msg.walk():
                    if part.is_multipart():
                        continue

                    filename = part.get_filename()
                    if filename:
                        attachments.append(
                            f"{filename} [{part.get_content_type()}]"
                        )
                    elif part.get_content_type() == "text/html":
                        try:
                            content = part.get_content()
                            previews.append(
                                re.sub(r"\s+", " ", content)[:300]
                            )
                        except Exception:
                            pass
                    elif part.get_content_type() == "text/plain":
                        try:
                            previews.append(
                                re.sub(r"\s+", " ", part.get_content())[:300]
                            )
                        except Exception:
                            pass

                row["attachments"] = "; ".join(attachments)
                row["body_preview"] = " | ".join(previews)[:500]
            else:
                row["detected_type"] = "Other/unknown"

    except Exception as exc:
        row["error"] = str(exc)[:300]

    rows.append(row)

fields = list(rows[0].keys()) if rows else [
    "filename", "sha256", "detected_type", "subject", "sender",
    "body_preview", "attachments", "docx_text_preview", "error"
]

with OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("File unik yang diperiksa:", len(rows))
print("Laporan:", OUT.resolve())
