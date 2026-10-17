import email
from email import policy

from pypdf import PdfReader
from docx import Document
from utils import read_html_content

def validate_pdf(path):
    result = {
        "page_count": 0,
        "text_chars": 0,
        "empty_text_pages": 0,
        "pages_with_text": 0,
        "table_count": 0,
        "image_count": 0,
        "read_status": "OK",
        "error": "",
    }

    try:
        reader = PdfReader(str(path))
        result["page_count"] = len(reader.pages)

        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                result["empty_text_pages"] += 1
                continue
            chars = len(text.strip())
            result["text_chars"] += chars

            if chars == 0:
                result["empty_text_pages"] += 1
            else:
                result["pages_with_text"] += 1

    except Exception as exc:
        result["read_status"] = "ERROR"
        result["error"] = str(exc)[:300]

    return result


def validate_docx(path):
    result = {
        "page_count": "",
        "text_chars": 0,
        "empty_text_pages": "",
        "pages_with_text": "",
        "table_count": 0,
        "image_count": 0,
        "read_status": "OK",
        "error": "",
    }

    try:
        document = Document(str(path))
        text_parts = [p.text for p in document.paragraphs]
        table_text = []

        result["table_count"] = len(document.tables)

        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    table_text.append(cell.text)

        full_text = "\n".join(text_parts + table_text)
        result["text_chars"] = len(full_text.strip())

    except Exception as exc:
        result["read_status"] = "ERROR"
        result["error"] = str(exc)[:300]

    return result


def validate_html_or_mime(path):
    result = {
        "page_count": "",
        "text_chars": 0,
        "empty_text_pages": "",
        "pages_with_text": "",
        "table_count": 0,
        "image_count": 0,
        "read_status": "OK",
        "error": "",
    }

    try:
        raw = path.read_bytes()
        message = email.message_from_bytes(raw, policy=policy.default)

        html_parts = []
        plain_parts = []

        if message.is_multipart():
            for part in message.walk():
                if part.get_content_maintype() == "multipart":
                    continue

                content_type = part.get_content_type()

                try:
                    content = part.get_content()
                except Exception:
                    payload = part.get_payload(decode=True)
                    if not payload:
                        continue
                    content = payload.decode("utf-8", errors="replace")

                if not isinstance(content, str):
                    continue

                if content_type == "text/html":
                    html_parts.append(content)
                elif content_type == "text/plain":
                    plain_parts.append(content)

        else:
            try:
                content = message.get_content()
            except Exception:
                content = raw.decode("utf-8", errors="replace")

            if isinstance(content, str):
                if message.get_content_type() == "text/html":
                    html_parts.append(content)
                else:
                    plain_parts.append(content)

        html_results = [
            read_html_content(html)
            for html in html_parts
        ]

        result["text_chars"] = sum(
            item["text_chars"] for item in html_results
        ) + sum(len(text.strip()) for text in plain_parts)

        result["table_count"] = sum(
            item["table_count"] for item in html_results
        )
        result["image_count"] = sum(
            item["image_count"] for item in html_results
        )

    except Exception as exc:
        result["read_status"] = "ERROR"
        result["error"] = str(exc)[:300]

    return result