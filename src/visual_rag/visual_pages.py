"""Render PDF pages as images for Visual RAG."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator, Sequence
from typing import Any

import pymupdf
from PIL import Image

def iter_rendered_pages(
    pdf_path: Path,
    document_id: str,
    output_root: Path,
    dpi: int = 144,
    page_numbers: Sequence[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Render selected 1-based PDF pages and yield their metadata."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not 72 <= dpi <= 300:
        raise ValueError("dpi must be between 72 and 300")

    with pymupdf.open(pdf_path) as pdf:
        if page_numbers is None:
            selected_pages = range(1, len(pdf) + 1)
        else:
            selected_pages = sorted(set(page_numbers))

        for page_number in selected_pages:
            if not 1 <= page_number <= len(pdf):
                raise ValueError(
                    f"Page {page_number} is outside the PDF range "
                    f"(1-{len(pdf)})."
                )

            page = pdf.load_page(page_number - 1)
            pixmap = page.get_pixmap(
                dpi=dpi,
                colorspace=pymupdf.csRGB,
                alpha=False,
            )

            image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )

            image_path = (
                output_root
                / document_id
                / f"page_{page_number:04d}.jpg"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)

            image.save(
                image_path,
                format="JPEG",
                quality=95,
                subsampling=0,
                optimize=True,
            )

            yield {
                "document_id": document_id,
                "source_filename": pdf_path.name,
                "source_path": str(pdf_path.resolve()),
                "page_number": page_number,
                "image_path": str(image_path.resolve()),
                "image_width": pixmap.width,
                "image_height": pixmap.height,
                "render_dpi": dpi,
                "evidence_type": "page_image",
            }