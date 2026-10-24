import pymupdf
import pytest

from visual_rag.visual_pages import iter_rendered_pages


def create_sample_pdf(path):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Financial revenue table")
        pdf.save(path)


def test_render_page_and_preserve_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    records = list(
        iter_rendered_pages(
            pdf_path=pdf_path,
            document_id="doc_test",
            output_root=tmp_path / "images",
            page_numbers=[1],
        )
    )

    assert len(records) == 1
    assert records[0]["page_number"] == 1
    assert records[0]["document_id"] == "doc_test"
    assert records[0]["evidence_type"] == "page_image"
    assert __import__("pathlib").Path(
        records[0]["image_path"]
    ).is_file()


def test_reject_invalid_page_number(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    with pytest.raises(ValueError, match="outside the PDF range"):
        list(
            iter_rendered_pages(
                pdf_path=pdf_path,
                document_id="doc_test",
                output_root=tmp_path / "images",
                page_numbers=[2],
            )
        )