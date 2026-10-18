from visual_rag.text_rag import chunk_page_text, stable_chunk_id


def test_empty_page_produces_no_chunks():
    assert chunk_page_text(
        " \n ", document_id="doc_test", source_filename="sample.pdf",
        source_path="dataset/sample.pdf", page_number=1,
    ) == []


def test_chunks_keep_page_provenance_and_deterministic_ids():
    text = "\n".join([f"Financial table row {i}: revenue {i * 10}" for i in range(20)])
    kwargs = dict(
        document_id="doc_test", source_filename="sample.pdf",
        source_path="dataset/sample.pdf", page_number=7, chunk_size=120, overlap=20,
    )
    first = chunk_page_text(text, **kwargs)
    second = chunk_page_text(text, **kwargs)
    assert len(first) > 1
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert all(c.document_id == "doc_test" for c in first)
    assert all(c.page_number == 7 for c in first)
    assert all(c.source_filename == "sample.pdf" for c in first)


def test_stable_chunk_id_changes_when_source_changes():
    a = stable_chunk_id("doc", 1, 0, "revenue 100")
    b = stable_chunk_id("doc", 2, 0, "revenue 100")
    c = stable_chunk_id("doc", 1, 0, "revenue 200")
    assert len(a) == 32
    assert len({a, b, c}) == 3
