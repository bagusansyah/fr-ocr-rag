from visual_rag.retrieval_metrics import score_page_retrieval


def test_hit_within_top_k():
    ranked = [("doc_a", 1), ("doc_b", 3), ("doc_a", 2)]
    result = score_page_retrieval(("doc_a", 2), ranked, top_k=5)

    assert result["hit_at_k"] == 1
    assert result["gold_page_rank"] == 3
    assert result["precision_at_k"] == 0.2
    assert result["recall_at_k"] == 1.0


def test_gold_page_outside_top_k():
    ranked = [(f"doc_{i}", i) for i in range(1, 8)]
    result = score_page_retrieval(("doc_6", 6), ranked, top_k=5)

    assert result["hit_at_k"] == 0
    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] == 0.0
    assert result["reciprocal_rank"] == 1 / 6


def test_gold_page_not_retrieved():
    result = score_page_retrieval(
        ("missing", 1), [("doc_a", 1)], top_k=5
    )

    assert result["hit_at_k"] == 0
    assert result["gold_page_rank"] is None
    assert result["f1_at_k"] == 0.0