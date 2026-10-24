import logging

from visual_rag.evidence_retrieval import _KnownSigLIP2ConfigWarningFilter


def make_record(message: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="transformers.configuration_utils",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_filters_known_siglip2_bos_warning_only():
    warning_filter = _KnownSigLIP2ConfigWarningFilter()
    record = make_record(
        "Model config: bos_token_id must be `None` or an integer within "
        "the vocabulary (between 0 and 31999), got 49406."
    )
    assert warning_filter.filter(record) is False


def test_filters_known_siglip2_eos_warning_only():
    warning_filter = _KnownSigLIP2ConfigWarningFilter()
    record = make_record(
        "Model config: eos_token_id must be `None` or an integer within "
        "the vocabulary (between 0 and 31999), got 49407."
    )
    assert warning_filter.filter(record) is False


def test_keeps_unrelated_transformers_warnings():
    warning_filter = _KnownSigLIP2ConfigWarningFilter()
    record = make_record("An unrelated Transformers warning.")
    assert warning_filter.filter(record) is True
