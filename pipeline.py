"""End-to-end orchestration for grounded answer verification."""

from claim_extractor import extract_claims
from document_handling import extract_document_text
from document_validation import DEFAULT_MAX_FILE_SIZE_BYTES, validate_document_file
from evidence_retriever import retrieve_evidence
from input_validation import validate_inputs
from missing_fact_detector import detect_missing_facts as _detect_missing_facts
from text_chunker import chunk_text
from verdict_assigner import VerdictAssigner


def verify_answer(
    reference_path,
    answer,
    *,
    max_file_size_bytes=DEFAULT_MAX_FILE_SIZE_BYTES,
    chunk_size=3,
    overlap=1,
    top_k=3,
    verdict_assigner=None,
    detect_missing_facts=False,
) -> dict:
    """Verify answer claims against a validated reference document.

    Document, input, retrieval, and model errors are allowed to propagate from
    their owning modules. The returned claim records are the actual results
    from ``VerdictAssigner.assign``; this function does not infer scores or
    explanations of its own.
    """
    if not isinstance(detect_missing_facts, bool):
        raise TypeError("detect_missing_facts must be a boolean")
    document_path = validate_document_file(reference_path, max_file_size_bytes)
    reference_text = extract_document_text(document_path)
    reference_text, answer = validate_inputs(reference_text, answer)

    reference_metadata = {
        "source": "file",
        "path": str(document_path),
        "format": document_path.suffix.lower(),
        "size_bytes": document_path.stat().st_size,
    }

    result, assigner = _verify_reference_text(
        reference_text,
        answer,
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=top_k,
        verdict_assigner=verdict_assigner,
    )
    result["reference_document"] = reference_metadata
    if detect_missing_facts:
        assigner = assigner if assigner is not None else VerdictAssigner()
        result["missing_fact_analysis"] = _detect_missing_facts(
            reference_text,
            answer,
            chunk_size=chunk_size,
            overlap=overlap,
            top_k=top_k,
            verdict_assigner=assigner,
        )
    return result


def verify_answer_text(
    reference_text,
    answer,
    *,
    chunk_size=3,
    overlap=1,
    top_k=3,
    verdict_assigner=None,
    detect_missing_facts=False,
) -> dict:
    """Verify answer claims directly against reference text supplied in memory."""
    if not isinstance(detect_missing_facts, bool):
        raise TypeError("detect_missing_facts must be a boolean")
    reference_text, answer = validate_inputs(reference_text, answer)
    reference_metadata = {
        "source": "text",
        "path": None,
        "format": "text/plain",
        "size_bytes": len(reference_text.encode("utf-8")),
    }
    result, assigner = _verify_reference_text(
        reference_text,
        answer,
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=top_k,
        verdict_assigner=verdict_assigner,
    )
    result["reference_document"] = reference_metadata
    if detect_missing_facts:
        assigner = assigner if assigner is not None else VerdictAssigner()
        result["missing_fact_analysis"] = _detect_missing_facts(
            reference_text,
            answer,
            chunk_size=chunk_size,
            overlap=overlap,
            top_k=top_k,
            verdict_assigner=assigner,
        )
    return result


def _verify_reference_text(
    reference_text,
    answer,
    *,
    chunk_size,
    overlap,
    top_k,
    verdict_assigner,
) -> tuple[dict, VerdictAssigner | None]:
    """Run the shared claim extraction, retrieval, and verdict pipeline."""
    claims = extract_claims(answer)
    if not claims:
        return {"claims": []}, verdict_assigner

    chunks = chunk_text(reference_text, chunk_size=chunk_size, overlap=overlap)
    retrieval_results = retrieve_evidence(claims, chunks, top_k=top_k)
    assigner = verdict_assigner if verdict_assigner is not None else VerdictAssigner()
    return {"claims": assigner.assign(retrieval_results)}, assigner
