"""Validation for answer text and extracted reference text."""


def validate_reference_text(reference_text: str) -> str:
    """Return extracted reference text or raise for invalid/empty input."""
    if not isinstance(reference_text, str):
        raise TypeError("reference_text must be a string")
    if not reference_text.strip():
        raise ValueError("Reference document contains no text.")
    return reference_text


def validate_answer_text(answer: str) -> str:
    """Return answer text or raise for invalid/empty input."""
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    if not answer.strip():
        raise ValueError("Answer must not be empty or whitespace-only.")
    return answer


def validate_inputs(reference_document: str, answer: str) -> tuple[str, str]:
    """Validate both text inputs while preserving their original contents."""
    return validate_reference_text(reference_document), validate_answer_text(answer)
