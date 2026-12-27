"""File type and byte-size validation for reference documents."""

from pathlib import Path
from typing import Union

DEFAULT_MAX_FILE_SIZE_BYTES = 25_000_000
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".docx"})
SUPPORTED_FORMATS_MESSAGE = "Supported formats are PDF (.pdf), plain text (.txt), and Word (.docx)."


class DocumentValidationError(ValueError):
    """Raised when a document path, format, or size is invalid."""


def validate_document_file(
    path: Union[str, Path], max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
) -> Path:
    """Validate a document's supported extension and actual size in bytes.

    The limit applies to this file alone. The default is 25 MB (25,000,000
    bytes); callers may pass a different positive byte limit.
    """
    if isinstance(max_size_bytes, bool) or not isinstance(max_size_bytes, int) or max_size_bytes <= 0:
        raise ValueError("max_size_bytes must be a positive integer")
    try:
        document_path = Path(path)
    except (TypeError, ValueError) as exc:
        raise DocumentValidationError("Document path is invalid.") from exc

    if document_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DocumentValidationError(SUPPORTED_FORMATS_MESSAGE)
    try:
        size_bytes = document_path.stat().st_size
    except FileNotFoundError as exc:
        raise DocumentValidationError(f"Document not found: {document_path}") from exc
    except OSError as exc:
        raise DocumentValidationError(f"Cannot access document: {document_path}") from exc

    if size_bytes > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise DocumentValidationError(
            f"Document is {size_bytes} bytes, exceeding the {max_size_bytes}-byte "
            f"limit ({limit_mb:g} MiB): {document_path}"
        )
    if not document_path.is_file():
        raise DocumentValidationError(f"Document is not a regular file: {document_path}")
    return document_path
