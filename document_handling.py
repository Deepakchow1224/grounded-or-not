"""Text extraction from validated PDF, TXT, and DOCX documents."""

from pathlib import Path
from typing import Union

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


class DocumentReadError(ValueError):
    """Raised when a supported document cannot be read or extracted."""


class NoExtractableTextError(DocumentReadError):
    """Raised when a PDF has no text layer available to extract."""


def _extract_docx_blocks(container) -> list[str]:
    """Extract paragraphs and tables from a document body or table cell."""
    element = container.element if hasattr(container, "element") else container._tc
    if hasattr(element, "body"):
        element = element.body
    blocks = []
    for child in element.iterchildren():
        if isinstance(child, CT_P):
            blocks.append(Paragraph(child, container).text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, container)
            rows = []
            # Keep the XML elements themselves alive while deduplicating. Using
            # only id(cell._tc) allowed Python to recycle proxy object IDs for
            # later, distinct cells and silently skip their contents.
            seen_cells = []
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    cell_element = cell._tc
                    if any(cell_element is previous for previous in seen_cells):
                        continue
                    seen_cells.append(cell_element)
                    cells.append(_extract_docx_blocks(cell))
                rows.append(" | ".join("\n".join(cell_blocks) for cell_blocks in cells))
            blocks.append("\n".join(rows))
    return blocks


def extract_document_text(path: Union[str, Path]) -> str:
    """Extract text from a supported document.

    Call ``document_validation.validate_document_file`` before this function.
    Paragraphs, table rows/cells, and PDF pages are separated by newline and
    `` | `` delimiters; TXT line endings are preserved by universal-newline
    text mode.
    """
    document_path = Path(path)
    extension = document_path.suffix.lower()
    try:
        if extension == ".txt":
            text = document_path.read_text(encoding="utf-8")
        elif extension == ".docx":
            doc = Document(document_path)
            text = "\n".join(_extract_docx_blocks(doc))
        elif extension == ".pdf":
            reader = PdfReader(str(document_path))
            if reader.is_encrypted:
                raise DocumentReadError(
                    f"PDF is password-protected and cannot be read: {document_path}"
                )
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if not text.strip():
                raise NoExtractableTextError(
                    "PDF contains no extractable text. OCR is not supported in version 1."
                )
        else:
            raise DocumentReadError(
                "Unsupported document format. Supported formats are PDF (.pdf), "
                "plain text (.txt), and Word (.docx)."
            )
    except DocumentReadError:
        raise
    except UnicodeError as exc:
        raise DocumentReadError(f"Text file is not valid UTF-8: {document_path}") from exc
    except Exception as exc:
        # Parser libraries surface malformed files with several exception types.
        raise DocumentReadError(f"Could not read document: {document_path}") from exc

    return text
