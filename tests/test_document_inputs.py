import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from document_validation import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DocumentValidationError,
    validate_document_file,
)
from input_validation import validate_answer_text, validate_inputs, validate_reference_text


class InputValidationTests(unittest.TestCase):
    def test_valid_inputs_are_preserved(self):
        self.assertEqual(validate_inputs(" Reference\n", " Answer "), (" Reference\n", " Answer "))

    def test_rejects_empty_reference_and_answer(self):
        for value in ("", " \n\t"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_reference_text(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_answer_text(value)

    def test_rejects_non_string_values(self):
        with self.assertRaises(TypeError):
            validate_reference_text(None)
        with self.assertRaises(TypeError):
            validate_answer_text(3)


class DocumentValidationTests(unittest.TestCase):
    def test_accepts_each_supported_extension_case_insensitively(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("ref.pdf", "ref.txt", "ref.docx", "REF.PDF"):
                path = Path(folder, name)
                path.write_bytes(b"x")
                self.assertEqual(validate_document_file(path), path)

    def test_rejects_unsupported_extension_with_supported_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "voice.mp3")
            path.write_bytes(b"x")
            with self.assertRaisesRegex(DocumentValidationError, "Supported formats"):
                validate_document_file(path)

    def test_size_limit_uses_actual_bytes_and_is_configurable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ref.txt")
            path.write_bytes(b"12345")
            self.assertEqual(validate_document_file(path, max_size_bytes=5), path)
            with self.assertRaisesRegex(DocumentValidationError, "5 bytes"):
                validate_document_file(path, max_size_bytes=4)

    def test_default_limit_is_25_mib(self):
        self.assertEqual(DEFAULT_MAX_FILE_SIZE_BYTES, 25_000_000)

    def test_missing_and_invalid_limit(self):
        with self.assertRaisesRegex(DocumentValidationError, "not found"):
            validate_document_file("missing.txt")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ref.txt")
            path.write_text("ok")
            with self.assertRaises(ValueError):
                validate_document_file(path, max_size_bytes=0)


class DocumentHandlingTests(unittest.TestCase):
    def test_txt_keeps_line_breaks_and_empty_text_is_rejected_by_validation(self):
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ref.txt")
            path.write_text("First line\n\nLast line", encoding="utf-8")
            self.assertEqual(extract_document_text(path), "First line\n\nLast line")
            path.write_text("  \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_reference_text(extract_document_text(path))

    def test_docx_paragraph_boundaries(self):
        from docx import Document
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ref.docx")
            doc = Document()
            doc.add_paragraph("First paragraph")
            doc.add_paragraph("Second paragraph")
            doc.save(path)
            self.assertEqual(extract_document_text(path), "First paragraph\nSecond paragraph")

    def test_docx_extracts_table_rows_and_cell_boundaries(self):
        from docx import Document
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "table.docx")
            doc = Document()
            doc.add_paragraph("Intro paragraph")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Name"
            table.cell(0, 1).text = "Role"
            table.cell(1, 0).text = "Asha"
            table.cell(1, 1).text = "Engineer"
            doc.add_paragraph("Closing paragraph")
            doc.save(path)

            self.assertEqual(
                extract_document_text(path),
                "Intro paragraph\nName | Role\nAsha | Engineer\nClosing paragraph",
            )

    def test_docx_multiple_tables_preserve_document_order(self):
        from docx import Document
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "ordered.docx")
            doc = Document()
            doc.add_paragraph("Before first table")
            first = doc.add_table(rows=1, cols=1)
            first.cell(0, 0).text = "First table content"
            doc.add_paragraph("Between tables")
            second = doc.add_table(rows=1, cols=2)
            second.cell(0, 0).text = "Second table left"
            second.cell(0, 1).text = "Second table right"
            doc.add_paragraph("After second table")
            doc.save(path)

            text = extract_document_text(path)
            expected_order = [
                "Before first table", "First table content", "Between tables",
                "Second table left | Second table right", "After second table",
            ]
            positions = [text.index(part) for part in expected_order]
            self.assertEqual(positions, sorted(positions))

    def test_docx_extracts_nested_table_content(self):
        from docx import Document
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "nested.docx")
            doc = Document()
            outer = doc.add_table(rows=1, cols=2)
            outer.cell(0, 0).text = "Outer cell"
            nested = outer.cell(0, 1).add_table(rows=2, cols=2)
            nested.cell(0, 0).text = "Nested A"
            nested.cell(0, 1).text = "Nested B"
            nested.cell(1, 0).text = "Nested C"
            nested.cell(1, 1).text = "Nested D"
            doc.save(path)

            text = extract_document_text(path)
            self.assertIn("Outer cell", text)
            self.assertIn("Nested A | Nested B", text)
            self.assertIn("Nested C | Nested D", text)

    def test_docx_merged_cells_are_not_repeated(self):
        from docx import Document
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "merged.docx")
            doc = Document()
            table = doc.add_table(rows=2, cols=3)
            table.cell(0, 0).merge(table.cell(0, 1)).text = "Merged heading"
            table.cell(0, 2).text = "Other heading"
            table.cell(1, 0).text = "Row two A"
            table.cell(1, 1).text = "Row two B"
            table.cell(1, 2).text = "Row two C"
            doc.save(path)

            text = extract_document_text(path)
            self.assertEqual(text.count("Merged heading"), 1)
            self.assertIn("Merged heading | Other heading", text)
            self.assertIn("Row two A | Row two B | Row two C", text)

    def test_pdf_text_and_no_text_case(self):
        from document_handling import NoExtractableTextError, extract_document_text

        class Page:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                return self.text

        class Reader:
            is_encrypted = False

            def __init__(self, _path):
                self.pages = [Page("Page one"), Page("Page two")]

        with patch("document_handling.PdfReader", Reader):
            self.assertEqual(extract_document_text("ref.pdf"), "Page one\nPage two")

        class EmptyReader(Reader):
            def __init__(self, _path):
                self.pages = [Page(None)]

        with patch("document_handling.PdfReader", EmptyReader):
            with self.assertRaisesRegex(NoExtractableTextError, "OCR is not supported"):
                extract_document_text("ref.pdf")

    def test_real_pdf_integration(self):
        from pypdf import PdfWriter
        from pypdf.generic import (
            DecodedStreamObject,
            DictionaryObject,
            NameObject,
        )
        from document_handling import extract_document_text

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "integration.pdf")
            writer = PdfWriter()
            page = writer.add_blank_page(width=300, height=200)
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
            })
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 30 150 Td (PDF integration text) Tj ET")
            page[NameObject("/Contents")] = writer._add_object(stream)
            with path.open("wb") as output:
                writer.write(output)

            self.assertIn("PDF integration text", extract_document_text(path))

    def test_protected_corrupt_and_unreadable_documents(self):
        from document_handling import DocumentReadError, extract_document_text

        class EncryptedReader:
            is_encrypted = True

            def __init__(self, _path):
                pass

        with patch("document_handling.PdfReader", EncryptedReader):
            with self.assertRaisesRegex(DocumentReadError, "password-protected"):
                extract_document_text("ref.pdf")
        with patch("document_handling.PdfReader", side_effect=ValueError("bad PDF")):
            with self.assertRaisesRegex(DocumentReadError, "Could not read"):
                extract_document_text("ref.pdf")
        with tempfile.TemporaryDirectory() as folder:
            corrupt = Path(folder, "broken.docx")
            corrupt.write_bytes(b"not a docx")
            with self.assertRaises(DocumentReadError):
                extract_document_text(corrupt)
            missing = Path(folder, "missing.txt")
            with self.assertRaises(DocumentReadError):
                extract_document_text(missing)


if __name__ == "__main__":
    unittest.main()
