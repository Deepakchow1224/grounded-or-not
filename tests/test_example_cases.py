"""Offline example checks and opt-in real-model example integration tests."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from claim_extractor import extract_claims
from evidence_retriever import retrieve_evidence
from pipeline import verify_answer
from text_chunker import chunk_text
from verdict_assigner import VerdictAssigner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "examples"
EXAMPLES_README = EXAMPLES_DIR / "README.md"

EXAMPLE_DOCUMENTS = (
    "maple_grove_library.txt",
    "harborview_clinic.txt",
    "willow_creek_farm.txt",
)


def _documented_example(reference_filename: str) -> tuple[str, list[tuple[str, str]]]:
    """Read the answer and expected claim verdicts from the examples README."""
    lines = EXAMPLES_README.read_text(encoding="utf-8").splitlines()
    reference_marker = f"({reference_filename})"
    reference_index = next(
        index for index, line in enumerate(lines) if reference_marker in line
    )
    section_start = max(
        index for index in range(reference_index + 1) if lines[index].startswith("## ")
    )
    section_end = next(
        (
            index
            for index in range(reference_index + 1, len(lines))
            if lines[index].startswith("## ")
        ),
        len(lines),
    )
    section_lines = lines[section_start:section_end]
    answer = next(line[2:].strip() for line in section_lines if line.startswith("> "))

    expected = []
    in_expected_table = False
    for line in section_lines:
        if line.startswith("| Extracted claim | Expected verdict |"):
            in_expected_table = True
            continue
        if in_expected_table and line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) != 2 or set(cells[0]) <= {"-", ":"}:
                continue
            expected.append((cells[0], cells[1]))
        elif in_expected_table and expected:
            break
    if not answer or not expected:
        raise ValueError(f"Could not read documented example for {reference_filename}")
    return answer, expected


class OfflineExampleTests(unittest.TestCase):
    def test_actual_example_documents_and_documented_answers_are_loadable(self):
        for filename in EXAMPLE_DOCUMENTS:
            with self.subTest(example=filename):
                reference = (EXAMPLES_DIR / filename).read_text(encoding="utf-8")
                answer, expected = _documented_example(filename)
                self.assertTrue(reference.strip())
                self.assertEqual(extract_claims(answer), [claim for claim, _ in expected])

    def test_example_claims_retrieve_evidence_from_the_actual_documents(self):
        for filename in EXAMPLE_DOCUMENTS:
            with self.subTest(example=filename):
                reference = (EXAMPLES_DIR / filename).read_text(encoding="utf-8")
                answer, expected = _documented_example(filename)
                claims = extract_claims(answer)
                chunks = chunk_text(reference)
                retrieved = retrieve_evidence(claims, chunks)

                self.assertEqual([item["claim"] for item in retrieved], claims)
                self.assertEqual(len(retrieved), len(expected))
                for item in retrieved:
                    self.assertTrue(item["evidence"], item["claim"])
                    self.assertTrue(
                        all(evidence["text"] in chunks for evidence in item["evidence"])
                    )
                    self.assertTrue(
                        any(evidence["eligible"] for evidence in item["evidence"]),
                        item["claim"],
                    )


@unittest.skipUnless(
    os.environ.get("RUN_NLI_EXAMPLE_TESTS") == "1",
    "set RUN_NLI_EXAMPLE_TESTS=1 to run the three real-model example tests",
)
class RealModelExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Shared across all three examples so the checkpoint loads once.
        cls.assigner = VerdictAssigner()

    def _assert_example(self, filename: str):
        answer, expected = _documented_example(filename)
        result = verify_answer(
            EXAMPLES_DIR / filename,
            answer,
            verdict_assigner=self.assigner,
        )
        actual = [
            (claim_result["claim"], claim_result["verdict"])
            for claim_result in result["claims"]
        ]
        self.assertEqual(actual, expected)

    def test_maple_grove_library_example(self):
        self._assert_example("maple_grove_library.txt")

    def test_harborview_clinic_example(self):
        self._assert_example("harborview_clinic.txt")

    def test_willow_creek_farm_example(self):
        self._assert_example("willow_creek_farm.txt")


if __name__ == "__main__":
    unittest.main()
