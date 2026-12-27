import contextlib
import io
import unittest
from unittest.mock import patch

from document_handling import DocumentReadError
from document_validation import DocumentValidationError
from main import main
from verdict_assigner import ModelLoadError


def sample_result():
    return {
        "reference_document": {
            "path": "reference.txt",
            "format": ".txt",
            "size_bytes": 123,
        },
        "claims": [
            {
                "claim": "The company was founded in 2015.",
                "verdict": "Supported",
                "confidence": 0.93,
                "reason": "A retrieved passage decisively entails the claim.",
                "conflicting_evidence": False,
                "evidence": [
                    {
                        "text": "The company was founded in 2015.",
                        "nli_premise": "The company was founded in 2015.",
                        "retrieval_similarity": 0.82,
                        "rank": 1,
                        "relevance_status": "relevant",
                        "eligible": True,
                        "relevance_reason": "Subject and factual relation match.",
                        "nli": {"entailment": 0.93, "contradiction": 0.02, "neutral": 0.05},
                        "predicted_relation": "entailment",
                        "window_results": [],
                    },
                    {
                        "text": "A contradictory passage is retained too.",
                        "nli_premise": "A contradictory passage is retained too.",
                        "retrieval_similarity": 0.41,
                        "rank": 2,
                        "relevance_status": "scope_mismatch",
                        "eligible": False,
                        "relevance_reason": "The passage's explicit date differs from the claim's date.",
                        "nli": {"entailment": 0.04, "contradiction": 0.90, "neutral": 0.06},
                        "predicted_relation": "contradiction",
                        "window_results": [],
                    },
                ],
            },
            {
                "claim": "The company has 500 employees.",
                "verdict": "Not Supported",
                "confidence": 0.88,
                "reason": "A retrieved passage decisively contradicts the claim.",
                "conflicting_evidence": False,
                "evidence": [],
            },
            {
                "claim": "The company will expand next year.",
                "verdict": "Uncertain",
                "confidence": None,
                "reason": "No retrieved evidence was available.",
                "conflicting_evidence": False,
                "evidence": [],
            },
        ],
    }


class MainTests(unittest.TestCase):
    def invoke(self, argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_required_arguments_are_enforced_by_argparse(self):
        with self.assertRaises(SystemExit) as raised:
            main([])
        self.assertEqual(raised.exception.code, 2)

    @patch("main.verify_answer", return_value=sample_result())
    def test_defaults_and_correct_pipeline_invocation(self, verify):
        code, output, _ = self.invoke(["--reference", "reference.txt", "--answer", "A claim."])
        self.assertEqual(code, 0)
        verify.assert_called_once_with(
            "reference.txt", "A claim.", chunk_size=3, overlap=1, top_k=3,
            detect_missing_facts=False,
        )
        self.assertIn("Grounded or Not", output)
        self.assertIn("reference.txt", output)

    @patch("main.verify_answer", return_value=sample_result())
    def test_custom_arguments_are_forwarded(self, verify):
        code, _, _ = self.invoke([
            "--reference", "ref.docx", "--answer", "A claim.",
            "--chunk-size", "5", "--overlap", "2", "--top-k", "4",
        ])
        self.assertEqual(code, 0)
        verify.assert_called_once_with(
            "ref.docx", "A claim.", chunk_size=5, overlap=2, top_k=4,
            detect_missing_facts=False,
        )

    @patch("main.verify_answer", return_value={
        "reference_document": {"path": "ref.txt", "format": ".txt", "size_bytes": 10},
        "claims": [],
        "missing_fact_analysis": {
            "facts": [
                {
                    "reference_fact": "The clinic has 18 examination rooms.",
                    "status": "missing",
                    "reason": "No matching answer claim was found.",
                    "reference_evidence": [{"text": "The clinic has 18 examination rooms."}],
                    "focused_reference_premises": ["The clinic has 18 examination rooms."],
                    "answer_evidence": [],
                },
                {
                    "reference_fact": "The clinic is closed on weekends.",
                    "status": "uncertain",
                    "reason": "The comparison could not be resolved.",
                    "reference_evidence": [{"text": "The clinic is closed on weekends."}],
                    "focused_reference_premises": ["The clinic is closed on weekends."],
                    "answer_evidence": [{
                        "text": "The clinic is generally available.",
                        "predicted_relation": "neutral",
                        "nli": {"neutral": 0.97},
                    }],
                },
            ],
            "missing_facts": [],
        },
    })
    def test_missing_fact_flag_and_diagnostics_are_displayed(self, verify):
        code, output, _ = self.invoke([
            "--reference", "ref.txt", "--answer", "A claim.", "--detect-missing-facts"
        ])
        self.assertEqual(code, 0)
        verify.assert_called_once_with(
            "ref.txt", "A claim.", chunk_size=3, overlap=1, top_k=3,
            detect_missing_facts=True,
        )
        self.assertIn("Missing-Fact Detection", output)
        self.assertIn("Status: missing", output)
        self.assertIn("Status: uncertain", output)
        self.assertIn("The clinic has 18 examination rooms.", output)
        self.assertIn("The clinic is closed on weekends.", output)
        self.assertIn("Focused reference premise [1]", output)
        self.assertIn("NLI: neutral", output)

    @patch("main.verify_answer", return_value=sample_result())
    def test_verdict_confidence_reason_and_evidence_are_displayed(self, _verify):
        code, output, _ = self.invoke(["--reference", "ref.txt", "--answer", "answer"])
        self.assertEqual(code, 0)
        for verdict in ("Supported", "Not Supported", "Uncertain"):
            self.assertIn(verdict, output)
        self.assertIn("Confidence: 0.930", output)
        self.assertIn("Confidence: N/A", output)
        self.assertIn("Conflicting evidence: no", output)
        self.assertIn("A retrieved passage decisively entails the claim.", output)
        self.assertIn("[1] similarity=0.820", output)
        self.assertIn("[2] similarity=0.410", output)
        self.assertIn("A contradictory passage is retained too.", output)
        self.assertIn("NLI premise: The company was founded in 2015.", output)
        self.assertIn("NLI premise: A contradictory passage is retained too.", output)
        self.assertIn("Relevance status: relevant", output)
        self.assertIn("Relevance status: scope_mismatch", output)
        self.assertIn("Eligible: True", output)
        self.assertIn("Eligible: False", output)
        self.assertIn(
            "Exclusion reason: The passage's explicit date differs from the claim's date.",
            output,
        )
        self.assertNotIn("Exclusion reason: Subject and factual relation match.", output)
        self.assertIn("NLI relation: contradiction", output)
        self.assertIn("entailment=0.930, contradiction=0.020, neutral=0.050", output)

    def test_multiple_focused_premises_and_individual_predictions_are_displayed(self):
        result = sample_result()
        evidence = result["claims"][0]["evidence"][0]
        evidence["nli_premise"] = "Harborview Clinic operates Monday through Friday."
        evidence["nli_premises"] = [
            "Harborview Clinic operates Monday through Friday.",
            "The clinic is closed on Saturdays and Sundays.",
        ]
        evidence["window_results"] = [
            {
                "premise_index": 0,
                "premise": evidence["nli_premises"][0],
                "predicted_relation": "neutral",
                "nli": {"entailment": 0.4, "contradiction": 0.3, "neutral": 0.3},
            },
            {
                "premise_index": 1,
                "premise": evidence["nli_premises"][1],
                "predicted_relation": "contradiction",
                "nli": {"entailment": 0.01, "contradiction": 0.98, "neutral": 0.01},
            },
        ]
        with patch("main.verify_answer", return_value=result):
            code, output, _ = self.invoke(
                ["--reference", "ref.txt", "--answer", "answer"]
            )

        self.assertEqual(code, 0)
        self.assertIn("NLI premises:", output)
        self.assertIn("[1] Harborview Clinic operates Monday through Friday.", output)
        self.assertIn("[2] The clinic is closed on Saturdays and Sundays.", output)
        self.assertIn("Individual NLI results:", output)
        self.assertIn("[1] relation=neutral", output)
        self.assertIn("[2] relation=contradiction", output)

    @patch("main.verify_answer", return_value={
        "reference_document": {"path": "ref.txt", "format": ".txt", "size_bytes": 10},
        "claims": [],
    })
    def test_no_claims_message(self, _verify):
        code, output, _ = self.invoke(["--reference", "ref.txt", "--answer", "Hello!"])
        self.assertEqual(code, 0)
        self.assertIn("No claims were found", output)

    def test_invalid_document_returns_nonzero_and_prints_stderr(self):
        with patch("main.verify_answer", side_effect=DocumentValidationError("unsupported format")):
            code, _, stderr = self.invoke(["--reference", "ref.xls", "--answer", "A claim."])
        self.assertEqual(code, 1)
        self.assertIn("unsupported format", stderr)

    def test_unreadable_document_returns_nonzero(self):
        with patch("main.verify_answer", side_effect=DocumentReadError("could not read file")):
            code, _, stderr = self.invoke(["--reference", "ref.pdf", "--answer", "A claim."])
        self.assertEqual(code, 1)
        self.assertIn("could not read file", stderr)

    def test_empty_answer_returns_nonzero(self):
        with patch("main.verify_answer", side_effect=ValueError("Answer must not be empty")):
            code, _, stderr = self.invoke(["--reference", "ref.txt", "--answer", " "])
        self.assertEqual(code, 1)
        self.assertIn("Answer must not be empty", stderr)

    def test_model_loading_error_returns_nonzero(self):
        with patch("main.verify_answer", side_effect=ModelLoadError("model unavailable")):
            code, _, stderr = self.invoke(["--reference", "ref.txt", "--answer", "A claim."])
        self.assertEqual(code, 1)
        self.assertIn("model unavailable", stderr)

    def test_argparse_rejects_non_integer_option_with_exit_two(self):
        with self.assertRaises(SystemExit) as raised:
            main(["--reference", "ref.txt", "--answer", "A claim.", "--top-k", "many"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
