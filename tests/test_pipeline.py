import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evidence_retriever import retrieve_evidence
from pipeline import verify_answer, verify_answer_text
from text_chunker import chunk_text
from verdict_assigner import ModelLoadError


class StubAssigner:
    def __init__(self, results=None, error=None):
        self.results = results
        self.error = error
        self.received = None

    def assign(self, retrieval_results):
        self.received = retrieval_results
        if self.error:
            raise self.error
        if self.results is not None:
            return self.results
        results = []
        for item in retrieval_results:
            if not item["evidence"]:
                results.append({
                    "claim": item["claim"],
                    "verdict": "Uncertain",
                    "confidence": None,
                    "reason": "No retrieved evidence was available.",
                    "conflicting_evidence": False,
                    "evidence": [],
                })
            else:
                results.append({
                    "claim": item["claim"],
                    "verdict": "Supported",
                    "confidence": 0.91,
                    "reason": "Stub result.",
                    "conflicting_evidence": False,
                    "evidence": [
                        {
                            "text": evidence["text"],
                            "retrieval_similarity": evidence["similarity"],
                            "rank": evidence["rank"],
                            "nli": {
                                "entailment": 0.91,
                                "contradiction": 0.02,
                                "neutral": 0.07,
                            },
                            "predicted_relation": "entailment",
                            "window_results": [],
                        }
                        for evidence in item["evidence"]
                    ],
                })
        return results


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.reference_path = Path(self.temp_dir.name) / "reference.txt"
        self.reference_path.write_text(
            "The company was founded in 2015. It is headquartered in Hyderabad. "
            "The company has 200 employees.",
            encoding="utf-8",
        )

    def test_successful_end_to_end_pipeline(self):
        assigner = StubAssigner()
        result = verify_answer(
            self.reference_path,
            "The company was founded in 2015.",
            verdict_assigner=assigner,
        )

        self.assertEqual(result["reference_document"]["path"], str(self.reference_path))
        self.assertEqual(result["reference_document"]["source"], "file")
        self.assertEqual(result["reference_document"]["format"], ".txt")
        self.assertEqual(result["reference_document"]["size_bytes"], self.reference_path.stat().st_size)
        claim_result = result["claims"][0]
        self.assertEqual(claim_result["claim"], "The company was founded in 2015.")
        self.assertEqual(claim_result["verdict"], "Supported")
        self.assertEqual(claim_result["confidence"], 0.91)
        self.assertEqual(claim_result["evidence"][0]["retrieval_similarity"],
                         assigner.received[0]["evidence"][0]["similarity"])
        self.assertEqual(claim_result["evidence"][0]["rank"], 1)
        self.assertEqual(claim_result["evidence"][0]["predicted_relation"], "entailment")

    def test_invalid_document_propagates(self):
        invalid_path = Path(self.temp_dir.name) / "reference.xlsx"
        invalid_path.write_text("unsupported", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Supported formats"):
            verify_answer(invalid_path, "A claim.", verdict_assigner=StubAssigner())

    def test_empty_answer_propagates(self):
        with self.assertRaisesRegex(ValueError, "Answer must not be empty"):
            verify_answer(self.reference_path, "  ", verdict_assigner=StubAssigner())

    def test_empty_reference_text_propagates(self):
        self.reference_path.write_text(" \n\t", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Reference document contains no text"):
            verify_answer(self.reference_path, "A claim.", verdict_assigner=StubAssigner())

    def test_no_claims_returns_empty_without_loading_model(self):
        with patch("pipeline.extract_claims", return_value=[]), patch(
            "pipeline.VerdictAssigner", side_effect=AssertionError("must not instantiate")
        ):
            result = verify_answer(self.reference_path, "Hello!", verdict_assigner=None)
        self.assertEqual(result["claims"], [])

    def test_no_relevant_evidence_is_passed_through_as_uncertain(self):
        assigner = StubAssigner()
        with patch("pipeline.retrieve_evidence", return_value=[
            {"claim": "The company has 900 employees.", "evidence": []}
        ]):
            result = verify_answer(
                self.reference_path,
                "The company has 900 employees.",
                verdict_assigner=assigner,
            )
        self.assertEqual(result["claims"][0]["verdict"], "Uncertain")
        self.assertIsNone(result["claims"][0]["confidence"])
        self.assertEqual(result["claims"][0]["evidence"], [])

    def test_multiple_claims_preserve_order(self):
        result = verify_answer(
            self.reference_path,
            "The company was founded in 2015. It is headquartered in Hyderabad.",
            verdict_assigner=StubAssigner(),
        )
        self.assertEqual(
            [item["claim"] for item in result["claims"]],
            ["The company was founded in 2015.", "It is headquartered in Hyderabad."],
        )

    def test_conflicting_evidence_is_returned_without_rewriting_verdict(self):
        expected = [{
            "claim": "The harbor is closed.",
            "verdict": "Uncertain",
            "confidence": None,
            "reason": "Retrieved passages conflict.",
            "conflicting_evidence": True,
            "evidence": [
                {"text": "The harbor is closed.", "retrieval_similarity": 0.8,
                 "rank": 1, "nli": {"entailment": 0.9, "contradiction": 0.03,
                                     "neutral": 0.07},
                 "predicted_relation": "entailment", "window_results": []},
                {"text": "The harbor is open.", "retrieval_similarity": 0.7,
                 "rank": 2, "nli": {"entailment": 0.02, "contradiction": 0.92,
                                     "neutral": 0.06},
                 "predicted_relation": "contradiction", "window_results": []},
            ],
        }]
        assigner = StubAssigner(results=expected)
        with patch("pipeline.extract_claims", return_value=["The harbor is closed."]):
            with patch("pipeline.retrieve_evidence", return_value=[{
                "claim": "The harbor is closed.",
                "evidence": [
                    {"text": "The harbor is closed.", "similarity": 0.8, "rank": 1},
                    {"text": "The harbor is open.", "similarity": 0.7, "rank": 2},
                ],
            }]):
                result = verify_answer(
                    self.reference_path, "The harbor is closed.", verdict_assigner=assigner
                )
        self.assertEqual(result["claims"], expected)
        self.assertTrue(result["claims"][0]["conflicting_evidence"])
        self.assertEqual(len(result["claims"][0]["evidence"]), 2)

    def test_custom_chunk_configuration_and_top_k_are_forwarded(self):
        with patch("pipeline.chunk_text", wraps=chunk_text) as chunker, patch(
            "pipeline.retrieve_evidence", wraps=retrieve_evidence
        ) as retriever:
            verify_answer(
                self.reference_path,
                "The company has 200 employees.",
                chunk_size=2,
                overlap=0,
                top_k=1,
                verdict_assigner=StubAssigner(),
            )
        chunker.assert_called_once()
        self.assertEqual(chunker.call_args.kwargs, {"chunk_size": 2, "overlap": 0})
        self.assertEqual(retriever.call_args.kwargs, {"top_k": 1})

    def test_injected_assigner_is_used(self):
        assigner = StubAssigner()
        verify_answer(self.reference_path, "The company has 200 employees.", verdict_assigner=assigner)
        self.assertIsNotNone(assigner.received)

    def test_raw_reference_text_uses_shared_pipeline_and_consistent_metadata(self):
        reference_text = "The café opened in 2018."
        answer = "The café opened in 2018."
        assigner = StubAssigner()
        result = verify_answer_text(reference_text, answer, verdict_assigner=assigner)

        self.assertEqual(
            result["reference_document"],
            {
                "source": "text",
                "path": None,
                "format": "text/plain",
                "size_bytes": len(reference_text.encode("utf-8")),
            },
        )
        self.assertEqual(result["claims"][0]["claim"], answer)
        self.assertEqual(result["claims"][0]["verdict"], "Supported")
        self.assertIsNotNone(assigner.received)

    def test_raw_reference_text_validates_inputs(self):
        for reference_text, answer, error in (
            ("", "A claim.", ValueError),
            ("A reference.", " ", ValueError),
            (None, "A claim.", TypeError),
        ):
            with self.subTest(reference_text=reference_text, answer=answer):
                with self.assertRaises(error):
                    verify_answer_text(reference_text, answer, verdict_assigner=StubAssigner())

    def test_missing_fact_detection_is_opt_in_and_reuses_injected_assigner(self):
        reference = (
            "Harborview Clinic is located at 18 Lake Road. "
            "Harborview Clinic has 18 examination rooms."
        )
        answer = "Harborview Clinic is located at 18 Lake Road."
        assigner = StubAssigner()

        disabled = verify_answer_text(reference, answer, verdict_assigner=assigner)
        enabled = verify_answer_text(
            reference,
            answer,
            verdict_assigner=assigner,
            detect_missing_facts=True,
        )

        self.assertNotIn("missing_fact_analysis", disabled)
        self.assertEqual(disabled["claims"], enabled["claims"])
        self.assertEqual(enabled["missing_fact_analysis"]["missing_facts"][0]["status"], "missing")
        self.assertEqual(enabled["reference_document"]["source"], "text")

    def test_missing_fact_detection_flag_must_be_boolean(self):
        for verify in (
            lambda value: verify_answer(self.reference_path, "A claim.", detect_missing_facts=value),
            lambda value: verify_answer_text("A reference.", "A claim.", detect_missing_facts=value),
        ):
            with self.assertRaisesRegex(TypeError, "must be a boolean"):
                verify("yes")

    def test_model_loading_errors_propagate(self):
        assigner = StubAssigner(error=ModelLoadError("model unavailable"))
        with self.assertRaisesRegex(ModelLoadError, "model unavailable"):
            verify_answer(
                self.reference_path,
                "The company has 200 employees.",
                verdict_assigner=assigner,
            )


if __name__ == "__main__":
    unittest.main()
