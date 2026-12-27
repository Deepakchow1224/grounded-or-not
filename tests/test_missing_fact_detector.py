import os
from pathlib import Path
import unittest

from missing_fact_detector import detect_missing_facts
from verdict_assigner import VerdictAssigner


class FixedVerdictAssigner:
    """Offline stand-in for only the NLI component; retrieval stays real."""

    def __init__(self, verdicts=None):
        self.verdicts = verdicts or {}
        self.received = []

    def assign(self, retrieval_results):
        self.received.extend(retrieval_results)
        output = []
        for result in retrieval_results:
            verdict = self.verdicts.get(result["claim"], "Supported")
            output.append({
                "claim": result["claim"],
                "verdict": verdict,
                "confidence": 0.95,
                "reason": f"Test NLI outcome: {verdict}.",
                "conflicting_evidence": False,
                "evidence": [
                    {
                        "text": item["text"],
                        "nli_premise": item["nli_premise"],
                        "nli_premises": item["nli_premises"],
                        "retrieval_similarity": item["similarity"],
                        "rank": item["rank"],
                        "relevance_status": item["relevance_status"],
                        "eligible": item["eligible"],
                        "relevance_reason": item["reason"],
                        "nli": {
                            "entailment": 0.95 if verdict == "Supported" else 0.01,
                            "contradiction": 0.95 if verdict == "Not Supported" else 0.01,
                            "neutral": 0.98 if verdict == "Uncertain" else 0.04,
                        },
                        "predicted_relation": {
                            "Supported": "entailment",
                            "Not Supported": "contradiction",
                            "Uncertain": "neutral",
                        }[verdict],
                        "window_results": [],
                    }
                    for item in result["evidence"]
                ],
            })
        return output


class MissingFactDetectorTests(unittest.TestCase):
    def setUp(self):
        self.reference = (
            "Harborview Clinic is located at 18 Lake Road. "
            "The clinic opened in 2016. It has 18 examination rooms. "
            "Harborview Clinic operates Monday through Friday. "
            "The clinic is closed on weekends. "
            "Northside Library closes at 8 p.m. on Thursdays."
        )
        self.partial_answer = (
            "Harborview Clinic is located at 18 Lake Road. "
            "The clinic opened in 2016."
        )

    def test_genuinely_missing_facts_have_reference_evidence_and_subject_scope(self):
        analysis = detect_missing_facts(
            self.reference,
            self.partial_answer,
            verdict_assigner=FixedVerdictAssigner(),
        )
        missing = analysis["missing_facts"]
        missing_claims = [item["reference_fact"] for item in missing]

        self.assertEqual(
            missing_claims,
            [
                "It has 18 examination rooms.",
                "Harborview Clinic operates Monday through Friday.",
                "The clinic is closed on weekends.",
            ],
        )
        self.assertTrue(all(item["status"] == "missing" for item in missing))
        self.assertTrue(all(item["reference_evidence"] for item in missing))
        self.assertTrue(all(item["answer_evidence"] for item in missing))
        self.assertFalse(any("Northside Library" in item["reference_fact"] for item in analysis["facts"]))

    def test_exact_and_paraphrased_facts_are_covered(self):
        reference = (
            "Harborview Clinic opened in 2016. "
            "Harborview Clinic has 18 examination rooms."
        )
        answer = (
            "Harborview Clinic began operating in 2016. "
            "The clinic contains 18 examination rooms."
        )
        analysis = detect_missing_facts(
            reference,
            answer,
            verdict_assigner=FixedVerdictAssigner(),
        )
        self.assertEqual([item["status"] for item in analysis["facts"]], ["covered", "covered"])
        self.assertEqual(analysis["missing_facts"], [])
        self.assertTrue(all(item["answer_evidence"] for item in analysis["facts"]))

    def test_conflicting_value_is_contradicted_not_missing(self):
        reference_fact = "Harborview Clinic has 18 examination rooms."
        analysis = detect_missing_facts(
            reference_fact,
            "Harborview Clinic has 30 examination rooms.",
            verdict_assigner=FixedVerdictAssigner({
                "Harborview Clinic has 30 examination rooms.": "Not Supported"
            }),
        )
        self.assertEqual(analysis["facts"][0]["status"], "contradicted")
        self.assertEqual(analysis["missing_facts"], [])
        self.assertTrue(analysis["facts"][0]["answer_evidence"])

    def test_neutral_nli_comparison_is_uncertain(self):
        reference_fact = "Harborview Clinic has 18 examination rooms."
        analysis = detect_missing_facts(
            reference_fact,
            "Harborview Clinic has several examination rooms.",
            verdict_assigner=FixedVerdictAssigner({
                "Harborview Clinic has several examination rooms.": "Uncertain"
            }),
        )
        self.assertEqual(analysis["facts"][0]["status"], "uncertain")
        self.assertEqual(analysis["missing_facts"], [])

    def test_unresolved_relation_comparison_is_uncertain_not_missing(self):
        reference_fact = "Harborview Clinic has 18 examination rooms."
        analysis = detect_missing_facts(
            reference_fact,
            "Harborview Clinic holds 18 examination rooms.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        self.assertEqual(analysis["facts"][0]["status"], "uncertain")
        self.assertEqual(analysis["missing_facts"], [])

    def test_no_retrieved_answer_evidence_is_uncertain_not_missing(self):
        analysis = detect_missing_facts(
            "Harborview Clinic has 18 examination rooms.",
            "A distant mountain contains blue quartz.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        self.assertEqual(analysis["facts"][0]["status"], "uncertain")
        self.assertEqual(analysis["missing_facts"], [])

    def test_pronoun_and_that_day_reference_context_is_preserved(self):
        reference = (
            "The Calder Park Community Center hosted the seed exchange on April 6. "
            "It welcomed 86 visitors that day."
        )
        analysis = detect_missing_facts(
            reference,
            "The Calder Park Community Center is located in Fairhaven.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        visitor = next(
            item for item in analysis["facts"]
            if item["reference_fact"] == "It welcomed 86 visitors that day."
        )
        self.assertEqual(visitor["status"], "missing")
        self.assertEqual(
            visitor["focused_reference_premises"],
            ["Calder Park Community Center welcomed 86 visitors on April 6."],
        )
        self.assertIn("April 6", visitor["focused_reference_premises"][0])
        self.assertIn("It welcomed 86 visitors that day.", visitor["reference_evidence"][0]["text"])

    def test_harborview_five_expected_fact_outcomes_offline(self):
        analysis = detect_missing_facts(
            self.reference,
            self.partial_answer,
            verdict_assigner=FixedVerdictAssigner(),
        )
        expected = {
            "Harborview Clinic is located at 18 Lake Road.": "covered",
            "The clinic opened in 2016.": "covered",
            "It has 18 examination rooms.": "missing",
            "Harborview Clinic operates Monday through Friday.": "missing",
            "The clinic is closed on weekends.": "missing",
        }
        actual = {item["reference_fact"]: item["status"] for item in analysis["facts"]}
        self.assertEqual(actual, expected)

    def test_unresolved_answer_pronoun_remains_uncertain_without_antecedent(self):
        analysis = detect_missing_facts(
            "Harborview Clinic opened in 2016.",
            "It opened in 2016.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        self.assertEqual(analysis["facts"][0]["status"], "uncertain")
        self.assertEqual(
            analysis["facts"][0]["answer_evidence"][0]["comparison_claim"],
            "It opened in 2016.",
        )

    def test_unrelated_unresolved_answer_claim_does_not_suppress_missing_fact(self):
        analysis = detect_missing_facts(
            "Harborview Clinic is located at 18 Lake Road. "
            "Harborview Clinic has 18 examination rooms.",
            "Harborview Clinic is located at 18 Lake Road. It may rain on Tuesday.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        room = next(item for item in analysis["facts"] if "examination rooms" in item["reference_fact"])
        self.assertEqual(room["status"], "missing")

    def test_answer_claim_text_is_preserved_alongside_normalized_comparison(self):
        assigner = FixedVerdictAssigner()
        analysis = detect_missing_facts(
            "Harborview Clinic opened in 2016.",
            "Harborview Clinic is located at 18 Lake Road. It opened in 2016.",
            verdict_assigner=assigner,
        )
        finding = analysis["facts"][0]
        self.assertEqual(finding["status"], "covered")
        match = next(item for item in finding["answer_evidence"] if item["eligible"])
        self.assertEqual(match["answer_text"], "It opened in 2016.")
        self.assertEqual(match["comparison_claim"], "Harborview Clinic opened in 2016.")
        scored_result = next(
            item for item in assigner.received
            if item["claim"] == "Harborview Clinic opened in 2016."
        )
        self.assertEqual(scored_result["claim"], "Harborview Clinic opened in 2016.")
        self.assertEqual(
            scored_result["evidence"][0]["text"],
            "Harborview Clinic opened in 2016.",
        )

    def test_unsupported_relation_wording_is_uncertain(self):
        reference_fact = "Harborview Clinic has 18 examination rooms."
        analysis = detect_missing_facts(
            reference_fact,
            "Harborview Clinic holds 18 examination rooms.",
            verdict_assigner=FixedVerdictAssigner(),
        )
        self.assertEqual(analysis["facts"][0]["status"], "uncertain")

    def test_invalid_top_k_is_rejected_even_when_no_fact_is_found(self):
        for top_k in (0, -1, True, 1.5):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                detect_missing_facts(
                    "A quiet, uneventful afternoon.",
                    "The sky looked blue.",
                    top_k=top_k,
                    verdict_assigner=FixedVerdictAssigner(),
                )

    def test_empty_and_invalid_answers_are_rejected(self):
        for answer, error in (("", ValueError), (" \n", ValueError), (None, TypeError)):
            with self.subTest(answer=answer), self.assertRaises(error):
                detect_missing_facts(self.reference, answer, verdict_assigner=FixedVerdictAssigner())


@unittest.skipUnless(
    os.environ.get("RUN_NLI_MISSING_FACT_TESTS") == "1",
    "set RUN_NLI_MISSING_FACT_TESTS=1 to run real-model missing-fact comparisons",
)
class RealModelMissingFactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assigner = VerdictAssigner()
        project_root = Path(__file__).resolve().parents[1]
        cls.reference = (project_root / "examples" / "harborview_clinic.txt").read_text(
            encoding="utf-8"
        )

    def test_exact_room_fact_is_covered_by_real_nli(self):
        analysis = detect_missing_facts(
            self.reference,
            "Harborview Clinic has 18 examination rooms.",
            verdict_assigner=self.assigner,
        )
        room_fact = next(
            item for item in analysis["facts"]
            if "18 examination rooms" in item["reference_fact"]
        )
        self.assertEqual(room_fact["status"], "covered")

    def test_harborview_partial_answer_has_all_expected_statuses(self):
        result = detect_missing_facts(
            self.reference,
            "Harborview Clinic is located at 18 Lake Road. It opened in 2016.",
            verdict_assigner=self.assigner,
        )
        expected = {
            "Harborview Clinic is located at 18 Lake Road in Brookdale.": "covered",
            "The clinic opened in 2016.": "covered",
            "It has 18 examination rooms.": "missing",
            "Harborview Clinic operates Monday through Friday.": "missing",
            "The clinic is closed on Saturdays and Sundays.": "missing",
        }
        self.assertEqual(
            {item["reference_fact"]: item["status"] for item in result["facts"]},
            expected,
        )

    def test_conflicting_room_count_is_contradicted_by_real_nli(self):
        analysis = detect_missing_facts(
            self.reference,
            "Harborview Clinic has 30 examination rooms.",
            verdict_assigner=self.assigner,
        )
        room_fact = next(
            item for item in analysis["facts"]
            if "18 examination rooms" in item["reference_fact"]
        )
        self.assertEqual(room_fact["status"], "contradicted")

if __name__ == "__main__":
    unittest.main()
