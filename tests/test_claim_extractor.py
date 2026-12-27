import unittest

from claim_extractor import extract_claims


class ClaimExtractorTests(unittest.TestCase):
    def test_extracts_single_and_multiple_sentences(self):
        self.assertEqual(
            extract_claims("Earth orbits the Sun. Water freezes at 0°C!"),
            ["Earth orbits the Sun.", "Water freezes at 0°C!"],
        )

    def test_reuses_input_validation(self):
        for answer in ("", " \n\t"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                extract_claims(answer)
        with self.assertRaises(TypeError):
            extract_claims(None)

    def test_filters_obvious_greetings_and_closings(self):
        self.assertEqual(
            extract_claims("Hello there! The Earth has one moon. Thanks for reading."),
            ["The Earth has one moon."],
        )

    def test_filters_questions_and_direct_commands(self):
        self.assertEqual(
            extract_claims("Is the sky blue? Please check the report. The report is dated 2024."),
            ["The report is dated 2024."],
        )

    def test_keeps_predictions_uncertainty_and_belief_claims(self):
        answer = (
            "It will probably rain tomorrow. The treatment may reduce symptoms. "
            "I believe the estimate is too low."
        )
        self.assertEqual(
            extract_claims(answer),
            [
                "It will probably rain tomorrow.",
                "The treatment may reduce symptoms.",
                "I believe the estimate is too low.",
            ],
        )

    def test_splits_independent_subject_predicate_clauses(self):
        self.assertEqual(
            extract_claims("The city opened a library, and the county funded it."),
            ["The city opened a library", "the county funded it."],
        )
        self.assertEqual(
            extract_claims("The trial was small, but the results were significant."),
            ["The trial was small", "the results were significant."],
        )

    def test_does_not_split_shared_subject_or_ambiguous_clauses(self):
        self.assertEqual(
            extract_claims("The device is small and portable."),
            ["The device is small and portable."],
        )
        self.assertEqual(
            extract_claims("The committee discussed the proposal and the budget."),
            ["The committee discussed the proposal and the budget."],
        )
        self.assertEqual(
            extract_claims("The policy changed while working through the review."),
            ["The policy changed while working through the review."],
        )

    def test_preserves_abbreviations_initials_decimals_and_punctuation(self):
        self.assertEqual(
            extract_claims("Dr. A. Rao measured 3.14 units. It was accurate."),
            ["Dr. A. Rao measured 3.14 units.", "It was accurate."],
        )

    def test_line_breaks_separate_claims_and_original_claim_text_is_preserved(self):
        self.assertEqual(
            extract_claims("  The result may be useful.  \nThe sample was small! "),
            ["The result may be useful.", "The sample was small!"],
        )


if __name__ == "__main__":
    unittest.main()
