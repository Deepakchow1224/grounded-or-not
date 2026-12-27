"""Optional smoke test for the pretrained NLI model."""

import os
import unittest

from verdict_assigner import VerdictAssigner


@unittest.skipUnless(
    os.environ.get("RUN_NLI_SMOKE_TEST") == "1",
    "set RUN_NLI_SMOKE_TEST=1 to test the real NLI checkpoint (downloads if needed)",
)
class RealModelSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The instance is shared so the real checkpoint loads only once.
        cls.assigner = VerdictAssigner()

    def _check_scenario(self, name, premise, claim, expected_verdict):
        result = self.assigner.assign([{
            "claim": claim,
            "evidence": [{"text": premise, "similarity": 0.5, "rank": 1}],
        }])[0]
        print(
            f"{name}: expected={expected_verdict}, actual={result['verdict']}, "
            f"confidence={result['confidence']}, "
            f"NLI={result['evidence'][0]['nli']}"
        )
        self.assertEqual(result["verdict"], expected_verdict)
        return result

    def test_real_model_scores_a_premise_hypothesis_pair(self):
        result = self.assigner.assign([{
            "claim": "The harbor is closed.",
            "evidence": [{"text": "The harbor is closed to ships during the winter.",
                          "similarity": 0.5, "rank": 1}],
        }])[0]
        self.assertIn(result["verdict"], {"Supported", "Not Supported", "Uncertain"})
        self.assertAlmostEqual(sum(result["evidence"][0]["nli"].values()), 1.0, places=4)

    def test_supported_company_founding_claim(self):
        self._check_scenario(
            "Supported",
            "The company was founded in 2015.",
            "The company started in 2015.",
            "Supported",
        )

    def test_not_supported_employee_count_claim(self):
        self._check_scenario(
            "Not Supported",
            "The company has 200 employees.",
            "The company has 500 employees.",
            "Not Supported",
        )

    def test_uncertain_headquarters_and_employee_claim(self):
        self._check_scenario(
            "Uncertain",
            "The company is headquartered in Hyderabad.",
            "The company has 200 employees.",
            "Uncertain",
        )


if __name__ == "__main__":
    unittest.main()
