import unittest

from scipy.sparse import csr_matrix

from evidence_retriever import _claim_term_coverage, retrieve_evidence


class EvidenceRetrieverTests(unittest.TestCase):
    def test_basic_retrieval_returns_original_claim_and_chunk(self):
        claim = "The harbor is closed during winter."
        chunk = "During winter, the harbor is closed to ships."
        result = retrieve_evidence([claim], [chunk])
        self.assertEqual(result[0]["claim"], claim)
        self.assertEqual(result[0]["evidence"][0]["text"], chunk)
        self.assertEqual(result[0]["evidence"][0]["rank"], 1)

    def test_relevance_metadata_is_added_without_changing_retrieval_fields(self):
        claim = "The library is located in Fairhaven."
        chunk = "The library is located in Fairhaven."
        evidence = retrieve_evidence([claim], [chunk])[0]["evidence"][0]
        self.assertEqual(evidence["text"], chunk)
        self.assertEqual(evidence["nli_premise"], chunk)
        self.assertEqual(evidence["rank"], 1)
        self.assertGreater(evidence["similarity"], 0.0)
        self.assertEqual(evidence["claim_term_coverage"], 1.0)
        self.assertEqual(evidence["relevance_score"], 1.0)
        self.assertTrue(evidence["eligible"])
        self.assertEqual(evidence["relevance_status"], "relevant")

    def test_nli_premise_focuses_on_matching_relation_and_keeps_dependent_context(self):
        address_sentence = "Maple Grove Library is at 24 Cedar Avenue in Fairhaven."
        opening_sentence = "The library opened to the public in 2018."
        full_chunk = (
            f"{address_sentence} {opening_sentence} It offers free Wi-Fi."
        )
        address_result = retrieve_evidence(
            [address_sentence], [full_chunk]
        )[0]["evidence"][0]
        opening_result = retrieve_evidence(
            [opening_sentence], [full_chunk]
        )[0]["evidence"][0]

        self.assertEqual(address_result["text"], full_chunk)
        self.assertEqual(address_result["nli_premise"], address_sentence)
        self.assertEqual(opening_result["text"], full_chunk)
        self.assertEqual(opening_result["nli_premise"], opening_sentence)

        visitor_context = (
            "The Calder Park Community Center hosted the annual seed exchange on April 6. "
            "It welcomed 86 visitors that day. The greenhouse uses drip irrigation."
        )
        visitor_claim = "The Calder Park Community Center welcomed 86 visitors on April 6."
        visitor_result = retrieve_evidence(
            [visitor_claim], [visitor_context]
        )[0]["evidence"][0]
        self.assertEqual(visitor_result["text"], visitor_context)
        self.assertEqual(
            visitor_result["nli_premise"],
            "The Calder Park Community Center hosted the annual seed exchange on April 6. "
            "It welcomed 86 visitors that day.",
        )

    def test_relevance_score_is_max_of_similarity_and_term_coverage(self):
        claim = "mars moons"
        chunk = "Mars has two moons orbiting the planet beyond its dusty surface."
        evidence = retrieve_evidence([claim], [chunk])[0]["evidence"][0]
        self.assertGreater(evidence["claim_term_coverage"], evidence["similarity"])
        self.assertEqual(
            evidence["relevance_score"],
            max(evidence["similarity"], evidence["claim_term_coverage"]),
        )

    def test_threshold_is_diagnostic_and_does_not_control_eligibility(self):
        claim = "Riverside Library is located on Oak Street."
        passage = "Riverside Library is situated on Oak Street."
        results = retrieve_evidence(
            [claim], [passage, "A sign is located beside Pine Avenue."],
            top_k=2, relevance_threshold=1.0,
        )[0]["evidence"]
        evidence = next(item for item in results if item["text"] == passage)
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertTrue(evidence["eligible"])
        self.assertFalse(evidence["threshold_passed"])

    def test_same_entity_different_relation_is_irrelevant(self):
        claim = "Willow Creek Farm is located in Milltown."
        passage = (
            "The farm sells produce at the Saturday Milltown Market. "
            "Willow Creek Farm does not offer home delivery."
        )
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "irrelevant")
        self.assertFalse(evidence["eligible"])
        self.assertEqual(evidence["claim_relation"], "LOCATION")

    def test_clinic_capacity_does_not_match_operating_schedule(self):
        claim = "Harborview Clinic operates every day of the week."
        passage = (
            "Harborview Clinic is located at 18 Lake Road. "
            "The clinic opened in 2016. It has 18 examination rooms."
        )
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "irrelevant")
        self.assertFalse(evidence["eligible"])

    def test_same_relation_with_different_value_is_relevant(self):
        claim = "Harborview Clinic has 30 examination rooms."
        passage = "Harborview Clinic has 18 examination rooms."
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertTrue(evidence["eligible"])
        self.assertEqual(evidence["claim_relation"], "CAPACITY")

    def test_different_address_with_same_location_relation_is_relevant(self):
        claim = "Harborview Clinic is located at 81 Hill Road."
        passage = "Harborview Clinic is situated at 18 Lake Road."
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertEqual(evidence["claim_relation"], "LOCATION")
        self.assertEqual(evidence["passage_relation"], "LOCATION")

    def test_opening_date_aliases_are_recognized(self):
        claim = "Willow Creek Farm began operating in 2012."
        passage = "Willow Creek Farm started operations in 2010."
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertEqual(evidence["claim_relation"], "OPENING_DATE")

    def test_all_supported_relation_families_are_recognized(self):
        cases = [
            ("Riverside Library is located in Fairhaven.",
             "Riverside Library is situated in Fairhaven.", "LOCATION"),
            ("Harborview Clinic operates every day.",
             "Harborview Clinic is closed on Sundays.", "OPERATING_SCHEDULE"),
            ("Harborview Clinic has 30 examination rooms.",
             "Harborview Clinic has 18 examination rooms.", "CAPACITY"),
            ("Willow Creek Farm offers home delivery.",
             "Willow Creek Farm does not offer home delivery.", "DELIVERY"),
            ("Willow Creek Farm began operating in 2012.",
             "Willow Creek Farm started operations in 2010.", "OPENING_DATE"),
            ("Willow Creek Farm grows strawberries.",
             "Willow Creek Farm grows apples.", "OFFERINGS / PRODUCTS"),
        ]
        for claim, passage, family in cases:
            with self.subTest(family=family):
                evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
                self.assertEqual(evidence["relevance_status"], "relevant")
                self.assertEqual(evidence["claim_relation"], family)
                self.assertEqual(evidence["passage_relation"], family)

    def test_pronoun_is_resolved_from_antecedent_in_chunk(self):
        claim = "The Calder Park Community Center welcomed 86 visitors on April 6."
        passage = (
            "The Calder Park Community Center hosted the annual neighborhood seed exchange on April 6. "
            "It welcomed 86 visitors that day."
        )
        evidence = retrieve_evidence([claim], [passage])[0]["evidence"][0]
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertTrue(evidence["eligible"])

    def test_capacity_date_scope_distinguishes_same_date_from_another_date(self):
        passage = (
            "The Calder Park Community Center hosted the annual neighborhood seed exchange on April 6. "
            "It welcomed 86 visitors that day."
        )
        supported = retrieve_evidence(
            ["The Calder Park Community Center welcomed 86 visitors on April 6."],
            [passage],
        )[0]["evidence"][0]
        different_count = retrieve_evidence(
            ["The Calder Park Community Center welcomed 120 visitors on April 6."],
            [passage],
        )[0]["evidence"][0]
        different_date = retrieve_evidence(
            ["The Calder Park Community Center welcomed 86 visitors on April 7."],
            [passage],
        )[0]["evidence"][0]

        self.assertEqual(supported["relevance_status"], "relevant")
        self.assertTrue(supported["eligible"])
        self.assertEqual(different_count["relevance_status"], "relevant")
        self.assertTrue(different_count["eligible"])
        self.assertEqual(different_date["relevance_status"], "scope_mismatch")
        self.assertFalse(different_date["eligible"])
        self.assertIn("date differs", different_date["reason"])

    def test_unresolvable_that_day_does_not_infer_a_date(self):
        passage = (
            "The Calder Park Community Center hosted a neighborhood event last spring. "
            "It welcomed 86 visitors that day."
        )
        evidence = retrieve_evidence(
            ["The Calder Park Community Center welcomed 86 visitors on April 7."],
            [passage],
        )[0]["evidence"][0]

        self.assertEqual(evidence["relevance_status"], "unresolved")
        self.assertFalse(evidence["eligible"])
        self.assertIn("without guessing", evidence["reason"])

        missing_year = retrieve_evidence(
            ["The Calder Park Community Center welcomed 86 visitors on April 6, 2025."],
            [
                "The Calder Park Community Center hosted the seed exchange on April 6. "
                "It welcomed 86 visitors that day."
            ],
        )[0]["evidence"][0]
        self.assertEqual(missing_year["relevance_status"], "unresolved")
        self.assertFalse(missing_year["eligible"])
        self.assertIn("without guessing", missing_year["reason"])

    def test_unresolved_pronoun_and_unfamiliar_relation_are_not_eligible(self):
        unresolved_pronoun = retrieve_evidence(
            ["The Calder Park Community Center welcomed 86 visitors on April 6."],
            ["It welcomed 86 visitors that day."],
        )[0]["evidence"][0]
        unfamiliar_relation = retrieve_evidence(
            ["The Calder Park Community Center hosted a seed exchange."],
            ["The Calder Park Community Center hosted a seed exchange."],
        )[0]["evidence"][0]
        self.assertEqual(unresolved_pronoun["relevance_status"], "unresolved")
        self.assertFalse(unresolved_pronoun["eligible"])
        self.assertEqual(unfamiliar_relation["relevance_status"], "unresolved")
        self.assertFalse(unfamiliar_relation["eligible"])

    def test_term_coverage_handles_zero_denominator(self):
        empty_vector = csr_matrix((1, 3), dtype=float)
        self.assertEqual(_claim_term_coverage(empty_vector, empty_vector), 0.0)

    def test_unknown_claim_terms_return_no_evidence_without_crashing(self):
        result = retrieve_evidence(
            ["quasar widgets"],
            ["Rivers flow toward the sea."],
            relevance_threshold=0.5,
        )
        self.assertEqual(result[0]["evidence"], [])

    def test_invalid_relevance_threshold_values_are_rejected(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                retrieve_evidence(["claim"], ["claim text"], relevance_threshold=value)

    def test_correct_similarity_ranking_and_top_k(self):
        chunks = [
            "Cats eat fish and sleep often.",
            "Cats eat fish.",
            "The Pacific Ocean is very large.",
        ]
        result = retrieve_evidence(["Cats eat fish."], chunks, top_k=2)[0]
        evidence = result["evidence"]
        self.assertEqual(len(evidence), 2)
        self.assertEqual([item["rank"] for item in evidence], [1, 2])
        self.assertEqual(evidence[0]["text"], chunks[1])
        self.assertGreater(evidence[0]["similarity"], evidence[1]["similarity"])

    def test_multiple_claims_are_retrieved_independently(self):
        chunks = ["Mars has two moons.", "Honey is produced by bees."]
        results = retrieve_evidence(
            ["Mars has two moons.", "Bees produce honey."], chunks, top_k=1
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["evidence"][0]["text"], chunks[0])
        self.assertEqual(results[1]["evidence"][0]["text"], chunks[1])

    def test_no_matching_evidence_returns_empty_list(self):
        result = retrieve_evidence(
            ["Quantum widgets float."],
            ["Rivers flow toward the sea."],
        )
        self.assertEqual(result, [{"claim": "Quantum widgets float.", "evidence": []}])

    def test_empty_lists(self):
        self.assertEqual(retrieve_evidence([], ["A chunk."]), [])
        self.assertEqual(
            retrieve_evidence(["A claim."], []),
            [{"claim": "A claim.", "evidence": []}],
        )

    def test_whitespace_items_are_rejected(self):
        with self.assertRaisesRegex(ValueError, r"claims\[0\]"):
            retrieve_evidence(["  "], ["A chunk."])
        with self.assertRaisesRegex(ValueError, r"chunks\[0\]"):
            retrieve_evidence(["A claim."], ["\n"])

    def test_invalid_input_types_are_rejected(self):
        with self.assertRaises(TypeError):
            retrieve_evidence("claim", ["chunk"])
        with self.assertRaises(TypeError):
            retrieve_evidence([1], ["chunk"])
        with self.assertRaises(TypeError):
            retrieve_evidence(["claim"], [None])

    def test_invalid_top_k_values_are_rejected(self):
        for value in (0, -1, 1.5, "2", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                retrieve_evidence(["claim"], ["chunk"], top_k=value)

    def test_similarity_scores_are_between_zero_and_one(self):
        result = retrieve_evidence(
            ["The red fox runs quickly."],
            ["The red fox runs quickly.", "The fox is red."],
        )
        scores = [item["similarity"] for item in result[0]["evidence"]]
        self.assertTrue(scores)
        self.assertTrue(all(0.0 < score <= 1.0 for score in scores))

    def test_evidence_always_comes_from_original_chunks(self):
        chunks = ["A bronze bell rings.", "A silver bell shines." ]
        result = retrieve_evidence(["The bell rings."], chunks)
        self.assertTrue(result[0]["evidence"])
        self.assertTrue(all(item["text"] in chunks for item in result[0]["evidence"]))

    def test_punctuation_only_chunks_do_not_crash(self):
        self.assertEqual(
            retrieve_evidence(["A claim."], ["!!!", "..."]),
            [{"claim": "A claim.", "evidence": []}],
        )


if __name__ == "__main__":
    unittest.main()
