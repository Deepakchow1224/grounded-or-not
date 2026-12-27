import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evidence_retriever import retrieve_evidence
from verdict_assigner import ModelLoadError, VerdictAssigner, VerdictAssignerError


class FakeTokenizer:
    model_max_length = 64

    def __init__(self):
        self.pairs = []

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(token_ids)

    def num_special_tokens_to_add(self, pair=True):
        return 3

    def __call__(self, premise, hypothesis, **kwargs):
        self.pairs.append((premise, hypothesis, kwargs))
        return {"premise": premise, "hypothesis": hypothesis}


class FakeModel:
    def __init__(self, logits=None, id2label=None, label2id=None):
        self.logits = logits or [8.0, 0.0, 0.0]
        self.calls = []
        self.config = SimpleNamespace(
            id2label=id2label or {0: "contradiction", 1: "entailment", 2: "neutral"},
            label2id=label2id or {"contradiction": 0, "entailment": 1, "neutral": 2},
            max_position_embeddings=64,
        )

    def __call__(self, **encoded):
        self.calls.append(encoded)
        logits = self.logits(**encoded) if callable(self.logits) else self.logits
        return SimpleNamespace(logits=[logits])


def retrieval(claim="The harbor is closed.", evidence=None):
    return [{
        "claim": claim,
        "evidence": evidence if evidence is not None else [
            {"text": "The harbor is closed.", "similarity": 0.4, "rank": 1}
        ],
    }]


def fake_assigner(logits=None, id2label=None, label2id=None):
    assigner = VerdictAssigner()
    assigner._tokenizer = FakeTokenizer()
    assigner._model = FakeModel(logits, id2label, label2id)
    assigner._label_by_id = assigner._read_label_mapping(assigner._model.config)
    assigner._max_length = 64
    return assigner


def assigner_for_premise_logits(logits_by_premise):
    assigner = fake_assigner()
    assigner._model.logits = lambda **encoded: logits_by_premise[encoded["premise"]]
    return assigner


def relevance_evidence(text, rank, eligible, similarity=0.5, coverage=0.5):
    return {
        "text": text,
        "similarity": similarity,
        "rank": rank,
        "claim_term_coverage": coverage,
        "relevance_score": max(similarity, coverage),
        "eligible": eligible,
        "relevance_status": "relevant" if eligible else "irrelevant",
        "claim_relation": "OPERATING_SCHEDULE",
        "passage_relation": "OPERATING_SCHEDULE" if eligible else "different relation",
        "reason": "Test relevance decision.",
    }


class VerdictAssignerTests(unittest.TestCase):
    def test_multiple_relevant_statements_in_one_passage_are_scored_separately(self):
        claim = "Harborview Clinic operates every day of the week."
        passage = (
            "Harborview Clinic operates Monday through Friday. "
            "The clinic is closed on Saturdays and Sundays."
        )
        retrieval_result = retrieve_evidence([claim], [passage])
        evidence = retrieval_result[0]["evidence"][0]
        premises = evidence["nli_premises"]
        self.assertEqual(
            premises,
            [
                "Harborview Clinic operates Monday through Friday.",
                "The clinic is closed on Saturdays and Sundays.",
            ],
        )
        assigner = assigner_for_premise_logits({
            premises[0]: [0.0, 0.4, 0.0],
            premises[1]: [8.0, 0.0, 0.0],
        })
        result = assigner.assign(retrieval_result)[0]

        self.assertEqual(result["verdict"], "Not Supported")
        self.assertEqual(result["evidence"][0]["text"], passage)
        self.assertEqual(result["evidence"][0]["nli_premises"], premises)
        self.assertEqual(
            [window["premise"] for window in result["evidence"][0]["window_results"]],
            premises,
        )
        self.assertEqual(len(assigner._tokenizer.pairs), 2)

    def test_conflicting_relevant_statements_in_one_passage_remain_conflicting(self):
        claim = "Harborview Clinic operates every day of the week."
        passage = (
            "Harborview Clinic operates Monday through Friday. "
            "The clinic is closed on Saturdays and Sundays."
        )
        retrieval_result = retrieve_evidence([claim], [passage])
        premises = retrieval_result[0]["evidence"][0]["nli_premises"]
        assigner = assigner_for_premise_logits({
            premises[0]: [0.0, 8.0, 0.0],
            premises[1]: [8.0, 0.0, 0.0],
        })
        result = assigner.assign(retrieval_result)[0]

        self.assertEqual(result["verdict"], "Uncertain")
        self.assertTrue(result["conflicting_evidence"])
        self.assertEqual(len(result["evidence"][0]["window_results"]), 2)

    def test_focused_nli_premises_preserve_verdicts_and_original_evidence(self):
        address = "Maple Grove Library is at 24 Cedar Avenue in Fairhaven."
        opening = "The library opened to the public in 2018."
        maple_chunk = f"{address} {opening} It offers free Wi-Fi."
        address_claim = address
        opening_claim = opening
        wrong_address_claim = "Maple Grove Library is at 99 Oak Avenue in Fairhaven."

        visitor_chunk = (
            "The Calder Park Community Center hosted the annual seed exchange on April 6. "
            "It welcomed 86 visitors that day. The greenhouse uses drip irrigation."
        )
        visitor_focus = (
            "The Calder Park Community Center hosted the annual seed exchange on April 6. "
            "It welcomed 86 visitors that day."
        )
        visitor_supported_claim = "The Calder Park Community Center welcomed 86 visitors on April 6."
        visitor_wrong_count_claim = "The Calder Park Community Center welcomed 120 visitors on April 6."

        cases = (
            (address_claim, maple_chunk, address, [0.0, 8.0, 0.0], "Supported"),
            (opening_claim, maple_chunk, opening, [0.0, 8.0, 0.0], "Supported"),
            (wrong_address_claim, maple_chunk, address, [8.0, 0.0, 0.0], "Not Supported"),
            (visitor_wrong_count_claim, visitor_chunk, visitor_focus, [8.0, 0.0, 0.0], "Not Supported"),
            (visitor_supported_claim, visitor_chunk, visitor_focus, [0.0, 8.0, 0.0], "Supported"),
        )

        for claim, full_text, focused_premise, logits, expected in cases:
            with self.subTest(claim=claim):
                retrieval_result = retrieve_evidence([claim], [full_text])
                self.assertEqual(retrieval_result[0]["evidence"][0]["text"], full_text)
                self.assertEqual(
                    retrieval_result[0]["evidence"][0]["nli_premise"], focused_premise
                )
                assigner = assigner_for_premise_logits({focused_premise: logits})
                result = assigner.assign(retrieval_result)[0]
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["evidence"][0]["text"], full_text)
                self.assertEqual(result["evidence"][0]["nli_premise"], focused_premise)
                self.assertEqual(assigner._tokenizer.pairs[0][0], focused_premise)
                self.assertEqual(assigner._tokenizer.pairs[0][1], claim)
                self.assertEqual(result["evidence"][0]["window_results"][0]["premise"], focused_premise)

        unsupported_claim = "Maple Grove Library charges admission."
        unsupported_retrieval = retrieve_evidence([unsupported_claim], [maple_chunk])
        unsupported_evidence = unsupported_retrieval[0]["evidence"][0]
        self.assertFalse(unsupported_evidence["eligible"])
        self.assertEqual(unsupported_evidence["nli_premise"], maple_chunk)
        uncertain_assigner = assigner_for_premise_logits({maple_chunk: [8.0, 0.0, 0.0]})
        uncertain = uncertain_assigner.assign(unsupported_retrieval)[0]
        self.assertEqual(uncertain["verdict"], "Uncertain")
        self.assertEqual(uncertain["evidence"][0]["text"], maple_chunk)
        self.assertEqual(uncertain["evidence"][0]["nli_premise"], maple_chunk)

    def test_calder_park_temporal_scope_verdict_regressions(self):
        passage = (
            "The Calder Park Community Center hosted the annual neighborhood seed exchange on April 6. "
            "It welcomed 86 visitors that day."
        )
        cases = (
            (
                "The Calder Park Community Center welcomed 86 visitors on April 6.",
                [0.0, 8.0, 0.0],
                "Supported",
                "relevant",
            ),
            (
                "The Calder Park Community Center welcomed 120 visitors on April 6.",
                [8.0, 0.0, 0.0],
                "Not Supported",
                "relevant",
            ),
            (
                "The Calder Park Community Center welcomed 86 visitors on April 7.",
                [8.0, 0.0, 0.0],
                "Uncertain",
                "scope_mismatch",
            ),
        )

        for claim, logits, expected_verdict, expected_status in cases:
            with self.subTest(claim=claim):
                retrieved = retrieve_evidence([claim], [passage])
                result = fake_assigner(logits).assign(retrieved)[0]
                self.assertEqual(result["verdict"], expected_verdict)
                self.assertEqual(result["evidence"][0]["relevance_status"], expected_status)
                self.assertEqual(result["evidence"][0]["text"], passage)
                self.assertIsNotNone(result["evidence"][0]["predicted_relation"])
                if expected_status == "scope_mismatch":
                    self.assertFalse(result["evidence"][0]["eligible"])
                    self.assertGreater(result["evidence"][0]["nli"]["contradiction"], 0.99)

    def test_correct_premise_and_hypothesis_order(self):
        assigner = fake_assigner()
        result = assigner.assign(retrieval("The harbor is closed.", [
            {"text": "The harbor closes in winter.", "similarity": 0.9, "rank": 1}
        ]))[0]
        self.assertEqual(
            assigner._tokenizer.pairs[0][:2],
            ("The harbor closes in winter.", "The harbor is closed."),
        )
        self.assertEqual(result["evidence"][0]["nli_premise"], "The harbor closes in winter.")

    def test_label_mapping_is_read_from_configuration(self):
        mapping = VerdictAssigner._read_label_mapping(FakeModel().config)
        self.assertEqual(mapping, {0: "contradiction", 1: "entailment", 2: "neutral"})

    def test_shuffled_model_label_indexes_are_respected(self):
        assigner = fake_assigner(
            logits=[0.0, 0.0, 8.0],
            id2label={0: "neutral", 1: "contradiction", 2: "entailment"},
            label2id={"neutral": 0, "contradiction": 1, "entailment": 2},
        )
        self.assertEqual(assigner.assign(retrieval())[0]["verdict"], "Supported")

    def test_entailment_contradiction_and_neutral_mapping(self):
        self.assertEqual(fake_assigner([8.0, 0.0, 0.0]).assign(retrieval())[0]["verdict"], "Not Supported")
        self.assertEqual(fake_assigner([0.0, 8.0, 0.0]).assign(retrieval())[0]["verdict"], "Supported")
        neutral = fake_assigner([0.0, 0.0, 8.0]).assign(retrieval())[0]
        self.assertEqual(neutral["verdict"], "Uncertain")
        self.assertIn("neutral", neutral["reason"].lower())

    def test_missing_evidence_returns_uncertain_without_loading(self):
        assigner = VerdictAssigner()
        with patch.object(assigner, "_load_model", side_effect=AssertionError("must stay lazy")):
            result = assigner.assign(retrieval(evidence=[]))[0]
        self.assertEqual(result["verdict"], "Uncertain")
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["evidence"], [])

    def test_multiple_supporting_passages(self):
        assigner = fake_assigner([0.0, 8.0, 0.0])
        result = assigner.assign(retrieval(evidence=[
            {"text": "The harbor is closed.", "similarity": 0.4, "rank": 1},
            {"text": "Ships cannot enter the harbor.", "similarity": 0.3, "rank": 2},
        ]))[0]
        self.assertEqual(result["verdict"], "Supported")
        self.assertEqual(len(result["evidence"]), 2)

    def test_multiple_contradictory_passages(self):
        assigner = fake_assigner([8.0, 0.0, 0.0])
        result = assigner.assign(retrieval(evidence=[
            {"text": "The harbor is open.", "similarity": 0.4, "rank": 1},
            {"text": "Ships may enter the harbor.", "similarity": 0.2, "rank": 2},
        ]))[0]
        self.assertEqual(result["verdict"], "Not Supported")

    def test_supporting_and_contradictory_passages_are_conflicting(self):
        assigner = fake_assigner()
        outputs = iter(([0.0, 8.0, 0.0], [8.0, 0.0, 0.0]))
        assigner._model.logits = lambda **kwargs: next(outputs)
        result = assigner.assign(retrieval(evidence=[
            relevance_evidence("The harbor is closed.", 1, True),
            relevance_evidence("The harbor is open.", 2, True),
        ]))[0]
        self.assertEqual(result["verdict"], "Uncertain")
        self.assertTrue(result["conflicting_evidence"])

    def test_eligible_passage_with_neutral_nli_remains_uncertain(self):
        text = "The harbor closes during winter."
        result = fake_assigner([0.0, 0.0, 8.0]).assign(retrieval(evidence=[
            relevance_evidence(text, 1, True),
        ]))[0]
        self.assertEqual(result["verdict"], "Uncertain")
        self.assertEqual(result["evidence"][0]["relevance_status"], "relevant")
        self.assertEqual(result["evidence"][0]["predicted_relation"], "neutral")

    def test_relation_metadata_is_preserved_in_assigner_output(self):
        item = relevance_evidence("Harborview Clinic is closed on Sundays.", 2, True)
        item["claim_relation"] = "OPERATING_SCHEDULE"
        item["passage_relation"] = "OPERATING_SCHEDULE"
        result = fake_assigner([0.0, 8.0, 0.0]).assign(retrieval(evidence=[item]))[0]
        evidence = result["evidence"][0]
        self.assertEqual(evidence["claim_term_coverage"], item["claim_term_coverage"])
        self.assertEqual(evidence["relevance_score"], item["relevance_score"])
        self.assertEqual(evidence["relevance_status"], "relevant")
        self.assertEqual(evidence["claim_relation"], "OPERATING_SCHEDULE")
        self.assertEqual(evidence["passage_relation"], "OPERATING_SCHEDULE")
        self.assertEqual(evidence["relevance_reason"], item["reason"])

    def test_relevant_support_plus_irrelevant_decisive_contradiction(self):
        supporting = "The harbor remains closed through winter."
        irrelevant = "Unrelated passage about a different building."
        assigner = assigner_for_premise_logits({
            supporting: [0.0, 8.0, 0.0],
            irrelevant: [8.0, 0.0, 0.0],
        })
        result = assigner.assign(retrieval(evidence=[
            relevance_evidence(supporting, 1, True, similarity=0.8, coverage=0.9),
            relevance_evidence(irrelevant, 2, False, similarity=0.05, coverage=0.0),
        ]))[0]

        self.assertEqual(result["verdict"], "Supported")
        self.assertFalse(result["conflicting_evidence"])
        self.assertEqual(len(result["evidence"]), 2)
        self.assertFalse(result["evidence"][1]["eligible"])
        self.assertEqual(result["evidence"][1]["text"], irrelevant)
        self.assertGreater(result["evidence"][1]["nli"]["contradiction"], 0.99)

    def test_genuine_relevant_conflict(self):
        supporting = "The harbor remains closed through winter."
        contradicting = "The harbor is open throughout winter."
        assigner = assigner_for_premise_logits({
            supporting: [0.0, 8.0, 0.0],
            contradicting: [8.0, 0.0, 0.0],
        })
        result = assigner.assign(retrieval(evidence=[
            relevance_evidence(supporting, 1, True),
            relevance_evidence(contradicting, 2, True),
        ]))[0]

        self.assertEqual(result["verdict"], "Uncertain")
        self.assertTrue(result["conflicting_evidence"])

    def test_relevant_contradiction_only(self):
        contradicting = "The harbor is open throughout winter."
        assigner = assigner_for_premise_logits({contradicting: [8.0, 0.0, 0.0]})
        result = assigner.assign(retrieval(evidence=[
            relevance_evidence(contradicting, 1, True),
        ]))[0]

        self.assertEqual(result["verdict"], "Not Supported")
        self.assertFalse(result["conflicting_evidence"])

    def test_irrelevant_contradiction_only_returns_uncertain_with_evidence(self):
        irrelevant = "Unrelated passage about a different building."
        assigner = assigner_for_premise_logits({irrelevant: [8.0, 0.0, 0.0]})
        result = assigner.assign(retrieval(evidence=[
            relevance_evidence(irrelevant, 1, False, similarity=0.04, coverage=0.0),
        ]))[0]

        self.assertEqual(result["verdict"], "Uncertain")
        self.assertIsNone(result["confidence"])
        self.assertFalse(result["conflicting_evidence"])
        self.assertEqual(result["evidence"][0]["text"], irrelevant)
        self.assertGreater(result["evidence"][0]["nli"]["contradiction"], 0.99)

    def test_relevant_evidence_at_rank_two_or_three_contributes(self):
        irrelevant_one = "Distractor passage one."
        irrelevant_two = "Distractor passage two."
        supporting = "Evidence supporting the claim."

        for relevant_rank in (2, 3):
            evidence = [
                relevance_evidence(irrelevant_one, 1, False, similarity=0.1, coverage=0.0),
            ]
            logits = {irrelevant_one: [8.0, 0.0, 0.0]}
            if relevant_rank == 3:
                evidence.append(
                    relevance_evidence(irrelevant_two, 2, False, similarity=0.08, coverage=0.0)
                )
                logits[irrelevant_two] = [8.0, 0.0, 0.0]
            evidence.append(relevance_evidence(supporting, relevant_rank, True))
            logits[supporting] = [0.0, 8.0, 0.0]

            with self.subTest(relevant_rank=relevant_rank):
                result = assigner_for_premise_logits(logits).assign(
                    retrieval(evidence=evidence)
                )[0]
                self.assertEqual(result["verdict"], "Supported")
                self.assertEqual(len(result["evidence"]), relevant_rank)
                self.assertEqual(result["evidence"][relevant_rank - 1]["rank"], relevant_rank)

    def test_low_similarity_with_sufficient_term_coverage_can_contribute(self):
        supporting = "A paraphrased passage preserving the claim's key terms."
        assigner = assigner_for_premise_logits({supporting: [0.0, 8.0, 0.0]})
        evidence = relevance_evidence(
            supporting, 1, True, similarity=0.01, coverage=0.92
        )
        result = assigner.assign(retrieval(evidence=[evidence]))[0]

        self.assertEqual(result["verdict"], "Supported")
        self.assertEqual(result["evidence"][0]["retrieval_similarity"], 0.01)
        self.assertEqual(result["evidence"][0]["claim_term_coverage"], 0.92)
        self.assertEqual(result["evidence"][0]["relevance_score"], 0.92)
        self.assertTrue(result["evidence"][0]["eligible"])

    def test_relevant_evidence_with_insufficient_confidence_or_margin(self):
        relevant = "The harbor is closed."
        evidence = relevance_evidence(relevant, 1, True)
        low_confidence = fake_assigner([0.2, 0.1, 0.0]).assign(
            retrieval(evidence=[evidence])
        )[0]
        low_margin = fake_assigner([2.0, 1.9, 0.0]).assign(
            retrieval(evidence=[evidence])
        )[0]

        self.assertEqual(low_confidence["verdict"], "Uncertain")
        self.assertEqual(low_margin["verdict"], "Uncertain")

    def test_legacy_direct_assign_calls_without_relevance_metadata_remain_eligible(self):
        result = fake_assigner([0.0, 8.0, 0.0]).assign(retrieval())[0]

        self.assertEqual(result["verdict"], "Supported")
        self.assertTrue(result["evidence"][0]["eligible"])
        self.assertIsNone(result["evidence"][0]["claim_term_coverage"])
        self.assertIn("backward compatibility", result["evidence"][0]["relevance_reason"])

    def test_low_confidence_and_low_margin_are_uncertain(self):
        low_confidence = fake_assigner([0.2, 0.1, 0.0]).assign(retrieval())[0]
        low_margin = fake_assigner([2.0, 1.9, 0.0]).assign(retrieval())[0]
        self.assertEqual(low_confidence["verdict"], "Uncertain")
        self.assertEqual(low_margin["verdict"], "Uncertain")

    def test_tfidf_similarity_does_not_change_verdict(self):
        low_similarity = fake_assigner([0.0, 8.0, 0.0]).assign(retrieval(evidence=[
            {"text": "The harbor is closed.", "similarity": 0.01, "rank": 1}
        ]))[0]
        high_similarity = fake_assigner([0.0, 8.0, 0.0]).assign(retrieval(evidence=[
            {"text": "The harbor is closed.", "similarity": 0.99, "rank": 1}
        ]))[0]
        self.assertEqual(low_similarity["verdict"], high_similarity["verdict"])
        self.assertEqual(low_similarity["evidence"][0]["retrieval_similarity"], 0.01)
        self.assertEqual(high_similarity["evidence"][0]["retrieval_similarity"], 0.99)

    def test_long_evidence_uses_overlapping_windows(self):
        assigner = fake_assigner()
        assigner._max_length = 10
        long_text = "one two three four five six seven eight nine ten eleven twelve"
        result = assigner.assign(retrieval(evidence=[
            {"text": long_text, "similarity": 0.2, "rank": 1}
        ]))[0]
        windows = result["evidence"][0]["window_results"]
        self.assertGreater(len(windows), 1)
        self.assertEqual(len(assigner._model.calls), len(windows))
        self.assertTrue(all(pair[1] == "The harbor is closed." for pair in assigner._tokenizer.pairs))

    def test_claim_too_long_is_uncertain_without_model_inference(self):
        assigner = fake_assigner()
        assigner._max_length = 10
        claim = "one two three four five six seven eight"
        result = assigner.assign(retrieval(claim=claim))[0]
        self.assertEqual(result["verdict"], "Uncertain")
        self.assertIn("input limit", result["reason"])
        self.assertEqual(assigner._model.calls, [])

    def test_invalid_input_structures(self):
        assigner = VerdictAssigner()
        invalid_cases = [
            ("not a list", TypeError),
            ([None], TypeError),
            ([{"claim": "", "evidence": []}], ValueError),
            ([{"claim": "claim", "evidence": None}], TypeError),
            ([{"claim": "claim", "evidence": [{"text": " ", "similarity": 0.2, "rank": 1}]}], ValueError),
            ([{"claim": "claim", "evidence": [{"text": "text", "similarity": "0.2", "rank": 1}]}], TypeError),
            ([{"claim": "claim", "evidence": [{"text": "text", "similarity": 0.2, "rank": 0}]}], ValueError),
            ([{"claim": "claim", "evidence": [{"text": "text", "similarity": 0.2, "rank": 1, "eligible": "no"}]}], TypeError),
            ([{"claim": "claim", "evidence": [{"text": "text", "similarity": 0.2, "rank": 1, "claim_term_coverage": 1.2}]}], ValueError),
            ([{"claim": "claim", "evidence": [{"text": "text", "similarity": 0.2, "rank": 1, "eligible": True, "relevance_status": "unresolved"}]}], ValueError),
        ]
        for value, error in invalid_cases:
            with self.subTest(value=value), self.assertRaises(error):
                assigner.assign(value)

    def test_invalid_threshold_values(self):
        for value in (-0.1, 1.1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                VerdictAssigner(confidence_threshold=value)

    def test_model_label_validation_and_loading_failure(self):
        config = SimpleNamespace(
            id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            label2id={"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2},
        )
        with self.assertRaises(VerdictAssignerError):
            VerdictAssigner._read_label_mapping(config)

        assigner = VerdictAssigner()
        with patch.object(assigner, "_load_model", side_effect=ModelLoadError("offline")):
            with self.assertRaisesRegex(ModelLoadError, "offline"):
                assigner.assign(retrieval())

    def test_lazy_loading_occurs_once(self):
        assigner = VerdictAssigner()
        tokenizer = FakeTokenizer()
        model = FakeModel()

        def load():
            assigner._tokenizer = tokenizer
            assigner._model = model
            assigner._label_by_id = assigner._read_label_mapping(model.config)
            assigner._max_length = 10

        with patch.object(assigner, "_load_model", side_effect=load) as loader:
            assigner.assign(retrieval())
            assigner.assign(retrieval())
        loader.assert_called_once()

    def test_probabilities_are_valid_and_sum_to_one(self):
        result = fake_assigner([1.1, 0.7, -0.2]).assign(retrieval())[0]
        scores = result["evidence"][0]["nli"]
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores.values()))
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
