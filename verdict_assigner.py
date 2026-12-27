"""Local NLI-based verdict assignment for retrieved claim evidence."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any

MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"
_NLI_LABELS = ("entailment", "contradiction", "neutral")
_LEGACY_RELEVANCE_REASON = (
    "No relevance metadata supplied; treated as eligible for backward compatibility."
)


class VerdictAssignerError(ValueError):
    """Base error for verdict assignment inputs or model configuration."""


class ModelLoadError(RuntimeError):
    """Raised when the local NLI model or tokenizer cannot be loaded."""


class VerdictAssigner:
    """Assign conservative claim verdicts using a local three-way NLI model.

    Transformers and PyTorch are imported only when evidence needs scoring.
    Tests may provide a compatible model and tokenizer, or patch ``_load_model``.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        confidence_threshold: float = 0.70,
        margin_threshold: float = 0.15,
        *,
        local_files_only: bool = False,
        window_overlap: int = 64,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.confidence_threshold = self._validate_threshold(
            confidence_threshold, "confidence_threshold"
        )
        self.margin_threshold = self._validate_threshold(margin_threshold, "margin_threshold")
        if isinstance(window_overlap, bool) or not isinstance(window_overlap, int) or window_overlap < 0:
            raise ValueError("window_overlap must be a non-negative integer")

        self.model_name = model_name
        self.local_files_only = local_files_only
        self.window_overlap = window_overlap
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._label_by_id: dict[int, str] | None = None
        self._max_length: int | None = None

    @staticmethod
    def _validate_threshold(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be a number between 0 and 1")
        return value

    @staticmethod
    def _normalize_label(label: Any) -> str:
        return str(label).strip().casefold().replace(" ", "_")

    @classmethod
    def _read_label_mapping(cls, config: Any) -> dict[int, str]:
        """Validate model label names and use config IDs, never assumed indexes."""
        id2label = getattr(config, "id2label", None)
        label2id = getattr(config, "label2id", None)
        if not isinstance(id2label, dict) or not isinstance(label2id, dict):
            raise VerdictAssignerError("NLI model config must define id2label and label2id")

        mapping: dict[int, str] = {}
        for raw_id, raw_label in id2label.items():
            try:
                class_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise VerdictAssignerError("NLI model has an invalid label index") from exc
            mapping[class_id] = cls._normalize_label(raw_label)

        if set(mapping.values()) != set(_NLI_LABELS) or len(mapping) != 3:
            raise VerdictAssignerError(
                "NLI model must expose exactly entailment, contradiction, and neutral labels"
            )
        if set(mapping) != {0, 1, 2}:
            raise VerdictAssignerError("NLI model label indexes must be 0, 1, and 2")
        normalized_label2id = {
            cls._normalize_label(label): int(class_id)
            for label, class_id in label2id.items()
        }
        if any(normalized_label2id.get(label) != class_id for class_id, label in mapping.items()):
            raise VerdictAssignerError("NLI model label2id and id2label mappings disagree")
        return mapping

    def _load_model(self) -> None:
        """Load the public checkpoint once on CPU; this is intentionally lazy."""
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=True,
                local_files_only=self.local_files_only,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                use_safetensors=True,
                local_files_only=self.local_files_only,
            )
            label_by_id = self._read_label_mapping(model.config)
            model.to("cpu")
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._torch = torch
            self._label_by_id = label_by_id
            self._max_length = self._model_max_length(tokenizer, model.config)
        except VerdictAssignerError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load local NLI model '{self.model_name}': {exc}"
            ) from exc

    @staticmethod
    def _model_max_length(tokenizer: Any, config: Any) -> int:
        configured = getattr(config, "max_position_embeddings", None)
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        limits = [
            value for value in (configured, tokenizer_limit)
            if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 1_000_000
        ]
        if not limits:
            raise VerdictAssignerError("Could not determine the NLI model's maximum input length")
        return min(limits)

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None:
            self._load_model()
        if self._label_by_id is None:
            self._label_by_id = self._read_label_mapping(self._model.config)
        if self._max_length is None:
            self._max_length = self._model_max_length(self._tokenizer, self._model.config)

    @staticmethod
    def _validate_retrieval_results(retrieval_results: list[dict]) -> None:
        if not isinstance(retrieval_results, list):
            raise TypeError("retrieval_results must be a list of dictionaries")
        for result_index, result in enumerate(retrieval_results):
            if not isinstance(result, dict):
                raise TypeError(f"retrieval_results[{result_index}] must be a dictionary")
            claim = result.get("claim")
            evidence = result.get("evidence")
            if not isinstance(claim, str):
                raise TypeError(f"retrieval_results[{result_index}].claim must be a string")
            if not claim.strip():
                raise ValueError(f"retrieval_results[{result_index}].claim must not be empty")
            if not isinstance(evidence, list):
                raise TypeError(f"retrieval_results[{result_index}].evidence must be a list")
            for evidence_index, item in enumerate(evidence):
                prefix = f"retrieval_results[{result_index}].evidence[{evidence_index}]"
                if not isinstance(item, dict):
                    raise TypeError(f"{prefix} must be a dictionary")
                text = item.get("text")
                if not isinstance(text, str):
                    raise TypeError(f"{prefix}.text must be a string")
                if not text.strip():
                    raise ValueError(f"{prefix}.text must not be empty")
                nli_premise = item.get("nli_premise")
                if nli_premise is not None:
                    if not isinstance(nli_premise, str):
                        raise TypeError(f"{prefix}.nli_premise must be a string")
                    if not nli_premise.strip():
                        raise ValueError(f"{prefix}.nli_premise must not be empty")
                nli_premises = item.get("nli_premises")
                if nli_premises is not None:
                    if not isinstance(nli_premises, list):
                        raise TypeError(f"{prefix}.nli_premises must be a list of strings")
                    if not nli_premises:
                        raise ValueError(f"{prefix}.nli_premises must not be empty")
                    for premise_index, premise in enumerate(nli_premises):
                        if not isinstance(premise, str):
                            raise TypeError(
                                f"{prefix}.nli_premises[{premise_index}] must be a string"
                            )
                        if not premise.strip():
                            raise ValueError(
                                f"{prefix}.nli_premises[{premise_index}] must not be empty"
                            )
                similarity = item.get("similarity")
                if (
                    isinstance(similarity, bool)
                    or not isinstance(similarity, (int, float))
                    or not math.isfinite(float(similarity))
                ):
                    raise TypeError(f"{prefix}.similarity must be a finite number")
                rank = item.get("rank")
                if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
                    raise ValueError(f"{prefix}.rank must be a positive integer")

                if "eligible" in item and not isinstance(item["eligible"], bool):
                    raise TypeError(f"{prefix}.eligible must be a boolean")
                for field in ("claim_term_coverage", "relevance_score"):
                    if field not in item:
                        continue
                    value = item[field]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        raise TypeError(f"{prefix}.{field} must be a finite number")
                    if not 0.0 <= float(value) <= 1.0:
                        raise ValueError(f"{prefix}.{field} must be between 0 and 1")
                if "reason" in item and not isinstance(item["reason"], str):
                    raise TypeError(f"{prefix}.reason must be a string")
                if "relevance_status" in item:
                    status = item["relevance_status"]
                    if not isinstance(status, str) or status not in {
                        "relevant", "irrelevant", "unresolved", "scope_mismatch"
                    }:
                        raise ValueError(
                            f"{prefix}.relevance_status must be relevant, irrelevant, unresolved, or scope_mismatch"
                        )
                    if "eligible" not in item:
                        raise ValueError(f"{prefix}.eligible is required with relevance_status")
                    if item["eligible"] != (status == "relevant"):
                        raise ValueError(
                            f"{prefix}.eligible must be true only when relevance_status is relevant"
                        )
                for field in (
                    "claim_relation", "passage_relation", "claim_subject", "matched_subject"
                ):
                    if field in item and item[field] is not None and not isinstance(item[field], str):
                        raise TypeError(f"{prefix}.{field} must be a string or None")
                if "subject_match" in item and item["subject_match"] is not None:
                    if not isinstance(item["subject_match"], bool):
                        raise TypeError(f"{prefix}.subject_match must be a boolean or None")
                if "threshold_passed" in item and item["threshold_passed"] is not None:
                    if not isinstance(item["threshold_passed"], bool):
                        raise TypeError(f"{prefix}.threshold_passed must be a boolean or None")

    @staticmethod
    def _format_evidence_item(
        source: dict,
        nli: dict[str, float | None],
        predicted_relation: str | None,
        window_results: list[dict],
    ) -> dict:
        """Preserve the retrieved passage and attach relevance and NLI data."""
        eligible = source.get("eligible", True)
        relevance_status = source.get("relevance_status")
        if relevance_status is None:
            relevance_status = "relevant" if eligible else "unresolved"
        if "reason" in source:
            relevance_reason = source["reason"]
        elif eligible:
            relevance_reason = _LEGACY_RELEVANCE_REASON
        else:
            relevance_reason = "Eligibility supplied without relation status; treated as unresolved."
        nli_premises = source.get("nli_premises")
        if not nli_premises:
            nli_premises = [source.get("nli_premise") or source["text"]]
        return {
            "text": source["text"],
            "nli_premise": source.get("nli_premise") or nli_premises[0],
            "nli_premises": list(nli_premises),
            "retrieval_similarity": source["similarity"],
            "rank": source["rank"],
            "claim_term_coverage": source.get("claim_term_coverage"),
            "relevance_score": source.get("relevance_score"),
            # Older direct callers supplied no relevance metadata. Preserve
            # their former behavior by treating those passages as eligible.
            "eligible": eligible,
            "relevance_status": relevance_status,
            "claim_relation": source.get("claim_relation"),
            "passage_relation": source.get("passage_relation"),
            "claim_subject": source.get("claim_subject"),
            "matched_subject": source.get("matched_subject"),
            "subject_match": source.get("subject_match"),
            "relevance_reason": relevance_reason,
            "threshold_passed": source.get("threshold_passed"),
            "nli": nli,
            "predicted_relation": predicted_relation,
            "window_results": window_results,
        }

    def _make_windows(self, premise: str, hypothesis: str) -> list[str] | None:
        premise_ids = self._tokenizer.encode(premise, add_special_tokens=False)
        hypothesis_ids = self._tokenizer.encode(hypothesis, add_special_tokens=False)
        special_count = self._tokenizer.num_special_tokens_to_add(pair=True)
        premise_budget = self._max_length - special_count - len(hypothesis_ids)
        if premise_budget <= 0:
            return None

        if len(premise_ids) <= premise_budget:
            return [premise]

        overlap = min(self.window_overlap, premise_budget - 1)
        stride = premise_budget - overlap
        windows = []
        start = 0
        while start < len(premise_ids):
            end = min(start + premise_budget, len(premise_ids))
            windows.append(self._tokenizer.decode(premise_ids[start:end], skip_special_tokens=True))
            if end == len(premise_ids):
                break
            start += stride
        return windows

    @staticmethod
    def _logit_rows(logits: Any) -> list[list[float]]:
        if hasattr(logits, "detach"):
            logits = logits.detach().cpu()
        if hasattr(logits, "tolist"):
            logits = logits.tolist()
        if not isinstance(logits, (list, tuple)):
            raise VerdictAssignerError("NLI model returned logits in an unsupported format")
        if logits and isinstance(logits[0], (int, float)):
            logits = [logits]
        return [[float(value) for value in row] for row in logits]

    def _score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        encoded = self._tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=False,
            padding=False,
        )
        if self._torch is not None:
            encoded = {
                key: value.to("cpu") if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
            context = self._torch.inference_mode()
        else:
            context = nullcontext()

        with context:
            output = self._model(**encoded)
        rows = self._logit_rows(output.logits)
        if len(rows) != 1 or len(rows[0]) != len(self._label_by_id):
            raise VerdictAssignerError("NLI model returned an unexpected number of class logits")

        row = rows[0]
        peak = max(row)
        exp_values = [math.exp(value - peak) for value in row]
        denominator = sum(exp_values)
        probabilities = [value / denominator for value in exp_values]
        return {
            self._label_by_id[index]: probabilities[index]
            for index in range(len(probabilities))
        }

    def _decisive_relation(self, probabilities: dict[str, float]) -> str | None:
        ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        relation, score = ranked[0]
        second_score = ranked[1][1]
        if score >= self.confidence_threshold and score - second_score >= self.margin_threshold:
            return relation
        return None

    @staticmethod
    def _result_entry(
        claim: str,
        verdict: str,
        confidence: float | None,
        reason: str,
        conflicting: bool,
        evidence: list[dict],
    ) -> dict:
        return {
            "claim": claim,
            "verdict": verdict,
            "confidence": confidence,
            "reason": reason,
            "conflicting_evidence": conflicting,
            "evidence": evidence,
        }

    def _assign_one(self, result: dict) -> dict:
        claim = result["claim"]
        retrieved = result["evidence"]
        if not retrieved:
            return self._result_entry(
                claim, "Uncertain", None, "No retrieved evidence was available.", False, []
            )

        self._ensure_loaded()
        claim_windows_by_evidence = []
        for item in retrieved:
            premises = item.get("nli_premises")
            if not premises:
                premises = [item.get("nli_premise") or item["text"]]
            premise_windows = []
            for premise_index, premise in enumerate(premises):
                windows = self._make_windows(premise, claim)
                if windows is None:
                    premise_windows = None
                    break
                premise_windows.extend(
                    (premise_index, window) for window in windows
                )
            if premise_windows is None:
                evidence = [
                    self._format_evidence_item(
                        source,
                        {label: None for label in _NLI_LABELS},
                        None,
                        [],
                    )
                    for source in retrieved
                ]
                return self._result_entry(
                    claim,
                    "Uncertain",
                    None,
                    "Claim exceeds the model input limit and cannot be scored intact.",
                    False,
                    evidence,
                )
            claim_windows_by_evidence.append(premise_windows)

        output_evidence = []
        decisive_relations = set()
        decisive_confidences: dict[str, list[float]] = {label: [] for label in _NLI_LABELS}
        all_top_scores = []

        for source, windows in zip(retrieved, claim_windows_by_evidence):
            eligible = source.get("eligible", True)
            window_results = []
            passage_scores = []
            for premise_index, window in windows:
                scores = self._score_pair(window, claim)
                passage_scores.append(scores)
                relation = max(scores, key=scores.get)
                window_results.append(
                    {
                        "premise_index": premise_index,
                        "premise": window,
                        "nli": scores,
                        "predicted_relation": relation,
                    }
                )
                top_score = scores[relation]
                if eligible:
                    all_top_scores.append(top_score)
                    decisive = self._decisive_relation(scores)
                    if decisive is not None:
                        decisive_relations.add(decisive)
                        decisive_confidences[decisive].append(scores[decisive])

            averaged = {
                label: sum(scores[label] for scores in passage_scores) / len(passage_scores)
                for label in _NLI_LABELS
            }
            output_evidence.append(
                self._format_evidence_item(
                    source,
                    averaged,
                    max(averaged, key=averaged.get),
                    window_results,
                )
            )

        if not any(source.get("eligible", True) for source in retrieved):
            return self._result_entry(
                claim,
                "Uncertain",
                None,
                "No retrieved passages met the relevance eligibility criteria.",
                False,
                output_evidence,
            )

        has_entailment = "entailment" in decisive_relations
        has_contradiction = "contradiction" in decisive_relations
        if has_entailment and has_contradiction:
            return self._result_entry(
                claim,
                "Uncertain",
                None,
                "Eligible retrieved passages contain decisive supporting and contradictory evidence.",
                True,
                output_evidence,
            )
        if has_entailment:
            return self._result_entry(
                claim,
                "Supported",
                max(decisive_confidences["entailment"]),
                "At least one eligible passage decisively entails the claim; no eligible passage decisively contradicts it.",
                False,
                output_evidence,
            )
        if has_contradiction:
            return self._result_entry(
                claim,
                "Not Supported",
                max(decisive_confidences["contradiction"]),
                "At least one eligible passage decisively contradicts the claim; no eligible passage decisively entails it.",
                False,
                output_evidence,
            )
        if "neutral" in decisive_relations:
            confidence = max(decisive_confidences["neutral"])
            reason = "Eligible retrieved evidence is decisively neutral with respect to the claim."
        else:
            confidence = max(all_top_scores) if all_top_scores else None
            reason = "No eligible evidence pair met both confidence and margin thresholds."
        return self._result_entry(
            claim, "Uncertain", confidence, reason, False, output_evidence
        )

    def assign(self, retrieval_results: list[dict]) -> list[dict]:
        """Assign one verdict to every claim in retriever output order."""
        self._validate_retrieval_results(retrieval_results)
        return [self._assign_one(result) for result in retrieval_results]
