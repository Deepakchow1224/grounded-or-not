"""Conservative detection of important reference facts omitted from an answer."""

from __future__ import annotations

import calendar
import re

from claim_extractor import extract_claims
from evidence_retriever import (
    assess_claim_relevance,
    extract_explicit_dates,
    retrieve_evidence,
    subjects_match,
)
from input_validation import validate_inputs
from text_chunker import chunk_text
from verdict_assigner import VerdictAssigner


_IMPORTANT_RELATIONS = {
    "LOCATION",
    "OPERATING_SCHEDULE",
    "CAPACITY",
    "DELIVERY",
    "OPENING_DATE",
    "OFFERINGS / PRODUCTS",
}

_PRONOUN_SUBJECTS = {"it", "they", "he", "she", "this", "that", "these", "those"}


def _infer_primary_subject(reference_text: str, claims: list[str]) -> str | None:
    """Find the first explicit recognized subject, then use a named-entity fallback."""
    for claim in claims:
        assessment = assess_claim_relevance(claim, reference_text)
        for subject in (assessment.get("matched_subject"), assessment.get("claim_subject")):
            if subject and subject.casefold().strip() not in _PRONOUN_SUBJECTS:
                return subject

    named_phrase = re.search(
        r"\b([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,4})\b",
        reference_text,
    )
    if named_phrase:
        subject = re.sub(r"^(?:The|A|An)\s+", "", named_phrase.group(1)).strip()
        return subject or None
    return None


def _comparison_fact(reference_fact: str, reference_text: str, primary_subject: str) -> str:
    """Resolve clear leading pronouns and date references for comparison only."""
    normalized = reference_fact
    assessment = assess_claim_relevance(reference_fact, reference_fact)
    subject = assessment.get("claim_subject")
    if subject and subject.casefold().strip() in _PRONOUN_SUBJECTS:
        normalized = re.sub(
            r"^\s*(?:it|they|he|she|this|that|these|those)\b",
            primary_subject,
            normalized,
            count=1,
            flags=re.IGNORECASE,
        )

    if re.search(r"\bthat day\b", normalized, flags=re.IGNORECASE):
        occurrence = reference_text.casefold().find(reference_fact.casefold())
        prior_text = reference_text[:occurrence] if occurrence >= 0 else ""
        prior_sentences = [
            part for part in re.split(r"(?<=[.!?])\s+", prior_text) if part.strip()
        ]
        prior_dates = extract_explicit_dates(prior_sentences[-1]) if prior_sentences else []
        if len(prior_dates) == 1:
            month, day, year = prior_dates[0]
            replacement = f"{calendar.month_name[month]} {day}"
            if year is not None:
                replacement += f", {year}"
            before_reference = normalized[:re.search(r"\bthat day\b", normalized, re.IGNORECASE).start()]
            if not re.search(r"\bon\s+$", before_reference, flags=re.IGNORECASE):
                replacement = f"on {replacement}"
            normalized = re.sub(
                r"\bthat day\b", replacement, normalized, count=1, flags=re.IGNORECASE
            )
    return normalized


def _comparison_answer_claims(
    answer: str, answer_claims: list[str], primary_subject: str
) -> list[dict]:
    """Normalize answer claims for comparison while retaining their wording.

    A leading pronoun is replaced only after an earlier extracted answer claim
    explicitly identifies the primary subject. Date references may use the
    immediately preceding sentence context handled by ``_comparison_fact``.
    """
    records = []
    primary_was_named = False
    for claim in answer_claims:
        comparison = claim
        leading_pronoun = bool(re.match(
            r"^\s*(?:it|they|he|she|this|that|these|those)\b",
            claim,
            flags=re.IGNORECASE,
        ))
        claim_assessment = assess_claim_relevance(claim, claim)
        if leading_pronoun:
            if primary_was_named and claim_assessment.get("claim_relation") in _IMPORTANT_RELATIONS:
                comparison = _comparison_fact(claim, answer, primary_subject)
        else:
            comparison = _comparison_fact(claim, answer, primary_subject)

        records.append({"original": claim, "comparison": comparison})
        subject = claim_assessment.get("claim_subject")
        if (
            subject
            and subject.casefold().strip() not in _PRONOUN_SUBJECTS
            and subjects_match(primary_subject, subject)
        ):
            primary_was_named = True
    return records


def _normalize_reference_premise(
    premise: str, reference_text: str, primary_subject: str
) -> str:
    """Resolve clear reference pronouns and generic aliases in an NLI premise."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", premise) if part.strip()]
    normalized_sentences = []
    for sentence in sentences:
        normalized = _comparison_fact(sentence, reference_text, primary_subject)
        assessment = assess_claim_relevance(normalized, normalized)
        subject = assessment.get("claim_subject")
        if (
            subject
            and subject.casefold().strip() not in _PRONOUN_SUBJECTS
            and subjects_match(primary_subject, subject)
            and subject.casefold() != primary_subject.casefold()
        ):
            normalized = re.sub(
                rf"^\s*{re.escape(subject)}\b",
                primary_subject,
                normalized,
                count=1,
                flags=re.IGNORECASE,
            )
        normalized_sentences.append(normalized)
    return " ".join(normalized_sentences) or premise


def _unresolved_claim_could_address(
    record: dict, answer_claim: dict
) -> bool:
    """Keep uncertain only when unresolved answer wording plausibly targets a fact."""
    assessment = assess_claim_relevance(
        answer_claim["comparison"], answer_claim["comparison"]
    )
    answer_relation = assessment.get("claim_relation")
    if answer_relation == record["relation"]:
        return True
    if answer_relation is not None:
        return False

    # Unsupported predicates remain uncertain when their content overlaps the
    # fact's value terms. Generic function words and entity labels do not count.
    ignored = {
        "a", "an", "and", "are", "at", "be", "been", "being", "by", "for",
        "from", "has", "have", "in", "is", "it", "of", "on", "or", "the",
        "their", "there", "they", "this", "to", "was", "were", "with",
    }
    fact_terms = set(re.findall(r"[a-z0-9]+", record["comparison_fact"].casefold()))
    answer_terms = set(re.findall(r"[a-z0-9]+", answer_claim["comparison"].casefold()))
    fact_terms -= ignored | set(re.findall(r"[a-z0-9]+", record["subject"].casefold()))
    answer_terms -= ignored | set(re.findall(r"[a-z0-9]+", record["subject"].casefold()))
    return bool(fact_terms & answer_terms)


def _reference_candidate_records(
    reference_text: str,
    reference_chunks: list[str],
    primary_subject: str,
) -> list[dict]:
    """Extract supported relation facts and self-resolve their reference context."""
    reference_claims = extract_claims(reference_text)
    if not reference_claims:
        return []

    comparison_facts = [
        _comparison_fact(claim, reference_text, primary_subject)
        for claim in reference_claims
    ]
    self_matches = retrieve_evidence(comparison_facts, [reference_text], top_k=1)
    records = []
    seen = set()
    for claim, comparison_fact, match in zip(reference_claims, comparison_facts, self_matches):
        normalized = claim.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        evidence = match["evidence"][0] if match["evidence"] else None
        if evidence is None or not evidence.get("eligible"):
            continue
        relation = evidence.get("claim_relation")
        subject = evidence.get("matched_subject")
        subject = subject or evidence.get("claim_subject")
        if (
            relation not in _IMPORTANT_RELATIONS
            or not subject
            or evidence.get("relevance_status") != "relevant"
        ):
            continue
        if not subjects_match(primary_subject, subject):
            continue

        source_chunk_index = next(
            (
                index
                for index, chunk in enumerate(reference_chunks)
                if claim.casefold() in chunk.casefold()
            ),
            None,
        )
        source_text = (
            reference_chunks[source_chunk_index]
            if source_chunk_index is not None
            else reference_text
        )
        # This candidate is one extracted reference fact. Resolve its subject
        # and explicit temporal references in the premise itself; surrounding
        # unrelated sentences remain in reference_evidence for auditing.
        comparison_fact = _normalize_reference_premise(
            comparison_fact, reference_text, primary_subject
        )
        focused_premises = [comparison_fact]
        records.append({
            "reference_fact": claim,
            "comparison_fact": comparison_fact,
            "relation": relation,
            "subject": subject,
            "self_evidence": evidence,
            "reference_evidence": [{
                "text": source_text,
                "source_chunk_index": source_chunk_index,
            }],
            "focused_reference_premises": focused_premises,
        })
    return records


def _primary_subject(records: list[dict]) -> str | None:
    """Choose the most frequent recognized entity, preserving first-seen ties."""
    groups: list[dict] = []
    for record in records:
        subject = record["subject"]
        group = next(
            (candidate for candidate in groups if subjects_match(candidate["subject"], subject)),
            None,
        )
        if group is None:
            groups.append({"subject": subject, "count": 1})
        else:
            group["count"] += 1
    if not groups:
        return None
    return max(groups, key=lambda group: group["count"])["subject"]


def _answer_evidence_preview(retrieval_result: dict) -> list[dict]:
    """Return retrieved answer text and relevance diagnostics before NLI scoring."""
    return [
        {
            "text": item["text"],
            "similarity": item["similarity"],
            "rank": item["rank"],
            "relevance_status": item["relevance_status"],
            "eligible": item["eligible"],
            "reason": item["reason"],
        }
        for item in retrieval_result.get("evidence", [])
    ]


def _finding(
    record: dict,
    status: str,
    reason: str,
    answer_evidence: list[dict],
) -> dict:
    return {
        "reference_fact": record["reference_fact"],
        "status": status,
        "reason": reason,
        "reference_evidence": record["reference_evidence"],
        "focused_reference_premises": record["focused_reference_premises"],
        "answer_evidence": answer_evidence,
    }


def detect_missing_facts(
    reference_text: str,
    answer: str,
    *,
    chunk_size: int = 3,
    overlap: int = 1,
    top_k: int = 3,
    verdict_assigner: VerdictAssigner | None = None,
) -> dict:
    """Assess important reference facts as covered, missing, contradicted, or uncertain.

    A missing status requires a recognized important fact about the reference's
    primary subject and retrieved answer claims about that same subject that
    state different relations. No evidence, unresolved relations, or ambiguous
    retrieval produces uncertain rather than missing.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    reference_text, answer = validate_inputs(reference_text, answer)
    reference_chunks = chunk_text(reference_text, chunk_size=chunk_size, overlap=overlap)
    reference_claims = extract_claims(reference_text)
    primary = _infer_primary_subject(reference_text, reference_claims)
    if primary is None:
        return {"facts": [], "missing_facts": []}
    records = _reference_candidate_records(reference_text, reference_chunks, primary)
    primary = _primary_subject(records) or primary
    records = [record for record in records if subjects_match(primary, record["subject"])]
    answer_claims = extract_claims(answer)
    if not answer_claims:
        facts = [
            _finding(
                record,
                "uncertain",
                "No answer claims were extracted, so omission cannot be established safely.",
                [],
            )
            for record in records
        ]
        return {"facts": facts, "missing_facts": []}

    answer_records = _comparison_answer_claims(answer, answer_claims, primary)
    facts = []
    assigner = verdict_assigner
    for record in records:
        # For coverage, the reference passage is the NLI premise and each
        # answer claim is the hypothesis. Original answer wording remains in
        # answer_records and is included unchanged in the returned audit data.
        retrieval_results = retrieve_evidence(
            [item["comparison"] for item in answer_records],
            record["focused_reference_premises"],
            top_k=max(top_k, len(record["focused_reference_premises"])),
        )
        direct_assessments = [
            assess_claim_relevance(record["comparison_fact"], item["comparison"])
            for item in answer_records
        ]

        scored_results = None
        if any(
            evidence.get("eligible")
            for result in retrieval_results
            for evidence in result["evidence"]
        ):
            if assigner is None:
                assigner = VerdictAssigner()
            # Score eligible and ineligible retrieved passages together so all
            # retrieved NLI diagnostics remain available; aggregation inside
            # VerdictAssigner still considers only eligible passages.
            scored_results = assigner.assign(retrieval_results)

        answer_evidence = []
        decisive_verdicts = set()
        uncertain_reason = None
        for index, (answer_record, retrieval_result) in enumerate(
            zip(answer_records, retrieval_results)
        ):
            scored_result = scored_results[index] if scored_results is not None else None
            scored_evidence = scored_result.get("evidence", []) if scored_result else []
            if scored_evidence:
                for item in scored_evidence:
                    answer_evidence.append({
                        "text": answer_record["original"],
                        "answer_text": answer_record["original"],
                        "comparison_claim": answer_record["comparison"],
                        "reference_text": item["text"],
                        "nli_premise": item.get("nli_premise", item["text"]),
                        "similarity": item.get("retrieval_similarity"),
                        "rank": item.get("rank"),
                        "relevance_status": item.get("relevance_status"),
                        "eligible": item.get("eligible"),
                        "reason": item.get("relevance_reason"),
                        "nli": item.get("nli"),
                        "predicted_relation": item.get("predicted_relation"),
                        "window_results": item.get("window_results", []),
                    })
                if scored_result["verdict"] in {"Supported", "Not Supported"}:
                    decisive_verdicts.add(scored_result["verdict"])
                elif scored_result["verdict"] == "Uncertain":
                    uncertain_reason = scored_result["reason"]
            else:
                for item in _answer_evidence_preview(retrieval_result):
                    answer_evidence.append({
                        "text": answer_record["original"],
                        "answer_text": answer_record["original"],
                        "comparison_claim": answer_record["comparison"],
                        "reference_text": item["text"],
                        "similarity": item["similarity"],
                        "rank": item["rank"],
                        "relevance_status": item["relevance_status"],
                        "eligible": item["eligible"],
                        "reason": item["reason"],
                    })

        if decisive_verdicts == {"Supported", "Not Supported"}:
            facts.append(_finding(
                record,
                "uncertain",
                "Answer claims provide both decisive support and contradiction for this reference fact.",
                answer_evidence,
            ))
            continue
        if "Supported" in decisive_verdicts:
            facts.append(_finding(
                record,
                "covered",
                "A relevant reference premise decisively entails an answer claim.",
                answer_evidence,
            ))
            continue
        if "Not Supported" in decisive_verdicts:
            facts.append(_finding(
                record,
                "contradicted",
                "An answer claim addresses this subject and relation but gives a conflicting value.",
                answer_evidence,
            ))
            continue
        if uncertain_reason:
            facts.append(_finding(record, "uncertain", uncertain_reason, answer_evidence))
            continue

        same_subject_other_relation = any(
            item["status"] == "irrelevant" and item["subject_match"] is True
            for item in direct_assessments
        )
        plausible_unresolved = any(
            item["status"] == "unresolved"
            and _unresolved_claim_could_address(record, answer_record)
            for item, answer_record in zip(direct_assessments, answer_records)
        )
        has_retrieved_evidence = any(
            result["evidence"] for result in retrieval_results
        )

        if (
            has_retrieved_evidence
            and same_subject_other_relation
            and not plausible_unresolved
        ):
            facts.append(_finding(
                record,
                "missing",
                "Answer claims about the primary subject were found, but none expresses this reference relation.",
                answer_evidence,
            ))
        else:
            facts.append(_finding(
                record,
                "uncertain",
                "Coverage could not be established reliably from the retrieved answer claims.",
                answer_evidence,
            ))

    return {
        "facts": facts,
        "missing_facts": [fact for fact in facts if fact["status"] == "missing"],
    }
