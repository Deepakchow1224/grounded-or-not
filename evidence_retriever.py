"""TF-IDF retrieval with lightweight relation-aware relevance checks."""

import calendar
import re
from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_PRONOUNS = {"it", "they", "them", "he", "she", "this", "that", "these", "those"}
_LEADING_WORDS = {"a", "an", "the", "this", "that", "these", "those"}

# These patterns describe a small, explicit set of factual relationships. They
# are deliberately lexical: unsupported or ambiguous grammar is unresolved.
_RELATION_RULES = (
    (
        "DELIVERY",
        r"^(?P<subject>.+?)\s+(?:(?:does|do)\s+not\s+)?"
        r"(?:offer|offers|provide|provides|arrange|arranges)\s+"
        r"(?P<object>(?:home\s+)?delivery\b.*)$",
    ),
    (
        "DELIVERY",
        r"^(?P<subject>.+?)\s+deliver(?:s)?\s+(?P<object>.+)$",
    ),
    (
        "OPENING_DATE",
        r"^(?P<subject>.+?)\s+(?:(?:was|is)\s+)?"
        r"(?:founded|established)\s+(?:in|on)\s+(?P<object>.+)$",
    ),
    (
        "OPENING_DATE",
        r"^(?P<subject>.+?)\s+"
        r"(?:opened|began\s+operating|started\s+operating|"
        r"started\s+operations|began\s+operations)\s+"
        r"(?:to\s+the\s+public\s+)?(?:in|on)\s+(?P<object>.+)$",
    ),
    (
        "LOCATION",
        r"^(?P<subject>.+?)\s+(?:is|are)\s+"
        r"(?:located|situated|based|headquartered)\s+"
        r"(?:in|at|on)\s+(?P<object>.+)$",
    ),
    (
        "LOCATION",
        r"^(?P<subject>.+?)\s+(?:is|are)\s+(?:in|at|on)\s+(?P<object>.+)$",
    ),
    (
        "OPERATING_SCHEDULE",
        r"^(?P<subject>.+?)\s+"
        r"(?:operate|operates|run|runs|open|opens|close|closes)\s+"
        r"(?P<object>.+)$",
    ),
    (
        "OPERATING_SCHEDULE",
        r"^(?P<subject>.+?)\s+(?:is|are)\s+"
        r"(?:open|closed)\s+(?P<object>.+)$",
    ),
    (
        "CAPACITY",
        r"^(?P<subject>.+?)\s+"
        r"(?:has|have|contains|contain|accommodates|accommodate)\s+"
        r"(?P<object>(?:\w+\s+){0,5}"
        r"(?:rooms?|employees?|visitors?|people|beds?|seats?|members?|"
        r"attendees?|capacity)\b.*)$",
    ),
    (
        "CAPACITY",
        r"^(?P<subject>.+?)\s+welcomed\s+"
        r"(?P<object>\d+\s+visitors?\b.*)$",
    ),
    (
        "OFFERINGS / PRODUCTS",
        r"^(?P<subject>.+?)\s+"
        r"(?:grow|grows|offer|offers|provide|provides|sell|sells|"
        r"produce|produces|serve|serves|make|makes)\s+(?P<object>.+)$",
    ),
)


def _clean_sentence(sentence: str) -> str:
    return sentence.strip().strip("\"'“”‘’()[]{} ")


def _relation_statements(text: str) -> list[dict[str, str]]:
    """Extract supported subject/relation/object patterns from each sentence."""
    statements = []
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for sentence_index, raw_sentence in enumerate(sentences):
        sentence = _clean_sentence(raw_sentence)
        for family, pattern in _RELATION_RULES:
            match = re.fullmatch(pattern, sentence, flags=re.IGNORECASE)
            if match:
                statements.append({
                    "subject": match.group("subject").strip(),
                    "relation": family,
                    "object": match.group("object").strip().rstrip(".!?"),
                    "sentence": sentence,
                    "prior_text": " ".join(sentences[:sentence_index]),
                })
                break
    return statements


def _subject_tokens(subject: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", subject.casefold())
    while words and words[0] in _LEADING_WORDS:
        words.pop(0)
    return [word for word in words if word not in _PRONOUNS]


def _is_pronoun(subject: str) -> bool:
    words = re.findall(r"[a-z0-9]+", subject.casefold())
    return len(words) == 1 and words[0] in _PRONOUNS


def _subjects_match(left: str, right: str) -> bool:
    """Match exact names or a generic head noun alias such as 'the clinic'."""
    left_tokens = _subject_tokens(left)
    right_tokens = _subject_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    if left_tokens == right_tokens:
        return True
    if len(left_tokens) == 1:
        return left_tokens[0] == right_tokens[-1]
    if len(right_tokens) == 1:
        return right_tokens[0] == left_tokens[-1]
    return set(left_tokens).issubset(right_tokens) or set(right_tokens).issubset(left_tokens)


def _subject_mentioned(subject: str, text: str) -> bool:
    tokens = _subject_tokens(subject)
    text_tokens = set(re.findall(r"[a-z0-9]+", text.casefold()))
    if not tokens:
        return False
    if len(tokens) == 1:
        return tokens[0] in text_tokens
    return set(tokens).issubset(text_tokens)


def _resolved_passage_subject(
    statement: dict[str, str],
    prior_statements: list[dict[str, str]],
    prior_text: str,
    claim_subject: str,
) -> str | None:
    """Resolve a passage pronoun only from an antecedent within its chunk."""
    if not _is_pronoun(statement["subject"]):
        return statement["subject"]
    if not _is_pronoun(claim_subject) and _subject_mentioned(claim_subject, prior_text):
        return claim_subject
    for previous in reversed(prior_statements):
        if not _is_pronoun(previous["subject"]):
            return previous["subject"]
    return None


def _resolved_claim_subject(
    claim_subject: str,
    passage_subject: str,
    prior_statements: list[dict[str, str]],
    prior_text: str,
) -> str | None:
    """Resolve a claim pronoun only when the retrieved chunk has its antecedent."""
    if not _is_pronoun(claim_subject):
        return claim_subject
    if not _is_pronoun(passage_subject) and _subject_mentioned(passage_subject, prior_text):
        return passage_subject
    for previous in reversed(prior_statements):
        if not _is_pronoun(previous["subject"]):
            return previous["subject"]
    return None


_MONTH_NUMBERS = {
    month.casefold(): index
    for index, month in enumerate(calendar.month_name)
    if month
}
_MONTH_NUMBERS.update({
    month.casefold(): index
    for index, month in enumerate(calendar.month_abbr)
    if month
})
_MONTH_PATTERN = "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True))
_NAMED_DATE_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\.?\s+(?P<day>\d{{1,2}})"
    rf"(?:,?\s+(?P<year>\d{{4}}))?\b",
    flags=re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})\b")


def _explicit_dates(text: str) -> list[tuple[int, int, int | None]]:
    """Find explicit month/day dates without filling in an omitted year."""
    dates = []
    for match in _NAMED_DATE_RE.finditer(text):
        month = _MONTH_NUMBERS[match.group("month").casefold().rstrip(".")]
        day = int(match.group("day"))
        year = int(match.group("year")) if match.group("year") else None
        try:
            # Leap day is valid when no year is supplied; otherwise validate
            # against the year the document actually states.
            calendar.monthrange(year if year is not None else 2000, month)
            if day < 1 or day > calendar.monthrange(year if year is not None else 2000, month)[1]:
                continue
        except (ValueError, OverflowError):
            continue
        dates.append((month, day, year))

    for match in _ISO_DATE_RE.finditer(text):
        year = int(match.group("year"))
        month = int(match.group("month"))
        day = int(match.group("day"))
        try:
            date(year, month, day)
        except (ValueError, OverflowError):
            continue
        dates.append((month, day, year))
    return dates


def extract_explicit_dates(text: str) -> list[tuple[int, int, int | None]]:
    """Return recognizable dates without supplying missing date components."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _explicit_dates(text)


def _date_scope(statement: dict[str, str]) -> tuple[str, tuple[int, int, int | None] | None]:
    """Return known, absent, or unresolved temporal scope for one statement."""
    sentence = statement["sentence"]
    dates = _explicit_dates(sentence)
    if len(dates) == 1:
        return "known", dates[0]
    if len(dates) > 1:
        return "unresolved", None

    if re.search(r"\bthat day\b", sentence, flags=re.IGNORECASE):
        prior_sentences = re.split(r"(?<=[.!?])\s+", statement["prior_text"].strip())
        if not prior_sentences or not prior_sentences[-1].strip():
            return "unresolved", None
        antecedent_dates = _explicit_dates(prior_sentences[-1])
        if len(antecedent_dates) == 1:
            return "known", antecedent_dates[0]
        return "unresolved", None

    if re.search(r"\b(?:day|date|yesterday|tomorrow|last week|next week)\b", sentence, flags=re.IGNORECASE):
        return "unresolved", None
    return "absent", None


def _compare_capacity_date_scope(
    claim_statement: dict[str, str], passage_statement: dict[str, str]
) -> str:
    """Compare explicit dates for capacity facts without inferring missing dates."""
    claim_state, claim_date = _date_scope(claim_statement)
    passage_state, passage_date = _date_scope(passage_statement)
    if claim_state == "absent":
        return "not_applicable"
    if claim_state != "known" or passage_state != "known":
        return "unresolved"

    claim_month, claim_day, claim_year = claim_date
    passage_month, passage_day, passage_year = passage_date
    if (claim_month, claim_day) != (passage_month, passage_day):
        return "mismatch"
    if claim_year is None or passage_year is None:
        return "unresolved" if claim_year != passage_year else "match"
    return "match" if claim_year == passage_year else "mismatch"


def _focused_nli_premise(
    statement: dict[str, str], passage_subject: str, claim_subject: str
) -> str:
    """Keep a matched fact sentence and any preceding context it depends on."""
    sentence = statement["sentence"]
    prior_text = statement["prior_text"].strip()
    if not prior_text:
        return sentence

    depends_on_context = _is_pronoun(passage_subject) or bool(re.search(
        r"\b(?:it|they|them|he|she|his|her|its|their|this|that|these|those|"
        r"that day|that date|the same day|the following day|the next day)\b",
        sentence,
        flags=re.IGNORECASE,
    ))
    if not depends_on_context:
        return sentence

    prior_sentences = [
        _clean_sentence(part)
        for part in re.split(r"(?<=[.!?])\s+", prior_text)
        if part.strip()
    ]
    antecedent_indexes = []
    for index, prior_sentence in enumerate(prior_sentences):
        if _subject_mentioned(claim_subject, prior_sentence):
            antecedent_indexes.append(index)
        if len(_explicit_dates(prior_sentence)) == 1 and re.search(
            r"\b(?:day|date|yesterday|tomorrow|following day|next day)\b",
            sentence,
            flags=re.IGNORECASE,
        ):
            antecedent_indexes.append(index)

    # Keep the full bridge from the earliest recognized antecedent through the
    # dependent fact. If no antecedent is identifiable, retain all prior text.
    if antecedent_indexes:
        prior_sentences = prior_sentences[min(antecedent_indexes):]
    return " ".join([*prior_sentences, sentence])


def _relevance_result(
    status: str,
    claim_relation: str | None,
    passage_relation: str | None,
    reason: str,
    passage: str,
    nli_premises: list[str] | None = None,
    claim_subject: str | None = None,
    matched_subject: str | None = None,
    subject_match: bool | None = None,
) -> dict:
    """Build relevance metadata and auditable focused premises."""
    premises = list(dict.fromkeys(nli_premises or [passage]))
    return {
        "status": status,
        "claim_relation": claim_relation,
        "passage_relation": passage_relation,
        "reason": reason,
        "nli_premise": premises[0],
        "nli_premises": premises,
        "claim_subject": claim_subject,
        "matched_subject": matched_subject,
        "subject_match": subject_match,
    }


def _assess_relevance(claim: str, passage: str) -> dict:
    """Classify relevant relations and retain every matching fact statement."""
    claim_statements = _relation_statements(claim)
    passage_statements = _relation_statements(passage)
    if len(claim_statements) != 1:
        return _relevance_result(
            "unresolved", None, None,
            "Claim subject or supported relation could not be identified confidently.",
            passage,
        )

    claim_statement = claim_statements[0]
    claim_subject = claim_statement["subject"]
    claim_relation = claim_statement["relation"]
    if not passage_statements:
        return _relevance_result(
            "unresolved", claim_relation, None,
            "Passage subject or supported relation could not be identified confidently.",
            passage,
        )

    prior_statements = []
    same_subject_other_relation = False
    same_relation_wrong_subject = False
    unresolved_subject = False
    relevant_premises = []
    relevant_subjects = []
    scope_mismatch_premises = []
    scope_mismatch_subjects = []
    unresolved_scope_premises = []
    unresolved_scope_subjects = []
    same_subjects = []

    for statement in passage_statements:
        prior_text = statement["prior_text"]
        passage_subject = _resolved_passage_subject(
            statement, prior_statements, prior_text, claim_subject
        )
        comparison_claim_subject = _resolved_claim_subject(
            claim_subject, statement["subject"], prior_statements, prior_text
        )
        if passage_subject is None or comparison_claim_subject is None:
            unresolved_subject = True
        elif _subjects_match(comparison_claim_subject, passage_subject):
            if statement["relation"] == claim_relation:
                focused = _focused_nli_premise(
                    statement, passage_subject, claim_subject
                )
                if claim_relation == "CAPACITY":
                    scope = _compare_capacity_date_scope(claim_statement, statement)
                    if scope == "mismatch":
                        scope_mismatch_premises.append(focused)
                        scope_mismatch_subjects.append(passage_subject)
                        prior_statements.append(statement)
                        continue
                    if scope == "unresolved":
                        unresolved_scope_premises.append(focused)
                        unresolved_scope_subjects.append(passage_subject)
                        prior_statements.append(statement)
                        continue
                relevant_premises.append(focused)
                relevant_subjects.append(passage_subject)
            else:
                same_subject_other_relation = True
                same_subjects.append(passage_subject)
        elif statement["relation"] == claim_relation:
            same_relation_wrong_subject = True

        prior_statements.append(statement)

    if relevant_premises:
        return _relevance_result(
            "relevant", claim_relation, claim_relation,
            "Subject and factual relation match; object values are not required to match.",
            passage, relevant_premises, claim_subject, relevant_subjects[0], True,
        )
    if scope_mismatch_premises:
        return _relevance_result(
            "scope_mismatch", claim_relation, claim_relation,
            "The subject and relation match, but the passage's explicit date differs from the claim's date.",
            passage, scope_mismatch_premises, claim_subject, scope_mismatch_subjects[0], True,
        )
    if unresolved_scope_premises:
        return _relevance_result(
            "unresolved", claim_relation, claim_relation,
            "The capacity relation matches, but its date scope could not be resolved without guessing.",
            passage, unresolved_scope_premises, claim_subject, unresolved_scope_subjects[0], True,
        )
    if same_subject_other_relation:
        return _relevance_result(
            "irrelevant", claim_relation, "different relation",
            "The subject matches, but the passage describes a different factual relation.",
            passage, claim_subject=claim_subject,
            matched_subject=same_subjects[0], subject_match=True,
        )
    if same_relation_wrong_subject:
        return _relevance_result(
            "irrelevant", claim_relation, claim_relation,
            "The passage relation matches, but its subject is a different entity.",
            passage, claim_subject=claim_subject, subject_match=False,
        )
    if unresolved_subject:
        return _relevance_result(
            "unresolved", claim_relation, None,
            "A pronoun antecedent or subject match could not be resolved within the chunk.",
            passage, claim_subject=claim_subject,
        )
    return _relevance_result(
        "irrelevant", claim_relation, "different relation",
        "The passage does not state the claim's factual relation about the same subject.",
        passage, claim_subject=claim_subject,
    )


def assess_claim_relevance(claim: str, passage: str) -> dict:
    """Return the existing relation-aware relevance assessment for a pair."""
    if not isinstance(claim, str) or not isinstance(passage, str):
        raise TypeError("claim and passage must be strings")
    return _assess_relevance(claim, passage)


def subjects_match(left: str, right: str) -> bool:
    """Compare entity subjects using the retriever's existing alias rules."""
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    return _subjects_match(left, right)


def _validate_relevance_threshold(value: float | None) -> float | None:
    """Validate an optional [0, 1] eligibility threshold."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("relevance_threshold must be a number between 0 and 1, or None")
    value = float(value)
    if not 0.0 <= value <= 1.0 or value != value or value in (float("inf"), float("-inf")):
        raise ValueError("relevance_threshold must be a finite number between 0 and 1")
    return value


def _claim_term_coverage(claim_vector, chunk_vector) -> float:
    """Return the share of claim TF-IDF weight whose terms occur in a chunk."""
    total_weight = sum(float(weight) for weight in claim_vector.data)
    if total_weight <= 0.0:
        return 0.0

    chunk_terms = set(chunk_vector.indices)
    covered_weight = sum(
        float(weight)
        for term_index, weight in zip(claim_vector.indices, claim_vector.data)
        if term_index in chunk_terms
    )
    return min(1.0, max(0.0, covered_weight / total_weight))


def _validate_text_list(values: list[str], name: str) -> None:
    """Validate a list of non-empty strings used by the retrieval API."""
    if not isinstance(values, list):
        raise TypeError(f"{name} must be a list of strings")
    for index, value in enumerate(values):
        if not isinstance(value, str):
            raise TypeError(f"{name}[{index}] must be a string")
        if not value.strip():
            raise ValueError(f"{name}[{index}] must not be empty or whitespace-only")


def retrieve_evidence(
    claims: list[str],
    chunks: list[str],
    top_k: int = 3,
    *,
    relevance_threshold: float | None = None,
) -> list[dict]:
    """Retrieve the most textually similar reference chunks for each claim.

    Results preserve input claim order. Each item has the shape
    ``{"claim": str, "evidence": [{"text": str, "similarity": float,
    "rank": int, "claim_term_coverage": float, "relevance_score": float,
    "relevance_status": str, "eligible": bool, "reason": str}, ...]}``.
    Similarity is lexical TF-IDF
    cosine similarity; it does not determine whether a claim is true or
    supported. Eligibility is relation-aware. ``relevance_threshold`` remains
    accepted for compatibility and is reported through ``threshold_passed`` as
    a diagnostic only; it does not determine eligibility.
    """
    _validate_text_list(claims, "claims")
    _validate_text_list(chunks, "chunks")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    relevance_threshold = _validate_relevance_threshold(relevance_threshold)

    if not claims:
        return []
    if not chunks:
        return [{"claim": claim, "evidence": []} for claim in claims]

    results = [{"claim": claim, "evidence": []} for claim in claims]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    try:
        chunk_vectors = vectorizer.fit_transform(chunks)
    except ValueError as exc:
        # A list of punctuation-only chunks has no terms for TF-IDF to learn.
        if "empty vocabulary" not in str(exc).lower():
            raise
        return results

    claim_vectors = vectorizer.transform(claims)
    similarities = cosine_similarity(claim_vectors, chunk_vectors)

    for claim_index, claim_scores in enumerate(similarities):
        ranked = sorted(
            enumerate(claim_scores),
            key=lambda item: (-float(item[1]), item[0]),
        )
        positive = [
            (chunk_index, float(score))
            for chunk_index, score in ranked
            if score > 0.0
        ][:top_k]
        claim_vector = claim_vectors.getrow(claim_index)
        evidence = []
        for rank, (chunk_index, score) in enumerate(positive, start=1):
            similarity = min(1.0, max(0.0, score))
            coverage = _claim_term_coverage(
                claim_vector,
                chunk_vectors.getrow(chunk_index),
            )
            relevance_score = max(similarity, coverage)

            relevance = _assess_relevance(claims[claim_index], chunks[chunk_index])
            eligible = relevance["status"] == "relevant"

            evidence.append({
                "text": chunks[chunk_index],
                "nli_premise": relevance["nli_premise"],
                "nli_premises": relevance["nli_premises"],
                "similarity": similarity,
                "rank": rank,
                "claim_term_coverage": coverage,
                "relevance_score": relevance_score,
                "eligible": eligible,
                "relevance_status": relevance["status"],
                "claim_relation": relevance["claim_relation"],
                "passage_relation": relevance["passage_relation"],
                "claim_subject": relevance["claim_subject"],
                "matched_subject": relevance["matched_subject"],
                "subject_match": relevance["subject_match"],
                "reason": relevance["reason"],
                "threshold_passed": (
                    None if relevance_threshold is None
                    else relevance_score >= relevance_threshold
                ),
            })
        results[claim_index]["evidence"] = evidence

    return results
