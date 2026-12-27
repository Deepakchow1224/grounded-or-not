"""Lightweight, conservative extraction of factual-looking answer claims."""

import re

from input_validation import validate_answer_text

_ABBREVIATIONS = (
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "vs", "etc",
    "e.g", "i.e", "U.S", "U.K",
)
_SOCIAL_STATEMENTS = {
    "hello", "hello there", "hi", "hi there", "hey", "hey there",
    "good morning", "good afternoon", "good evening", "thanks", "thank you",
    "thanks for reading", "thank you for reading", "goodbye", "bye",
    "best regards", "regards", "sincerely", "that's all", "that is all",
}
_COMMAND_STARTS = {
    "please", "let", "consider", "imagine", "remember", "note", "see",
    "read", "look", "refer", "check", "use", "take", "make", "open",
    "go", "visit", "try", "contact", "tell", "choose", "select", "click",
}
_SUBJECT_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "there", "who", "which", "what",
}
_AUXILIARIES = {
    "am", "is", "are", "was", "were", "be", "been", "being", "has",
    "have", "had", "do", "does", "did", "can", "could", "may", "might",
    "must", "shall", "should", "will", "would",
}
_COMMON_VERBS = {
    "add", "agree", "appear", "become", "begin", "build", "cause", "change",
    "contain", "create", "decrease", "depend", "describe", "develop", "differ",
    "find", "follow", "generate", "give", "grow", "include", "increase", "influence",
    "lead", "live", "make", "mean", "occur", "offer", "produce", "provide",
    "reach", "reduce", "remain", "represent", "require", "result", "run", "say",
    "show", "start", "support", "take", "use", "work",
}


def _split_sentences(answer: str) -> list[str]:
    """Split text at sentence punctuation and line breaks, protecting common abbreviations."""
    protected = answer
    marker = "\u0000"
    for abbreviation in sorted(_ABBREVIATIONS, key=len, reverse=True):
        protected = re.sub(
            rf"(?i)\b{re.escape(abbreviation)}\.",
            lambda match: match.group(0)[:-1] + marker,
            protected,
        )
    protected = re.sub(r"\b([A-Z])\.", rf"\1{marker}", protected)
    parts = re.split(r"(?<=[.!?])[\"'’”\)]*\s+|[\r\n]+", protected)
    return [part.replace(marker, ".").strip() for part in parts if part.strip()]


def _is_social_statement(sentence: str) -> bool:
    """Return whether a sentence is an obvious standalone greeting or closing."""
    normalized = re.sub(r"[.!?,;:]+$", "", sentence.strip()).casefold()
    return normalized in _SOCIAL_STATEMENTS


def _is_command(sentence: str) -> bool:
    """Conservatively identify direct commands by their opening word."""
    words = re.findall(r"[\w']+", sentence.casefold())
    return bool(words and words[0] in _COMMAND_STARTS)


def _looks_like_subject_predicate(clause: str) -> bool:
    """Heuristically check for an explicit subject and a likely predicate."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*|\d+(?:\.\d+)?", clause)
    if len(words) < 2:
        return False
    lower_words = [word.casefold() for word in words]

    subject_index = None
    for index, word in enumerate(words[:-1]):
        if lower_words[index] in _SUBJECT_PRONOUNS:
            subject_index = index
            break
        if word[0].isupper() or lower_words[index] in {"a", "an", "the", "each", "every", "many", "some"}:
            subject_index = index
            break
    if subject_index is None:
        return False

    predicate_words = lower_words[subject_index + 1 :]
    return any(
        word in _AUXILIARIES
        or word in _COMMON_VERBS
        or word.endswith(("ed", "ing"))
        or (len(word) > 3 and word.endswith("s"))
        for word in predicate_words
    )


def _split_compound_claim(sentence: str) -> list[str]:
    """Split only conjunctions that appear to join two independent clauses."""
    pattern = re.compile(r"\s+(and|but|while)\s+", re.IGNORECASE)
    for match in pattern.finditer(sentence):
        left = sentence[: match.start()].rstrip(" ,;:")
        right = sentence[match.end() :].strip()
        if _looks_like_subject_predicate(left) and _looks_like_subject_predicate(right):
            left_claims = _split_compound_claim(left)
            right_claims = _split_compound_claim(right)
            return left_claims + right_claims
    return [sentence.strip()]


def _is_candidate_claim(sentence: str) -> bool:
    """Filter explicit questions and commands, retaining uncertain assertions."""
    return not sentence.rstrip().endswith("?") and not _is_command(sentence)


def extract_claims(answer: str) -> list[str]:
    """Extract factual-looking claims while retaining their original wording.

    The function uses conservative sentence and clause heuristics. It filters
    obvious standalone greetings/closings, questions, and direct commands, but
    retains predictions, uncertainty, and belief statements for later review.
    """
    answer = validate_answer_text(answer)
    claims = []
    for sentence in _split_sentences(answer):
        if _is_social_statement(sentence) or not _is_candidate_claim(sentence):
            continue
        claims.extend(_split_compound_claim(sentence))
    return claims
