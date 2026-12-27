"""Sentence-based text chunking for reference documents."""

import re

_ABBREVIATIONS = (
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "vs", "etc",
    "e.g", "i.e", "U.S", "U.K",
)


def _split_sentences(text: str) -> list[str]:
    """Split at sentence punctuation while preserving closers and line wraps."""
    # A line break can be a layout wrap rather than a sentence boundary.
    protected = re.sub(r"\s*[\r\n]+\s*", " ", text)
    marker = "\u0000"

    # Protect periods in common abbreviations and initials before splitting.
    for abbreviation in sorted(_ABBREVIATIONS, key=len, reverse=True):
        def replace_abbreviation(match: re.Match[str]) -> str:
            token = match.group(0)
            # "etc." often ends a sentence; keep that period when the next
            # non-space character begins a likely new sentence.
            if abbreviation.casefold() == "etc":
                following = protected[match.end() :]
                if re.match(r"\s+[A-Z\"'“‘(]", following):
                    return token
            return token[:-1] + marker

        protected = re.sub(
            rf"(?i)\b{re.escape(abbreviation)}\.",
            replace_abbreviation,
            protected,
        )
    protected = re.sub(r"\b([A-Z])\.", rf"\1{marker}", protected)
    protected = re.sub(r"(?<=\d)\.(?=\d)", marker, protected)

    parts = re.split(r"(?<=[.!?][\"'’”’\)\]\}])\s+|(?<=[.!?])\s+", protected)
    return [part.replace(marker, ".").strip() for part in parts if part.strip()]


def chunk_text(reference_text: str, chunk_size: int = 3, overlap: int = 1) -> list[str]:
    """Group reference text into overlapping chunks of complete sentences.

    Sentence contents, including punctuation, are preserved. Whitespace
    between sentences in each returned chunk is normalized to one space.
    """
    if not isinstance(reference_text, str):
        raise TypeError("reference_text must be a string")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = _split_sentences(reference_text)
    if not sentences:
        return []

    step = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(sentences):
        end = min(start + chunk_size, len(sentences))
        chunks.append(" ".join(sentences[start:end]))
        if end == len(sentences):
            break
        start += step
    return chunks
