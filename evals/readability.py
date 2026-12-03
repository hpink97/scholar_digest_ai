"""Flesch-Kincaid grade level of an answer: a rough, dependency-free readability check."""

import re


def _syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word.lower())
    n = len(groups) - (word.lower().endswith("e") and len(groups) > 1)
    return max(1, n)


def fk_grade(markdown: str) -> float:
    """US school grade needed to read the text. Markdown, citations and quotes are stripped;
    bullets and headings count as sentences."""
    text = re.sub(r"\[\d+\]|[*_#>`]", " ", markdown)
    text = re.sub(r'"[^"]{40,}"', " ", text)  # long quotes are the paper's words, not ours
    sentences = [s for s in re.split(r"[.!?]+\s|\n+", text) if re.search(r"[A-Za-z]", s)]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not sentences or not words:
        return 0.0
    syllables = sum(_syllables(w) for w in words)
    return 0.39 * len(words) / len(sentences) + 11.8 * syllables / len(words) - 15.59
