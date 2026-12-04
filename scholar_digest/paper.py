# scholar_digest/paper.py
"""Typed paper model and quote grounding shared by ingestion, agents and evals."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field


class Section(BaseModel):
    id: str
    heading: str
    text: str


class Figure(BaseModel):
    id: str
    label: str = ""
    caption: str = ""
    mentions: list[str] = []  # in-text sentences that cite the figure
    image_url: str | None = None  # JATS papers
    page: int | None = None  # PDF papers: 1-based page holding the caption


class Paper(BaseModel):
    title: str
    doi: str | None = None
    authors: str = ""
    abstract: str = ""
    sections: list[Section] = []
    figures: list[Figure] = []
    license: str | None = None
    source: Literal["jats", "pdf", "upload"] = "jats"
    pdf_bytes: bytes | None = Field(default=None, exclude=True, repr=False)
    # Filled from OpenAlex at load time (scholar_digest.research.enrich).
    work_id: str | None = None
    year: int | None = None
    referenced_works: list[str] = []
    topic_id: str | None = None  # OpenAlex primary topic, e.g. T10181: used to find reviews
    is_retracted: bool = False

    def text_for(self, source_id: str) -> str | None:
        for s in self.sections:
            if s.id == source_id:
                return s.text
        for f in self.figures:
            if f.id == source_id:
                return " ".join([f.label, f.caption, *f.mentions])
        return None

    def full_text(self) -> str:
        return "\n\n".join(f"[{s.id}] {s.heading}\n{s.text}" for s in self.sections)

    def figure_list(self) -> str:
        return "\n".join(f"[{f.id}] {f.label} {f.caption[:200]}" for f in self.figures)

    def outline(self) -> str:
        lines = [f"[{s.id}] {s.heading} ({len(s.text.split())} words)" for s in self.sections]
        return "\n".join(lines)

    @property
    def figures_displayable(self) -> bool:
        """Only reproduce figures from openly licensed papers or the user's own upload."""
        lic = (self.license or "").lower().replace(" ", "")
        return self.source == "upload" or "creativecommons" in lic or lic.startswith("cc")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # PDF line-break hyphenation
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def quote_in(quote: str, source: str | None) -> bool:
    """True if every '...'-separated piece of the quote appears verbatim (modulo
    case, punctuation and whitespace) in the source, and the quote has >= 3 words."""
    if not source:
        return False
    src = normalise(source)
    pieces = [normalise(p) for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    return sum(len(p.split()) for p in pieces) >= 3 and all(p in src for p in pieces)
