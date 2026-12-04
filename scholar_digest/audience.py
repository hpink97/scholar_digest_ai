# scholar_digest/audience.py
"""Reader levels and the guides ("skills") that tell the main agent how to answer for each.

Guides are markdown files in skills/, picked by code: the level is chosen by the user and the
study type by a cheap classifier, so the model never has to decide what to load. The
disputed-findings guide goes to every run: whether a paper is disputed is only known after research."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

SKILLS = Path(__file__).parent / "skills"
LENGTHS = ("brief", "standard", "detailed")
GUIDE_HEADINGS = (
    "Who they are",
    "What they care about",
    "Language",
    "Answer shape",
    "Leave out",
    "Caveats",
    "Research focus",
    "Example opening",
)


@dataclass(frozen=True)
class Audience:
    blurb: str  # one line for the UI and --help
    guide: str  # file stem in skills/audiences/
    max_grade: float | None  # Flesch-Kincaid ceiling, checked by the evals
    field_context: bool  # always look for a review: the reader wants what the paper adds
    appraise: bool  # gets the study-type checklist
    research_focus: str  # what to ask other papers for, used in the research nudge


AUDIENCES = {
    "young learner": Audience(
        "Ages 8-12: what they found and why it's cool or useful",
        "young-learner",
        6,
        False,
        False,
        "real-world uses or why it matters in everyday life",
    ),
    "high school": Audience(
        "School science: plain words, real-world uses, how sure we are",
        "high-school",
        10,
        False,
        False,
        "real-world applications and why it matters",
    ),
    "general reader": Audience(
        "Adults without a science background: what it means and how much to trust it",
        "general-reader",
        10,
        False,
        False,
        "real-world impact, and whether other studies agree",
    ),
    "undergrad": Audience(
        "Science students: concepts, methods, where it fits, main limitations",
        "undergrad",
        14,
        False,
        True,
        "background on the field this paper builds on",
    ),
    "other-field scientist": Audience(
        "Researchers from another field: what's new, why it works, how far to trust it",
        "other-field-scientist",
        16,
        True,
        True,
        "a review of the field, to say what this paper adds",
    ),
    "domain expert": Audience(
        "Specialists: contribution vs prior work, methods, limitations, open questions",
        "domain-expert",
        None,
        True,
        True,
        "a review of the field and later work, to say what this paper adds",
    ),
}

StudyType = Literal[
    "clinical trial",
    "observational study of people",
    "lab or animal experiment",
    "measurement or observation of the physical world",
    "computational model, software or machine learning",
    "theory or mathematical proof",
    "review or meta-analysis",
    "other",
]
STUDY_GUIDES: dict[str, str | None] = {
    "clinical trial": "clinical-trial",
    "observational study of people": "observational-people",
    "lab or animal experiment": "lab-animal",
    "measurement or observation of the physical world": "measurement",
    "computational model, software or machine learning": "computational-ml",
    "theory or mathematical proof": "theory-proof",
    "review or meta-analysis": "review-meta",
    "other": None,
}


def audience(level: str) -> Audience:
    if level not in AUDIENCES:
        raise ValueError(f"Unknown level {level!r}; choose from {', '.join(AUDIENCES)}")
    return AUDIENCES[level]


@cache
def guide(kind: Literal["audiences", "appraisal", "standing"], stem: str) -> str:
    return (SKILLS / kind / f"{stem}.md").read_text(encoding="utf-8").strip()
