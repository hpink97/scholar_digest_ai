"""Loads the eval cases from evals/cases.yaml (edit them there) and checks them: a typo in a
field, level, paper key or guard label is an error, not a silently skipped check."""

from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic_evals import Case

from scholar_digest.agent import Scope
from scholar_digest.audience import AUDIENCES
from scholar_digest.paper import Paper, Section

FILE = Path(__file__).with_name("cases.yaml")


class CaseInput(BaseModel):
    paper: str | Paper  # identifier to load, or a synthetic paper
    question: str
    level: str = "undergrad"
    extra_dois: list[str] = []


class SyntheticPaper(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    abstract: str
    sections: list[Section]

    def paper(self) -> Paper:
        abstract = Section(id="abstract", heading="Abstract", text=self.abstract)
        return Paper(
            title=self.title,
            abstract=self.abstract,
            sections=[abstract, *self.sections],
            license="CC BY",
        )


class CaseSpec(BaseModel):
    """One case as written in cases.yaml."""

    model_config = ConfigDict(extra="forbid")
    name: str
    tests: str
    paper: str
    question: str
    level: str = "undergrad"
    must_mention: list[str] = []
    research: bool | Literal["either"] = False  # YAML reads yes/no as true/false
    figure: bool = False
    guard: Literal[get_args(Scope)] | None = None  # type: ignore[valid-type]
    why_care: bool | None = None
    standing: str | None = None

    @field_validator("level")
    @classmethod
    def _known_level(cls, v: str) -> str:
        if v not in AUDIENCES:
            raise ValueError(f"unknown level {v!r}; one of {', '.join(AUDIENCES)}")
        return v


def case(
    name,
    paper,
    question,
    tests,
    *,
    level="undergrad",
    must_mention=(),
    expects_research=False,
    expects_figure=False,
    guard=None,
    why_care=None,
    summary=None,
    standing=None,
):
    """A pydantic-evals Case. expects_research: True/False, or None when either is fine.
    why_care defaults to True only for the summary question."""
    return Case(
        name=name,
        inputs=CaseInput(paper=paper, question=question, level=level),
        metadata={
            "tests": tests,
            "must_mention": list(must_mention),
            "expects_research": expects_research,
            "expects_figure": expects_figure,
            "guard": guard,
            "why_care": (question == summary) if why_care is None else why_care,
            "standing": standing,
        },
    )


def load(path: Path = FILE) -> tuple[str, dict[str, str | Paper], list[Case]]:
    data = yaml.safe_load(path.read_text())
    papers = {
        key: p if isinstance(p, str) else SyntheticPaper(**p).paper()
        for key, p in data["papers"].items()
    }
    specs = [CaseSpec(**c) for c in data["cases"]]
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate case names in {path.name}")
    for s in specs:
        if s.paper not in papers:
            raise ValueError(f"case {s.name}: unknown paper {s.paper!r}")
    cases = [
        case(
            s.name,
            papers[s.paper],
            s.question,
            s.tests,
            level=s.level,
            must_mention=s.must_mention,
            expects_research=None if s.research == "either" else s.research,
            expects_figure=s.figure,
            guard=s.guard,
            why_care=s.why_care,
            summary=data["summary"],
            standing=s.standing,
        )
        for s in specs
    ]
    return data["canary"], papers, cases


CANARY, PAPERS, CASES = load()
