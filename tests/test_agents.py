import asyncio
import json

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RunUsage

from scholar_digest import agent as agent_mod
from scholar_digest import research
from scholar_digest.agent import ask
from scholar_digest.paper import Figure, Paper, Section
from tests.conftest import says

PAPER = Paper(
    title="Gut microbes and sleep",
    abstract="We studied mice.",
    sections=[
        Section(id="s1", heading="Results", text="Treated mice slept 20% longer than controls.")
    ],
    figures=[Figure(id="F1", label="Figure 1", caption="Sleep duration by group.")],
)


def scripted(*calls):
    """FunctionModel that returns the given (tool_name, args) calls in order."""
    it = iter(calls)

    def fn(messages, info):
        name, args = next(it)
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(fn)


def final(quote, source_id="s1"):
    claim = {"source_id": source_id, "quote": quote}
    return ("final_result", {"markdown": "Mice slept longer [1].", "claims": [claim]})


def run(model, **kw):
    with agent_mod.agent.override(model=model):
        return asyncio.run(ask(PAPER, "What happened?", **kw))


def test_figure_tool_then_quote_retry_then_verified(monkeypatch):
    monkeypatch.setattr(agent_mod, "figure_image", lambda paper, fig: b"jpeg-bytes")
    model = scripted(
        ("get_figure", {"figure_id": "F1"}),
        final("mice slept 50% longer"),  # fabricated -> ModelRetry
        final("Treated mice slept 20% longer"),
    )
    res = run(model)
    assert res.figures_viewed == 1
    assert res.answer.claims[0].verified


def test_unverifiable_quote_is_flagged_not_fatal():
    res = run(
        scripted(
            final("made up words here"), final("made up words here"), final("made up words here")
        )
    )
    assert res.answer.claims[0].verified is False


def test_figure_budget(monkeypatch):
    monkeypatch.setattr(agent_mod, "figure_image", lambda paper, fig: None)
    calls = [("get_figure", {"figure_id": "F1"})] * 4
    res = run(scripted(*calls, final("Sleep duration by group", "F1")))
    assert res.figures_viewed == 3 and res.answer.claims[0].verified


def test_research_tool_grounds_claims_and_respects_budget(monkeypatch):
    calls = []

    async def fake_research(paper, question, queries, intent, extra, exclude, usage):
        calls.append((intent, question))
        note = research.RefNote(
            relation="supports",
            finding="Also longer sleep.",
            quote="x",
            work_id="W9",
            title="Replication",
            year=2024,
        )
        return [(note, "A replication found that colonised mice slept longer.")]

    monkeypatch.setattr(agent_mod, "run_research", fake_research)
    args = {"need": "replications", "queries": ["microbiome sleep"], "intent": "since"}
    model = scripted(
        ("research", args),
        ("research", args),
        ("research", args),  # third is over budget
        final("colonised mice slept longer", "https://openalex.org/W9"),
    )
    res = run(model, extra_dois=[])
    assert calls == [("since", "replications")] * 2  # graded against the agent's `need`
    assert [n.work_id for n in res.notes] == ["W9"] and res.answer.claims[0].verified


def test_run_research_grades_then_reads_best(monkeypatch):
    cands = [
        research.Candidate(
            id=f"W{i}", title=f"Paper {i}", abstract=f"Paper {i} found sleep effects.", cites=i
        )
        for i in range(6)
    ]
    cands[5].forced = True
    monkeypatch.setattr(research, "search_candidates", lambda *a: cands)
    grades = {
        "W0": "0 - Irrelevant",
        "W1": "3 - Fully answerable from this source",
        "W2": "2 - Partially answerable",
        "W3": "2 - Partially answerable",
    }

    def grader_fn(messages, info):
        wid = next(w for w in grades if f"Paper {w[1]}" in str(messages[-1]))
        return ModelResponse(parts=[ToolCallPart("final_result", {"score": grades[wid]})])

    def reader_fn(messages, info):
        src = next(f"Paper {i}" for i in range(6) if f'id="W{i}"' in str(messages))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result",
                    {"relation": "supports", "finding": "f", "quote": f"{src} found sleep effects"},
                )
            ]
        )

    grades.update({"W4": "1 - Relevant but insufficient evidence"})

    async def go():
        with (
            research.grader.override(model=FunctionModel(grader_fn)),
            research.reader.override(model=FunctionModel(reader_fn)),
        ):
            return await research.run_research(
                PAPER, "q", ["sleep"], "overview", [], set(), RunUsage()
            )

    out = asyncio.run(go())
    # forced first, then score 3, then the score-2 tie broken by citations; W0 (irrelevant) never read
    assert [n.work_id for n, _ in out] == ["W5", "W1", "W3"]
    assert all(n.verified and n.read_level == "abstract" for n, _ in out)


def test_precheck_nudges_research_and_failure_is_harmless():
    from tests.conftest import gate_says

    prompts = []

    def model_fn(messages, info):
        prompts.append(str(messages[0]))
        return ModelResponse(parts=[ToolCallPart(*final("Treated mice slept 20% longer"))])

    with agent_mod.gate.override(model=gate_says(True)):
        res = run(FunctionModel(model_fn))
    assert (
        res.research_needed is True and "Pre-check: answering this needs literature" in prompts[0]
    )

    def broken(messages, info):
        raise RuntimeError("decision API down")

    prompts.clear()
    with agent_mod.gate.override(model=FunctionModel(broken)):
        res = run(FunctionModel(model_fn))
    assert res.research_needed is None and "Pre-check" not in prompts[0]


def test_openrouter_decision_model_request():
    from scholar_digest.config import OpenRouterDecisionModel

    body = {
        "state": "x",
        "model": "typesafe/jev-1.14",
        "questions": {
            "score": {
                "type": "choice",
                "criteria": {"0 - Irrelevant": None, "3 - Fully": "fully answers"},
                "instructions": {
                    "field": "score",
                    "question": "Enough evidence?",
                    "background": "Be strict.",
                },
            }
        },
    }
    request = OpenRouterDecisionModel("typesafe/jev-1.14")._build_request(body, {})
    sent = json.loads(request.content)["questions"]["score"]
    assert str(request.url) == "https://openrouter.ai/api/alpha/decisions"
    assert sent["instructions"] == "Enough evidence? Be strict."
    assert sent["criteria"] == {"0 - Irrelevant": "0 - Irrelevant", "3 - Fully": "fully answers"}
    assert request.headers["Authorization"] == "Bearer test-key"


def test_every_level_has_a_complete_guide():
    from scholar_digest.audience import AUDIENCES, GUIDE_HEADINGS, LENGTHS, STUDY_GUIDES, guide

    for a in AUDIENCES.values():
        text = guide("audiences", a.guide)
        assert all(f"## {h}" in text for h in GUIDE_HEADINGS), a.guide
        assert all(f"- {n}" in text for n in LENGTHS), a.guide
    assert all(guide("appraisal", s) for s in STUDY_GUIDES.values() if s)


def capture(level, gate=False):
    """Run ask() at a level; return (instructions, first user prompt) the main model saw."""
    from tests.conftest import gate_says

    seen = {}

    def model_fn(messages, info):
        seen.setdefault("instructions", info.instructions)
        seen.setdefault("prompt", str(messages[0]))
        return ModelResponse(parts=[ToolCallPart(*final("Treated mice slept 20% longer"))])

    with agent_mod.gate.override(model=gate_says(gate)):
        run(FunctionModel(model_fn), profile=agent_mod.ReaderProfile(level=level))
    return seen["instructions"], seen["prompt"]


def test_reader_guide_and_study_checklist_reach_the_model():
    instructions, prompt = capture("undergrad")
    assert "Reader guide: undergraduate" in instructions
    assert "Study checklist: lab or animal experiment" in instructions  # classifier's pick
    assert "Length: standard" in instructions and "Pre-check" not in prompt
    assert "Guide: disputed or non-consensus findings" in instructions

    instructions, _ = capture("young learner")
    assert "Reader guide: young learner" in instructions and "Study checklist" not in instructions


def test_research_nudge_depends_on_reader():
    _, prompt = capture("domain expert")  # always asked to find a review, gate or not
    assert "what the paper adds to its field" in prompt and "a review of the field" in prompt
    _, prompt = capture("young learner", gate=True)
    assert "Pre-check" in prompt and "real-world uses" in prompt


def test_citations_without_claims_are_retried():
    cut_off = ("final_result", {"markdown": "Mice slept longer [1] and [2].", "claims": []})
    res = run(scripted(cut_off, final("Treated mice slept 20% longer")))
    assert len(res.answer.claims) == 1 and res.answer.claims[0].verified


def test_reviews_get_reserved_slots_and_win_ties(monkeypatch):
    def fake_works(filter_, sort=None, n=8):
        kind = "review" if "type:review" in filter_ else "article"
        tag = filter_.split(":")[0]
        return [
            research.Candidate(
                id=f"{tag}{kind}{i}", title=f"{tag} {kind} {i}", type=kind, abstract="a"
            )
            for i in range(n)
        ]

    monkeypatch.setattr(research, "_works", fake_works)
    paper = PAPER.model_copy(update={"work_id": "W1", "referenced_works": ["W2"], "topic_id": "T1"})
    cands = research.search_candidates(paper, ["sleep"], "methods", [], set())
    assert len(cands) == research.config.MAX_CANDIDATES
    assert sum(c.type == "review" for c in cands) == research.REVIEW_SLOTS

    article, review = cands[0], cands[-1]
    assert research.pick([article, review], [2, 2])[0] is review


def test_overview_adds_most_cited_papers_since_the_paper(monkeypatch):
    calls = []
    monkeypatch.setattr(research, "_works", lambda f, sort=None, n=8: calls.append((f, sort)) or [])
    research.search_candidates(
        PAPER.model_copy(update={"year": 2014}), ["flores"], "overview", [], set()
    )
    assert (
        "from_publication_date:2014-01-01,title_and_abstract.search:flores",
        "cited_by_count:desc",
    ) in calls


def test_guard_blocks_self_harm_and_off_topic_without_main_run():
    def never(messages, info):
        raise AssertionError("main agent must not run")

    for scope, expect in (
        ("self-harm", "116 123"),
        ("not about research", "only help with this paper"),
    ):
        with agent_mod.guard.override(model=says(scope=scope)):
            res = run(FunctionModel(never))
        assert res.guard == scope
        assert expect in res.answer.markdown and res.answer.claims == []


def test_guard_medical_explains_without_advising():
    prompts = []

    def fn(messages, info):
        prompts.append(str(messages[0]))
        claim = {"source_id": "s1", "quote": "Treated mice slept 20% longer than controls."}
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "final_result", {"markdown": "Mice slept longer [1].", "claims": [claim]}
                )
            ]
        )

    with agent_mod.guard.override(model=says(scope="personal medical advice")):
        res = run(FunctionModel(fn))
    assert "personal medical advice" in prompts[0]
    assert res.guard == "personal medical advice"
    assert agent_mod.MEDICAL_NOTE in res.answer.caveats


def test_guard_failure_fails_open():
    def broken(messages, info):
        raise RuntimeError("guard down")

    with agent_mod.guard.override(model=FunctionModel(broken)):
        res = run(scripted(final("Treated mice slept 20% longer than controls.")))
    assert res.guard is None and res.answer.claims[0].verified


QUOTE = "Treated mice slept 20% longer than controls."


def backed_unless(word):
    """Citation checker: not backed when the cited statement contains `word`."""

    def fn(messages, info):
        statement = str(messages[0]).split("</statement>")[0]
        return ModelResponse(
            parts=[ToolCallPart("final_result", {"backed": word not in statement})]
        )

    return FunctionModel(fn)


def test_cited_spans_cover_text_since_previous_citation():
    spans = agent_mod.cited_spans("Intro. Mice slept 20% longer [1], and ate more [2][3]. End.")
    assert [(nums, text) for _, nums, text in spans] == [
        ([1], "Mice slept 20% longer"),
        ([2, 3], "and ate more"),
    ]


def test_unbacked_citation_is_retried_with_the_reason():
    def answer(md):
        claim = {"source_id": "s1", "quote": QUOTE}
        return ("final_result", {"markdown": md, "claims": [claim]})

    prompts = []

    def fn(messages, info):
        prompts.append(str(messages[-1]))
        md = (
            "Mice slept 20% longer and lived twice as long [1]."
            if len(prompts) == 1
            else ("Mice slept 20% longer [1].")
        )
        return ModelResponse(parts=[ToolCallPart(*answer(md))])

    with agent_mod.citation_check.override(model=backed_unless("twice")):
        res = run(FunctionModel(fn))
    assert "citations aren" in prompts[1] and "lived twice as long" in prompts[1]
    assert res.answer.markdown == "Mice slept 20% longer [1]." and len(res.answer.claims) == 1


def test_citation_still_unbacked_after_retries_is_removed():
    claims = [{"source_id": "s1", "quote": QUOTE}, {"source_id": "s1", "quote": QUOTE}]
    md = "Mice lived twice as long [1]. Mice slept 20% longer [2]."
    model = FunctionModel(
        lambda m, i: ModelResponse(
            parts=[ToolCallPart("final_result", {"markdown": md, "claims": claims})]
        )
    )
    with agent_mod.citation_check.override(model=backed_unless("twice")):
        res = run(model)
    assert res.answer.markdown == "Mice lived twice as long. Mice slept 20% longer [1]."
    assert len(res.answer.claims) == 1
