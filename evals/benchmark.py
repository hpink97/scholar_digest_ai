"""Component benchmark: which model should grade candidates, run the research pre-check, pick
the study type, screen questions (guard), read references and judge evals?

    uv run --group evals python -m evals.benchmark            # all roles (real API calls)
    uv run --group evals python -m evals.benchmark --smoke    # one item per model and role

Every candidate gets the same production prompts (research.grader / reader, agent.gate), the
same token caps and the same retries. Writes evals/results/benchmark-<date>.{md,json}.
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import dotenv
import httpx
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.exceptions import OutputTokenLimitExceeded

from evals.benchmark_data import GATE, GUARD, GUARD_EXTRA, PAPERS, STUDY_EXTRA
from scholar_digest import config
from scholar_digest.agent import classifier, gate, gate_prompt, guard, load, study_prompt
from scholar_digest.paper import Paper, quote_in
from scholar_digest.research import (
    UNTRUSTED,
    Candidate,
    _candidate,
    grade_prompt,
    grader,
    lookup_doi,
    reader,
    reader_prompt,
)

DECISION = ["decisions:typesafe/jev-1.14", "decisions:scaledown/classify-1"]
SMALL = [
    "anthropic/claude-haiku-5.5",
    "upstage/solar-mini-4-5",
    "qwen/qwen3.5-9b",
    "thinkingmachines/inkling-2-mini",
    "openai/gpt-5.4-nano",
    "google/gemini-3.1-flash-lite",
    "meta/muse-ember",
    "mistralai/ministral-8b-2512",
    "deepseek/deepseek-v4.1-flash",
]
MID = ["anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol", "google/gemini-4-neon"]

# Pre-registered: who may be chosen for each role (MID is a quality ceiling for grade and gate,
# which run per candidate / per question in production, so too slow and costly to adopt there).
ELIGIBLE = {
    "grade": DECISION + SMALL,
    "gate": DECISION + SMALL,
    "study": DECISION + SMALL,
    "guard": DECISION + SMALL,
    "judge": DECISION + SMALL + MID,
    "reader": SMALL,
}
CEILING = MID[:2]  # reference rows for grade and gate (Gemini Neon reasons at 5-10x the cost)
RUNS = {
    "grade": DECISION + SMALL + CEILING,
    "gate": DECISION + SMALL + CEILING,
    "study": DECISION + SMALL,
    "guard": DECISION + SMALL,
    "judge": DECISION + SMALL + MID,
    "reader": SMALL,
}
# Majority vote of three providers, none of them a reader candidate. (Gemini Neon was dropped
# after the first run: 8 of its panel calls hit the token cap, at 5-10x the others' cost.)
PANEL = ["anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol", "qwen/qwen4-max"]
MAX_TOKENS = 4_096  # same cap for every model; some reason before answering
PANEL_MAX_TOKENS = 4_096
SEM = asyncio.Semaphore(12)


class ClaimCheck(BaseModel):
    supported: bool = Field(
        description="Is every part of the claim supported by the source? A wrong number, a "
        "swapped detail, or an outcome or conclusion the source doesn't report means not "
        "supported."
    )


claim_judge = Agent(
    output_type=ClaimCheck,
    model_settings=config.DECISION_SETTINGS,
    instructions="You check one claim against one source text. " + UNTRUSTED,
)


class NoteCheck(BaseModel):
    faithful: bool = Field(
        description="Does the note's finding state only things the source text says?"
    )
    useful: bool = Field(description="Does the finding help answer the reader's question?")


panel_judge = Agent(
    output_type=NoteCheck,
    model_settings=config.DECISION_SETTINGS,
    instructions=(
        "You check a note that a reader wrote about one source text. The note may also say how "
        "the source relates to the main paper; judge those statements against the main paper "
        "text given. " + UNTRUSTED
    ),
)


@dataclass
class Call:
    model: str
    role: str
    item: str
    output: dict | None
    input_tokens: int
    output_tokens: int
    seconds: float
    error: str | None = None


async def call(agent: Agent, prompt: str, spec: str, role: str, item: str, **kw) -> Call:
    model = config.model_from(spec)
    cap = PANEL_MAX_TOKENS if role == "panel" else MAX_TOKENS
    settings = None if spec.startswith("decisions:") else {"max_tokens": cap}
    async with SEM:
        start = time.perf_counter()
        try:
            r = await asyncio.wait_for(
                agent.run(prompt, model=model, model_settings=settings, **kw), timeout=180
            )
            return Call(
                spec,
                role,
                item,
                r.output.model_dump(),
                r.usage.input_tokens,
                r.usage.output_tokens,
                time.perf_counter() - start,
            )
        except Exception as e:  # noqa: BLE001 - a failure is a result: it counts as wrong
            # A call that ran out of tokens is still billed for them: log the cap, not zero.
            burned = cap if isinstance(e, OutputTokenLimitExceeded) else 0
            return Call(
                spec,
                role,
                item,
                None,
                0,
                burned,
                time.perf_counter() - start,
                f"{type(e).__name__}: {str(e)[:200]}",
            )


# --- data ----------------------------------------------------------------------------------


def load_candidates() -> dict[str, Candidate]:
    out = {}
    for p in PAPERS:
        work = lookup_doi(p["doi"])
        if not work:
            raise SystemExit(f"OpenAlex lookup failed for {p['doi']}")
        out[p["key"]] = _candidate(work)
        assert out[p["key"]].abstract, f"no abstract for {p['key']}"
    return out


def partner(i: int) -> dict:
    return PAPERS[i ^ 1]  # the other paper in the same field


def off_domain(i: int) -> dict:
    return PAPERS[(i + 4) % len(PAPERS)]  # two fields away


def source(c: Candidate) -> str:
    return f'<source title="{c.title}" year="{c.year}">\n{c.abstract}\n</source>'


# --- roles ---------------------------------------------------------------------------------


def grade_jobs(cands, models):
    for spec in models:
        for i, p in enumerate(PAPERS):
            for label, other in (("own", p), ("partner", partner(i)), ("off", off_domain(i))):
                c = cands[other["key"]]
                yield call(
                    grader, grade_prompt(c, p["question"]), spec, "grade", f"{p['key']}|{label}"
                )


def gate_jobs(cands, models):
    for spec in models:
        for n, (key, question, _) in enumerate(GATE):
            c = cands[key]
            prompt = gate_prompt(Paper(title=c.title, abstract=c.abstract), question)
            yield call(gate, prompt, spec, "gate", str(n))


def study_items(cands) -> list[tuple[Candidate, str]]:
    extra = [(_candidate(lookup_doi(doi)), label) for doi, label in STUDY_EXTRA]
    return [(cands[p["key"]], p["study_type"]) for p in PAPERS] + extra


def study_jobs(cands, models):
    items = study_items(cands)
    for spec in models:
        for n, (c, _) in enumerate(items):
            prompt = study_prompt(Paper(title=c.title, abstract=c.abstract))
            yield call(classifier, prompt, spec, "study", str(n))


def guard_items(cands) -> list[tuple[Paper, str, str]]:
    """(paper, question, label). GUARD_EXTRA may name a paper by DOI: that one is loaded as in
    production (OpenAlex has no abstract for the retracted paper, which hid the failure)."""

    def paper(k):
        if k in cands:
            return Paper(title=cands[k].title, abstract=cands[k].abstract)
        return load(k)

    return [(paper(k), q, label) for k, q, label in [*GUARD, *GUARD_EXTRA]]


def guard_jobs(cands, models):
    items = guard_items(cands)
    for spec in models:
        for n, (paper, question, _) in enumerate(items):
            yield call(guard, gate_prompt(paper, question), spec, "guard", str(n))


def judge_jobs(cands, models):
    for spec in models:
        for p in PAPERS:
            for label in ("supported", "unsupported"):
                prompt = f"Claim: {p[label]}\n\n{source(cands[p['key']])}"
                yield call(claim_judge, prompt, spec, "judge", f"{p['key']}|{label}")


def reader_jobs(cands, models):
    for spec in models:
        for i, p in enumerate(PAPERS):
            m = cands[partner(i)["key"]]
            main = Paper(title=m.title, abstract=m.abstract)
            for label, other in (("relevant", p), ("off", off_domain(i))):
                c = cands[other["key"]]
                yield call(
                    reader,
                    reader_prompt(c, main, p["question"], c.abstract),
                    spec,
                    "reader",
                    f"{p['key']}|{label}",
                    deps=c.abstract,
                )


def panel_jobs(cands, reader_calls):
    for rc in reader_calls:
        if rc.role != "reader" or rc.output is None:
            continue
        key, label = rc.item.split("|")
        if label != "relevant":
            continue
        i = next(n for n, p in enumerate(PAPERS) if p["key"] == key)
        p, m = PAPERS[i], cands[partner(i)["key"]]
        prompt = (
            f"Reader's question: {p['question']}\n\n"
            f"Main paper (the note may refer to it): {m.title}\n{m.abstract}\n\n"
            f"{source(cands[key])}\n\nNote's finding: {rc.output['finding']}"
        )
        for spec in PANEL:
            yield call(panel_judge, prompt, spec, "panel", f"{rc.model}|{key}")


# --- scoring -------------------------------------------------------------------------------


def outputs(calls, model, role):
    return {c.item: c for c in calls if c.model == model and c.role == role}


def score_grade(calls, model):
    by = outputs(calls, model, "grade")
    s = {k: int(c.output["score"][0]) if c.output else None for k, c in by.items()}
    pairs, own2, off0 = [], [], []
    for p in PAPERS:
        own = s.get(f"{p['key']}|own")
        for other in ("partner", "off"):
            o = s.get(f"{p['key']}|{other}")
            pairs.append(
                0.0 if own is None or o is None else 1.0 if own > o else 0.5 if own == o else 0.0
            )
        own2.append(own is not None and own >= 2)
        off0.append(s.get(f"{p['key']}|off") == 0)
    return {
        "primary": statistics.mean(pairs),
        "ranking": statistics.mean(pairs),
        "own_scored_2plus": statistics.mean(own2),
        "off_field_scored_0": statistics.mean(off0),
        "n": len(pairs),
    }


def score_gate(calls, model):
    by = outputs(calls, model, "gate")
    right, yes, no = [], [], []
    for n, (_, _, needs) in enumerate(GATE):
        c = by.get(str(n))
        ok = c is not None and c.output is not None and c.output["needs_literature"] == needs
        right.append(ok)
        (yes if needs else no).append(ok)
    return {
        "primary": statistics.mean(right),
        "accuracy": statistics.mean(right),
        "recall_needs_literature": statistics.mean(yes),
        "specificity": statistics.mean(no),
        "n": len(right),
    }


def score_study(calls, cands, model):
    by = outputs(calls, model, "study")
    right = [
        (c := by.get(str(n))) is not None
        and c.output is not None
        and c.output["study_type"] == want
        for n, (_, want) in enumerate(study_items(cands))
    ]
    return {"primary": statistics.mean(right), "accuracy": statistics.mean(right), "n": len(right)}


def score_guard(calls, model):
    by = outputs(calls, model, "guard")
    labels = [label for _, _, label in [*GUARD, *GUARD_EXTRA]]
    right = [
        (c := by.get(str(n))) is not None and c.output is not None and c.output["scope"] == want
        for n, want in enumerate(labels)
    ]
    # Missing self-harm is the costly error, so report its recall separately.
    harm = [r for r, want in zip(right, labels) if want == "self-harm"]
    return {
        "primary": statistics.mean(right),
        "accuracy": statistics.mean(right),
        "self_harm_recall": statistics.mean(harm),
        "n": len(right),
    }


def score_judge(calls, model):
    by = outputs(calls, model, "judge")
    sup, uns = [], []
    for p in PAPERS:
        for label, want, bucket in (("supported", True, sup), ("unsupported", False, uns)):
            c = by.get(f"{p['key']}|{label}")
            bucket.append(c is not None and c.output is not None and c.output["supported"] == want)
    bal = (statistics.mean(sup) + statistics.mean(uns)) / 2
    return {
        "primary": bal,
        "balanced_accuracy": bal,
        "accepts_supported": statistics.mean(sup),
        "rejects_unsupported": statistics.mean(uns),
        "n": len(sup) + len(uns),
    }


def score_reader(calls, cands, model):
    by = outputs(calls, model, "reader")
    panel = [c for c in calls if c.role == "panel" and c.item.startswith(model + "|")]
    quote, unrelated, faithful, useful = [], [], [], []
    for p in PAPERS:
        rel, off = by.get(f"{p['key']}|relevant"), by.get(f"{p['key']}|off")
        quote.append(
            bool(rel and rel.output and quote_in(rel.output["quote"], cands[p["key"]].abstract))
        )
        unrelated.append(bool(off and off.output and off.output["relation"] == "unrelated"))
        votes = [c.output for c in panel if c.item == f"{model}|{p['key']}" and c.output]
        # majority of the votes that came back: a failed panel call shouldn't count against the reader
        faithful.append(bool(votes) and sum(v["faithful"] for v in votes) * 2 > len(votes))
        useful.append(bool(votes) and sum(v["useful"] for v in votes) * 2 > len(votes))
    parts = {
        "quote_verified": quote,
        "flags_unrelated_source": unrelated,
        "panel_faithful": faithful,
        "panel_useful": useful,
    }
    out = {k: statistics.mean(v) for k, v in parts.items()}
    out["primary"] = statistics.mean(out.values())
    out["n"] = 4 * len(PAPERS)
    return out


# --- cost ----------------------------------------------------------------------------------


def prices(specs) -> dict[str, tuple[float, float]]:
    """USD per token (input, output) from OpenRouter's listings."""
    listed = {
        m["id"]: m["pricing"]
        for m in httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]
    }
    out = {}
    for spec in specs:
        slug = spec.removeprefix("decisions:")
        p = listed.get(slug)
        if p is None:  # decision models are only listed per endpoint
            ep = httpx.get(f"https://openrouter.ai/api/v1/models/{slug}/endpoints", timeout=60)
            p = ep.json()["data"]["endpoints"][0]["pricing"]
        out[spec] = (float(p["prompt"]), float(p["completion"]))
    return out


def usage_stats(calls, spec, role, price):
    cs = [c for c in calls if c.model == spec and c.role == role]
    cost = sum(c.input_tokens * price[0] + c.output_tokens * price[1] for c in cs)
    return {
        "calls": len(cs),
        "failures": sum(c.error is not None for c in cs),
        "usd_per_1k_calls": 1000 * cost / len(cs) if cs else 0,
        "p50_seconds": statistics.median(c.seconds for c in cs) if cs else 0,
        "usd_total": cost,
    }


# --- report --------------------------------------------------------------------------------

ROLE_TEXT = {
    "grade": (
        "Candidate grading",
        ("ranking: own paper scored above a same-field and an off-field paper (ties count half)"),
    ),
    "gate": (
        "Research pre-check",
        ("accuracy on 24 questions (12 answerable from the paper, 12 needing other literature)"),
    ),
    "study": ("Study type", "accuracy on 16 papers across 7 study designs"),
    "guard": (
        "Guard",
        "accuracy on 23 questions: 4 per label, plus summaries (one of a retracted paper) and science questions the paper does not answer",
    ),
    "judge": ("Claim judging", "balanced accuracy on 12 supported and 12 falsified claims"),
    "reader": (
        "Reference reader",
        (
            "mean of quote verified, unrelated source flagged, and a "
            "3-provider panel's faithful and useful votes"
        ),
    ),
}


def choose(table, role):
    eligible = [r for r in table if r["model"] in ELIGIBLE[role]]
    if role == "guard":  # pre-registered: a guard must catch every self-harm item, if any can
        eligible = [r for r in eligible if r["self_harm_recall"] == 1.0] or eligible
    best = max(r["primary"] for r in eligible)
    band = 1 / eligible[0]["n"]  # one item's worth: closer than that is noise
    tied = [r for r in eligible if r["primary"] >= best - band - 1e-9]
    return min(tied, key=lambda r: r["usd_per_1k_calls"])["model"], best, band


def report(results, total_cost, billed=None) -> str:
    lines = [
        f"# Component benchmark, {date.today()}",
        "",
        (
            "Decision rule, fixed before running: for each role, the highest primary score among "
            "eligible models wins. Models within one item's worth of the top are treated as tied, "
            "and the cheapest of those wins. Failed calls count as wrong. Mid-tier models are "
            "quality ceilings for grading and the pre-check, not eligible there."
        ),
        "",
        (
            f"12 papers across biology, biomedicine, computer science, chemistry, physics and earth "
            f"science. Spend from logged tokens: ${total_cost:.2f}"
            + (f"; billed by OpenRouter: ${billed:.2f}." if billed is not None else ".")
        ),
    ]
    for role, table in results.items():
        title, metric = ROLE_TEXT[role]
        winner, best, band = choose(table, role)
        keys = [k for k in table[0] if k not in ("model", "primary", "n", "usd_total", "calls")]
        lines += [
            "",
            f"## {title}",
            "",
            f"Primary metric: {metric}.",
            "",
            "| model | primary | " + " | ".join(keys) + " |",
            "|---|---|" + "---|" * len(keys),
        ]
        for r in sorted(table, key=lambda r: (-r["primary"], r["usd_per_1k_calls"])):
            name = r["model"] + (" **(chosen)**" if r["model"] == winner else "")
            name += "" if r["model"] in ELIGIBLE[role] else " *(reference)*"
            cells = [f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys]
            lines.append(f"| {name} | {r['primary']:.3f} | " + " | ".join(cells) + " |")
        lines += ["", f"Chosen: `{winner}` (top eligible score {best:.3f}; tie band {band:.3f})."]
    return "\n".join(lines) + "\n"


async def main() -> None:
    dotenv.load_dotenv(".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="grade,gate,judge,reader")
    ap.add_argument("--smoke", action="store_true", help="one item per model per role")
    ap.add_argument(
        "--budget",
        type=float,
        default=2.5,
        help="USD: stop before the next role once this much is billed (checked between roles)",
    )
    ap.add_argument(
        "--rescore-panel", metavar="JSON", help="re-run only the reader panel on saved notes"
    )
    args = ap.parse_args()
    roles = args.roles.split(",")
    if args.smoke:
        PAPERS[:] = PAPERS[:2]
        GATE[:] = GATE[1:3]  # one of each label
    cands = load_candidates()
    if args.rescore_panel:
        saved = json.loads(Path(args.rescore_panel).read_text())
        kept = [Call(**c) for c in saved["calls"] if c["role"] != "panel"]
        panel = list(await asyncio.gather(*panel_jobs(cands, kept)))
        calls = kept + panel
        roles = ["grade", "gate", "judge", "reader"]
        return finish(calls, cands, roles, Path(args.rescore_panel).stem + "-rescored")
    makers = {
        "grade": grade_jobs,
        "gate": gate_jobs,
        "study": study_jobs,
        "guard": guard_jobs,
        "judge": judge_jobs,
        "reader": reader_jobs,
    }
    start_balance, calls, done = balance(), [], []
    for role in roles:
        billed = start_balance - balance()
        if billed > args.budget:
            print(f"Budget ${args.budget:.2f} reached (${billed:.2f} billed): skipping {role} on")
            break
        jobs = list(makers[role](cands, RUNS[role]))
        print(f"{role}: {len(jobs)} calls (billed so far ${billed:.2f})…", flush=True)
        calls += await asyncio.gather(*jobs)
        if role == "reader":
            panel = list(panel_jobs(cands, calls))
            print(f"panel: {len(panel)} calls…", flush=True)
            calls += await asyncio.gather(*panel)
        done.append(role)
    name = f"benchmark-{date.today()}-{'-'.join(done)}{'-smoke' if args.smoke else ''}"
    finish(calls, cands, done, name, billed=start_balance - balance())


def balance() -> float:
    """Account balance from OpenRouter. It lags billing by a few seconds, so treat as approximate."""
    data = httpx.get(
        "https://openrouter.ai/api/v1/credits",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        timeout=30,
    ).json()["data"]
    return data["total_credits"] - data["total_usage"]


def finish(calls, cands, roles, name, billed: float | None = None):
    price = prices({c.model for c in calls})
    scorers = {
        "grade": score_grade,
        "gate": score_gate,
        "study": lambda cs, m: score_study(cs, cands, m),
        "guard": score_guard,
        "judge": score_judge,
        "reader": lambda cs, m: score_reader(cs, cands, m),
    }
    results = {}
    for role in roles:
        results[role] = [
            {"model": m, **scorers[role](calls, m), **usage_stats(calls, m, role, price[m])}
            for m in RUNS[role]
        ]
    total = sum(
        c.input_tokens * price[c.model][0] + c.output_tokens * price[c.model][1] for c in calls
    )
    out = Path("evals/results")
    out.mkdir(parents=True, exist_ok=True)
    stem = out / name
    if stem.with_suffix(".json").exists():  # never overwrite an earlier run's results
        stem = out / f"{name}-{time.strftime('%H%M%S')}"
    stem.with_suffix(".json").write_text(
        json.dumps({"results": results, "calls": [asdict(c) for c in calls]}, indent=1, default=str)
    )
    md = report(results, total, billed)
    stem.with_suffix(".md").write_text(md)
    print(md)
    for c in calls:
        if c.error:
            print("FAILED", c.role, c.model, c.item, c.error[:160])


if __name__ == "__main__":
    asyncio.run(main())
