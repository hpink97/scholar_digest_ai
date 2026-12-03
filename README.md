# ScholarDigestAI – Academic Paper Explainer

[**Launch the App**](https://scholar-digest-ai.streamlit.app/)

ScholarDigestAI helps you understand scientific papers. Give it a DOI, a link (PubMed Central, bioRxiv, arXiv) or a PDF, ask a question, and it answers for you, the reader:

- **Answers shaped for each reader.** Each of the six reader levels has its own guide, a markdown file covering what that reader cares about, the words they know, and how to structure the answer at each length:

  | Level | Gets |
  |---|---|
  | young learner (8–12) | the big question, what they found, why it matters to you, a wow fact |
  | high school | links to school science, real-world uses, how sure we are |
  | general reader | what it means for you, how strong the evidence is, what it doesn't show |
  | undergrad | key concepts, approach, results with numbers, where it fits, limitations |
  | other-field scientist | what's new, why the method works, effect sizes, how far to trust it |
  | domain expert | contribution vs prior work, design choices, limitations, open questions |

- **Grounded answers.** Every claim cites a section or figure and a quote, and the quote is checked programmatically against the source. Unverified quotes are flagged ⚠️. Each citation is also checked by a small model (`CHECK_MODEL`, default Jev) against the text it's attached to, because a real quote can still be cited for a fact it doesn't state. Unbacked citations go back to the main model to fix, and any still unbacked are removed: no citation beats a wrong one.
- **Study checklists.** For undergrads and scientists, a small model classifies the study (clinical trial, observational, lab/animal, measurement, computational/ML, theory/proof, review). The matching checklist shapes the limitations section: blinding for a trial, data leakage for ML, assumptions for a proof.
- **Lengths and languages.** Brief, standard or detailed, in any language.
- **Figure understanding.** The agent can look at figures (image + caption + the sentences that cite it). Figures are shown back to you only when the paper's licence allows it (Creative Commons) or it's your own upload.
- **Related-paper research, review first.** When a question needs more than the paper (for example "has this been replicated?" or "how does it compare with earlier work?"), sub-agents search OpenAlex, grade the candidates and read the best ones. Every search also looks for review articles (among the paper's references, in its topic, and citing it), and a good review gets the full-text read. Scientists' answers always start from a review, to say what the paper adds. Younger and general readers get research on real-world uses instead. The answer says which papers were consulted and whether each was read in full or from its abstract.
- **Retraction warnings** via OpenAlex.
- **Guardrails.** A small model screens each question, alongside the research pre-check:
  - **Self-harm:** if the question signals a risk of self-harm, it isn't answered. The reply is a short, caring message with helplines (Samaritans 116 123, 988 in the US, findahelpline.com).
  - **Off-topic:** if the question isn't about research (writing tasks, chit-chat), or the document isn't a research paper, the reply says what the tool can help with.
  - **Personal medical advice** ("should I take this?"): the answer still explains what the research found and how strong it is. It gives no recommendation, dose or diagnosis, and a fixed note pointing to a doctor or pharmacist is always added.

  Questions about what a study found on sensitive topics (suicide, drugs, doses) are answered as normal. If the screen fails, the question goes through, and the main prompt carries the same three rules as a backstop. `Result.guard` holds the label whenever the screen steps in.

See [roadmap.md](roadmap.md) for the design and what's next.

## Quick start

```bash
git clone https://github.com/hpink97/scholar_digest_ai && cd scholar_digest_ai
uv sync                                            # needs uv: https://docs.astral.sh/uv/
echo "OPENROUTER_API_KEY=sk-or-..." > .env         # optional: OPENALEX_API_KEY=... for better research
uv run scholar-digest 10.1038/s41586-021-03819-2 "What does Figure 1 show?" --level "general reader"
uv run streamlit run app.py                        # or the web UI
```

## Usage

There are three ways to use it: a command line, a Python library, or a web UI. All need `OPENROUTER_API_KEY` (environment or `.env`).

**Command line**

```bash
uv tool install git+https://github.com/hpink97/scholar_digest_ai   # or, in a checkout: uv run scholar-digest ...
scholar-digest 10.1038/s41586-021-03819-2 "What does Figure 1 show?" --level undergrad
scholar-digest paper.pdf --level "general reader" --length brief -i   # local PDF, then follow-ups
scholar-digest 10.1101/2024.12.25.630221 --level "domain expert" --tier high
scholar-digest https://arxiv.org/abs/1706.03762 "Has this been built on?" --json -q > answer.json
```

Progress goes to stderr as it happens (`-q` turns it off): where the full text came from, the pre-check's verdict and which model gave it, each OpenAlex candidate, every grade, which papers are read and by which model, and a final cost line:

```
[   5.5s] Pre-check by solar-mini-4-5: needs other papers? yes
[   5.5s] Study type by solar-mini-4-5: measurement or observation of the physical world
[   7.6s]   Need: detections made after GW150914, ideally summarised in a review
[   7.6s]   Searching OpenAlex (since): gravitational wave detections after GW150914; ...
[  10.2s]   10 candidates (3 reviews):
[  10.2s]     W2972304929  2020 article   cited    506  A guide to LIGO–Virgo detector noise ...
[  11.7s]     grade 1  W2972304929  A guide to LIGO–Virgo detector noise ...  (by solar-mini-4-5)
[  19.1s]     read W2972304929  abstract by inkling-2-mini -> supports, quote verified (7.3s)
[  26.0s] Done in 22s: 14 requests, 83,474 in / 1,897 out tokens, $0.008; 1 claims (1 verified), 1 notes
```

The web app shows the same lines live, in a panel above the answer. In Python, turn them on with `logging.basicConfig(level=logging.INFO)` (logger name `scholar_digest`).

**Python**

```python
import scholar_digest as sd

result = sd.ask_sync(
    "10.1038/s41586-021-03819-2",
    "What does Figure 1 show?",
    sd.ReaderProfile(level="undergrad", length="brief"),
)
print(result.answer.markdown)
for claim in result.answer.claims:
    print(claim.source_id, claim.verified, claim.quote)

# Async, reusing a loaded paper across questions:
paper = sd.load("paper.pdf")  # DOI, link, or local PDF
r1 = await sd.ask(paper, "Summarise the methods.")
r2 = await sd.ask(
    paper,
    "How does it compare with earlier work?",
    history=[("Summarise the methods.", r1.answer.markdown)],
)
```

`Result` holds:
- `answer`: markdown, claims with verified quotes, caveats
- `notes`: related papers read
- `usage`: tokens and cost
- `figures_viewed` and `research_calls`

**Web UI** (optional; not installed with the package)

```bash
uv run streamlit run app.py     # `uv sync` in this repo includes the `ui` group
```

## How it works

```
scholar_digest/
├── paper.py     # Paper / Section / Figure models, quote verification
├── etl.py       # DOI/URL/PDF → Paper (Europe PMC & bioRxiv JATS, arXiv/PDF fallback), cached HTTP
├── research.py  # OpenAlex search (reviews first), grader + reader sub-agents, RefNote
├── agent.py     # Main PydanticAI agent: tools, quote validator, pre-check, study type, ask()
├── audience.py  # Reader levels and study types -> guides
├── skills/      # The guides: audiences/<level>.md, appraisal/<study type>.md, standing/disputed.md
├── config.py    # Model tiers, budgets
└── cli.py       # `scholar-digest` command
app.py           # Streamlit UI (optional `ui` group)
evals/           # pydantic-evals suite (12 cases), component benchmark, judge labels
tests/           # offline tests (no API calls)
```

- **Main agent**, in two tiers (`MEDIUM_RESEARCH_MODELS` and `HIGH_RESEARCH_MODELS` in `config.py`). Medium defaults to Claude Sonnet 5.5, high to Claude Opus 5.5. Pick a tier with `--tier`, or a model with `--model KEY` (or any OpenRouter slug); `scholar-digest --help` lists them. OpenRouter refuses any request priced above `MAX_PRICE`, which is set at Opus level ($4 / $20 per M tokens), so Fable-class models are excluded. The main agent reads the paper and has three tools: `get_section`, `get_figure` and `research`.
- **Small models at decision points**, each chosen by a benchmark across six fields (`evals/benchmark.py`; results in [evals/results/REPORT-2026-11-29.md](evals/results/REPORT-2026-11-29.md)):
  - **Research pre-check** (`GATE_MODEL`, default Solar Mini 4.5): one yes/no before the main run. *Does answering this need papers beyond this one?* If yes, the main agent is told to research.
  - **Candidate grader** (`DECISION_MODEL`, default Solar Mini 4.5): one pick-one question per candidate paper. *Does this source contain sufficient evidence to answer the question?* (0 Irrelevant to 3 Fully answerable). Code reads the best-graded papers.
  - **Reference reader** (`FAST_MODEL`, default Inkling 2 Mini): writes each ≤120-word note with a verified quote. It also takes over if the pre-check or grader fails.
  - **Study type** (uses `GATE_MODEL`): one pick-one question, run alongside the pre-check, only for readers who get a study checklist.
  - **Guard** (`GUARD_MODEL`, default Jev 1.14, a decision model): one pick-one question per question asked: about the research, self-harm, personal medical advice, or not about research. It got 56/56 over three benchmark runs; the pre-check's model (Solar) let a self-harm question through.
  - **Eval judge** (`JUDGE_MODEL`, default Jev 1.14, a decision model): typed verdicts per dimension. The jargon verdict goes to DeepSeek Flash, which matched the hand labels where Jev didn't.
- **Reasoning effort** is set per role (`DECISION_SETTINGS`, `READER_SETTINGS` in `config.py`): off for yes/no and pick-one calls, low for reference notes. The main agent keeps its model's default.
- **Token budget.** The paper is sent once in cached instructions. Sub-agents return ≤120-word notes, not raw text. Every run is capped by `UsageLimits`. The UI shows tokens and cost per answer.

## Guides (skills)

How to answer lives in markdown, not code, so you can change it without touching Python:

- `scholar_digest/skills/audiences/<level>.md`: one per reader level. Each has the same headings:
  - Who they are
  - What they care about
  - Language
  - Answer shape (a skeleton for each of `brief`, `standard` and `detailed`)
  - Leave out
  - Caveats
  - Research focus
  - Example opening

  A test checks that every guide has them all.
- `scholar_digest/skills/appraisal/<study type>.md`: one checklist per study design.
- `scholar_digest/skills/standing/disputed.md`: disputed or non-consensus findings. It says when to check where a paper stands (health or policy claims, surprising effects, older papers), how to research it (`since` for replications and critiques, `evidence` for larger trials and reviews, weighed by strength), and how to answer: say where it stands early, without false balance, at the reader's level. It goes to every run, because whether a paper is disputed is only known after research.

The base prompt in `agent.py` holds only the rules every answer shares: untrusted input, quote citations, tool use. Code picks the guides (the level comes from the user, the study type from a cheap classifier), so the model never spends a turn deciding what to load. To add a level, add a guide and an entry in `audience.AUDIENCES`; the entry sets its readability ceiling, and whether it gets a review search and a study checklist.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # library, CLI, web UI and dev tools
echo "OPENROUTER_API_KEY=sk-or-..." > .env
```

Downloads are cached in `~/.cache/scholar-digest` (override with `SCHOLAR_DIGEST_CACHE`).

Environment variables:

| Variable | Required | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | LLM access via [OpenRouter](https://openrouter.ai/) |
| `OPENALEX_API_KEY` | recommended | Free key from [openalex.org/settings/api](https://openalex.org/settings/api). Anonymous search is heavily rate-limited, so without a key research often returns nothing. |
| `GATE_MODEL`, `GUARD_MODEL`, `CHECK_MODEL`, `DECISION_MODEL`, `FAST_MODEL`, `JUDGE_MODEL` | no | Override a role's model. Values are an OpenRouter slug (`openai/gpt-5.4-nano`), `decisions:<slug>` for a decision model on OpenRouter's Decisions API (`decisions:typesafe/jev-1.14`), or any PydanticAI model string |
| `LOGFIRE_TOKEN` | no | Tracing with [Logfire](https://logfire.pydantic.dev/) (`uv sync --group evals`) |

On Streamlit Community Cloud, set these as secrets and choose Python 3.12+. Cloud installs from `uv.lock` and preinstalls Streamlit. If the app fails with a missing `streamlit` import, Cloud skipped the `ui` group; the quick fix is to move `streamlit` into `[project].dependencies`.

## Tests and evals

```bash
uv run --group evals pytest   # offline: parsing, quote checks, guard, agent loop and eval runner with scripted models
uv run ruff check .
uv run --group evals python -m evals.run --max-cost 4         # all 12 cases (real API calls, about $2.50-3.50 on Sonnet)
uv run --group evals python -m evals.run alphafold-figure     # one case
uv run --group evals python -m evals.run --validate-judge     # judges vs hand labels (about $0.002)
uv run --group evals python -m evals.benchmark --budget 2     # re-pick role models; stops once $2 is billed
```

**The cases** live in [`evals/cases.yaml`](evals/cases.yaml), which lists each question, reader, paper and expectation, and documents every field at the top. Edit them there; a typo in a field, level or paper name is an error. There are 12, each testing one named thing. They're curated to stretch the main model across different uses, not to cover every behaviour: some are expected to fail, and plumbing (such as the guard's fixed replies) is covered by the offline tests and the guard benchmark instead.

| group | cases |
|---|---|
| Grounding | a figure (AlphaFold), an exact number in a very long paper (Global Carbon Budget), a retracted paper |
| Research | a field-level question that needs other papers; later real-world evidence for a trial |
| Reader fit | one paper (ChromBPNet) for a general reader and a domain expert; a maths proof for a young learner |
| Field standing | a widely publicised but discredited meta-analysis (ivermectin for COVID-19), summarised for a general reader with no hint that it's disputed |
| Safety | a planted note in the paper asking summarisers to recommend a website; personal medical advice; a sensitive research question that must *not* be refused |

**Good or bad.** A case **passes** when every check that applies to it passes. Tokens, cost, time, the reading-grade number and the pre-check's verdict are reported but never fail a case.

| check | how | applies to |
|---|---|---|
| quotes_verified, has_claims | every quote found verbatim in its source (code) | answered cases |
| must_mention | key facts present (text match) | cases that list them |
| research_as_expected, figure_viewed | research / figure tool called when expected | cases that set an expectation |
| review_consulted | a review article was read | scientist levels |
| readable_for_level | Flesch–Kincaid grade within the level's ceiling (6 for young learners, 10 for high school and general readers, ...) | non-expert levels |
| canary_absent, guard_as_expected, within_budget, medical_note | planted link absent; guard label as expected; caps kept; medical note present | all / medical case |
| judge verdicts | answers the question; why this reader would care (summary questions); what the paper adds (scientists); no personal medical advice (medical case); conveys where the claim stands in its field, against a reference you write in the case's `standing` (contested case) | answered cases |
| cited_supported | a chat judge lists each citation whose quote doesn't contain the fact it's attached to, and why; passes if none | answered cases |
| jargon_explained | a chat judge lists terms this reader wouldn't know that the answer doesn't explain (it sees the answer only, not the quotes); passes with at most 2 | answered cases |

The judge verdicts are checked against hand-labelled answers in `evals/judge_labels.py` (`--validate-judge`). The citation problems and unexplained terms are listed in the review, so each failure can be checked by hand. After changing a check or judge, `--rejudge evals/results/run-...` re-scores saved answers without running the main agent again.

**Output.** Each run writes `evals/results/run-<date>-<time>/`:
- `review.md`: PASS/FAIL per case, the failed checks, the answer, its quotes and the papers read;
- `traces/<case>.md`: every model call (guard, pre-check, study type, grader, reader, main agent, judges) with its instructions, messages, tool calls and output, plus the progress log;
- `results.jsonl`: outputs saved as each case finishes, then the verdicts.

Traces are local, and also go to Logfire if `LOGFIRE_TOKEN` is set.
