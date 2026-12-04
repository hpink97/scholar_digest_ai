# ScholarDigestAI roadmap

Goal: make scientific literature understandable. Answers are pitched at the reader's level, every claim is grounded in a checked quote, and related papers are read when a question needs them.

## Design decisions (and what changed from the first draft)

| Draft plan | Decision | Why |
|---|---|---|
| Crossref, Unpaywall, Semantic Scholar, OpenAlex, PubMed E-utils, Europe PMC | **OpenAlex + Europe PMC** (plus bioRxiv/arXiv for preprints) | OpenAlex covers metadata, references, citing work, review search, retraction flags and OA licences; Europe PMC covers OA full text. Add a source only when an eval shows a gap. |
| Parser bake-off (GROBID / Docling / Marker) | **JATS XML first, pdfplumber fallback** | JATS already gives sections, figures, captions and licence. The heavy parsers don't fit Streamlit Cloud. |
| Chunking + embeddings + vector DB | **Removed** | One paper fits in context; larger ones get an outline plus `get_section`. Dropping torch, transformers and langchain removes GBs from the install. |
| Separate router stage with `confidence: float` | **Main agent calls a `research` tool** | The main agent has already read the paper, so it is best placed to decide. LLM self-confidence is uncalibrated, so a threshold on it is meaningless. |
| 8 stages over 8+ weeks, security as its own stage | **3 milestones; security in each** | Security takes a few lines per feature (untrusted-data tags, https-only fetches, quote checks, injection eval). |
| Baseline run of the old app | **Skipped** | Its output is unstructured, so the grounding evaluators can't score it. |
| Whole answer fails if one quote doesn't verify | **Retry twice, then flag** | One bad quote shouldn't cost the user the whole answer; the UI marks it ⚠️. |
| Critic agent, user library, dashboards | **Not planned** | Add them only if evals or users ask for them. |
| Streamlit-only app | **Library + CLI, UI optional** | `scholar_digest` is the product; the CLI and Streamlit are thin shells over `load` and `ask`. Streamlit is a uv dependency group, not a package dependency. |
| Skills for prompts | **Yes**: reader guides + study checklists, picked by code | See below. |

## Architecture (v1)

```
DOI / link / PDF
  └─ etl.load_paper → Paper (sections, figures + mentions, licence) ─ research.enrich (OpenAlex: id, refs, retraction)
question + ReaderProfile
  └─ main agent (MAIN_MODELS, paper in cached instructions)
       ├─ get_section(id)                          long papers only
       ├─ get_figure(id)  ≤3/run                   caption + citing sentences + image
       └─ research(queries, intent)  ≤2/run
            ├─ deterministic OpenAlex search by intent (overview/evidence/foundations/since/methods)
            ├─ grader (DECISION_MODEL, e.g. Jev)   one 0-3 sufficiency pick per candidate; code ranks
            └─ reader sub-agents (FAST_MODEL, parallel) → RefNote ≤120 words + verified quote
       └─ Answer(markdown, claims[source_id, quote, verified], caveats)
            └─ output validator: quote must appear in the cited source → ModelRetry, then flag
```

Token and context controls:
- The paper sits in the instructions, ahead of the reader profile, so follow-ups and level switches reuse the prompt cache.
- Papers over ~30k tokens get an outline instead of the full text.
- Sub-agents return short notes, never raw text.
- Only the last 2 Q/A pairs are carried forward, as plain text.
- Figure images are downscaled to at most 1400 px.
- `UsageLimits` caps every run, sub-agents included.

## Skills (guides): what was built, and why code picks them

Each reader level needs its own instructions and its own answer shape, so the base prompt now holds only the shared rules (untrusted input, quote citations, tools). Everything about *how to answer* lives in markdown guides:

- `scholar_digest/skills/audiences/`: 6 reader guides, one per level, each with the same headings and a shape for each length (`brief`, `standard`, `detailed`).
- `scholar_digest/skills/appraisal/`: 7 study-design checklists, for the undergrad, other-field scientist and domain expert levels.
- `scholar_digest/skills/standing/disputed.md`: how to check and report where a disputed or non-consensus paper stands. It goes to every reader level, because code can't know a paper is disputed until research runs.

**Why code picks the guides.** PydanticAI can defer skills as capabilities that the model loads with `load_capability`. We don't use that, because the level is chosen by the user and the study type by a cheap classifier (Solar Mini, 15/16 in the benchmark). Code therefore always knows which guide applies. Deferred loading would cost an extra main-model request (re-sending the cached paper) and could pick the wrong guide.

**Possible follow-ups:**
- per-level caps on papers read (young readers rarely need more than 2);
- a guide per question type (figure, methods, "is this replicated?") if the evals show weak answers there.

## Milestones

### v1: done in this pass
- Installable `scholar_digest` package: `load`/`ask`/`ask_sync` API, `scholar-digest` CLI (text, `--json`, `-i` follow-ups), optional Streamlit UI.
- uv project, PydanticAI 2.x, OpenRouter.
- Grounded, level-aware answers.
- Figure understanding, plus licence-gated figure display.
- Research sub-agents.
- Offline tests, plus a 10-case eval suite (`evals/`) with deterministic checks and an LLM judge.

### M2: measure, then fix what the evals show
- Done (2026-12-03): guardrails (self-harm, off-topic, personal medical advice) as a screen alongside the pre-check, with the base prompt as backstop. Limit: in follow-ups the screen sees only the new question. Eval suite cut to 11 curated cases (challenging, no overlap; not expected to all pass) with one PASS/FAIL each, a review file, per-case model traces and `--rejudge`.
- Done (2026-11-29): audience guides and study checklists ("skills"), review-first research, a readability check and validated reader-fit judge verdicts (see the report).
- Done (2026-11-29): picked the pre-check, grader, reader and judge models from a 6-field component benchmark, and fixed decision models over OpenRouter. See [evals/results/REPORT-2026-11-29.md](evals/results/REPORT-2026-11-29.md).
- Next, from that report:
  - fix and validate the e2e "supported" judge rubric against hand labels;
  - add near-miss candidates so grading separates models;
  - decide whether Inkling's 14 s reader latency is worth its 0.021 quality edge over Haiku;
  - finish the 9 e2e cases not yet run.
- Run the eval suite against real models and record the baseline: quote-verified rate, research-as-expected, judge pass rate, cost per case.
- Label 20-30 more questions for research routing; tune the `research` tool docstring and intents against them.
- Add more adversarial papers (hidden text, instructions in captions or references).
- If candidate picks are poor, add a citation-intent signal (Semantic Scholar contexts) to ranking.
- Better PDF figures: crop to the figure region instead of sending the whole page, if evals show misreads.

### M3: product polish
- Inline citations that link to the quote and section.
- A level switcher that reuses the same analysis.
- Stream the answer as it is generated.
- Reference figures in RefNotes (evidence and methods intents only, 1-3 per paper).
- Cache RefNotes by (work, question) and add a TTL to the HTTP cache.
- A user library with cross-paper retrieval, only if users ask for it (this is where embeddings would come back, scoped to their collection).

## Risks

| Risk | Mitigation |
|---|---|
| bioRxiv / publishers block automated downloads | Fall back to Europe PMC, then ask the user to upload the PDF |
| OpenAlex anonymous rate limits | `OPENALEX_API_KEY` (free); research degrades to "answer from the paper" |
| Paywalled references | Abstract-only reading, labelled in the output |
| Prompt injection in papers | Untrusted-data tags, quote verification, canary eval case |
| Figure licensing | Display only for CC-licensed papers or the user's own upload; otherwise link to the original. Not legal advice: check licence terms before publishing commercially. |
| Framework churn | Pydantic models and tool functions stay plain; the evals catch regressions on upgrade |
