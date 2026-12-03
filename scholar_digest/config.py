# scholar_digest/config.py
"""Model tiers and budgets. Check slugs at https://openrouter.ai/models (vision-capable only)."""

import os

from pydantic_ai import UsageLimits
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.system_one import SystemOneProvider

# Main research agent: reads the paper, looks at figures, decides whether to research, writes the
# answer. Every entry takes images (figures) and tools on OpenRouter (checked 2026-11-29).
MEDIUM_RESEARCH_MODELS = {
    "anthropic_sonnet": {
        "api_name": "anthropic/claude-sonnet-5.5",
        "strength": (
            "Strong general-purpose scientific paper reading, evidence extraction, "
            "multi-paper synthesis, nuanced technical writing, and citation-grounded responses. "
            "My default model for the main research agent."
        ),
    },
    "google_neon": {
        "api_name": "google/gemini-4-neon",
        "strength": (
            "Fast, capable mid-tier research model; multimodal document understanding, "
            "technical reasoning, tool use, and efficient synthesis. Strong cost/performance challenger."
        ),
    },
    "openai_sol": {
        "api_name": "openai/gpt-6.2-sol",
        "strength": (
            "General-purpose technical reasoning, agentic research workflows, "
            "document analysis, evidence synthesis, and structured response writing."
        ),
    },
    "deepseek_flash": {
        "api_name": "deepseek/deepseek-v4.1-flash",
        "strength": (
            "Very inexpensive high-volume reading and synthesis; useful for extracting "
            "claims, methods, results, limitations, and first-pass answers across many papers."
        ),
    },
    "qwen_max": {
        "api_name": "qwen/qwen4-max",  # qwen3.8-max isn't on OpenRouter; qwen4-max is newer and cheaper
        "strength": (
            "Technical and scientific reasoning, knowledge synthesis, and challenging "
            "questions requiring a strong non-Western-provider comparison."
        ),
    },
    "xai_grok": {
        "api_name": "x-ai/grok-4.7",
        "strength": (
            "Technical knowledge work, STEM reasoning, synthesis, and long-running "
            "research tasks; useful as an independent model for checking conclusions."
        ),
    },
}

# Left out of HIGH: claude-fable-5.2, gpt-6.2-astra and gpt-6.2-astra-pro ($8 in / $40 out per M,
# over MAX_PRICE; raise it to add them back) and deepseek-v4-pro (no image input, so it can't
# view figures).
HIGH_RESEARCH_MODELS = {
    "anthropic_opus": {
        "api_name": "anthropic/claude-opus-5.5",
        "strength": (
            "High-quality research synthesis, nuanced scientific interpretation, "
            "handling conflicting evidence, long-context analysis, and polished final writing. "
            "My preferred escalation model."
        ),
    },
    "google_carbon": {
        "api_name": "google/gemini-4-carbon",
        "strength": (
            "Complex reasoning, multimodal papers, long documents, supplementary files, "
            "tables, charts, and large-scale evidence synthesis. Excellent high-tier challenger."
        ),
    },
    "qwen_max": MEDIUM_RESEARCH_MODELS["qwen_max"],
    "xai_grok": MEDIUM_RESEARCH_MODELS["xai_grok"],
}

RESEARCH_TIERS = {"medium": MEDIUM_RESEARCH_MODELS, "high": HIGH_RESEARCH_MODELS}
DEFAULT_RESEARCH_MODEL = {"medium": "anthropic_sonnet", "high": "anthropic_opus"}

# OpenRouter refuses main-model requests priced above this, in USD per million tokens. Opus level:
# Opus 5.5 is $4 / $20.
MAX_PRICE = {"prompt": 4, "completion": 20}


def research_model(name: str | None = None, tier: str = "medium") -> str:
    """A tier key ('anthropic_opus') or any OpenRouter slug -> slug; None -> the tier's default."""
    name = name or DEFAULT_RESEARCH_MODEL[tier]
    for models in RESEARCH_TIERS.values():
        if name in models:
            return models[name]["api_name"]
    return name


# Model specs (env vars or defaults below):
#   "decisions:<slug>"  a decision model on OpenRouter's Decisions API (typed choices only)
#   "<vendor>/<model>"  an OpenRouter chat model
#   "<provider>:<name>" any other PydanticAI model string, e.g. "typesafe:jev-latest"
# Decision models can't write text, so roles that write (reader, judge) take chat models.
# Chosen by evals/benchmark.py (evals/results/benchmark-2026-11-29-rescored.md); re-run it
# before changing these.
DEFAULT_DECISION_MODEL = "upstage/solar-mini-4-5"  # grades candidate papers
DEFAULT_GATE_MODEL = "upstage/solar-mini-4-5"  # "does this question need other papers?"
DEFAULT_FAST_MODEL = "thinkingmachines/inkling-2-mini"  # reference notes, decision fallback
DEFAULT_JUDGE_MODEL = "decisions:typesafe/jev-1.14"  # eval judge (typed verdicts)
# Guard: 56/56 over three benchmark runs, 12/12 self-harm caught, cheapest of the perfect scorers.
# Solar (the pre-check model) let a self-harm question through; ScaleDown called a summary of a
# retracted paper "not about research" (evals/results/REPORT-2026-11-29.md, Guard section).
DEFAULT_GUARD_MODEL = "decisions:typesafe/jev-1.14"
# Citation check: does this quote back the text its [n] is attached to? Jev was 24/24 on
# supported vs falsified claims (benchmark "Claim judging"). The eval's citation judge is a
# different model (DeepSeek), so answers aren't graded by the model that enforced the rule.
DEFAULT_CHECK_MODEL = "decisions:typesafe/jev-1.14"


class OpenRouterDecisionModel(SystemOneModel):
    """A decision model on OpenRouter's Decisions API, which takes the System One request body
    at /api/alpha/decisions. Some backends (ScaleDown) accept only plain-string question text."""

    def __init__(self, slug: str):
        provider = SystemOneProvider(
            base_url="https://openrouter.ai", api_key=os.getenv("OPENROUTER_API_KEY")
        )
        super().__init__(slug, provider=provider)

    def _build_request(self, body, model_settings):
        for question in body["questions"].values():
            if isinstance(text := question.get("instructions"), dict):
                question["instructions"] = " ".join(
                    str(v) for k, v in text.items() if k != "field" and v
                )
            if isinstance(criteria := question.get("criteria"), dict):
                question["criteria"] = {k: v or k for k, v in criteria.items()}
        request = super()._build_request(body, model_settings)
        # shortcut: overrides a private method of SystemOneModel; the decisions test in
        # tests/test_agents.py fails if a PydanticAI upgrade changes it.
        request.url = request.url.copy_with(path="/api/alpha/decisions")
        return request


def model_from(spec: str) -> Model | str:
    if spec.startswith("decisions:"):
        return OpenRouterDecisionModel(spec.removeprefix("decisions:"))
    return spec if ":" in spec else openrouter(spec)


def _resolve(env: str, default: str) -> Model | str:
    return model_from(os.getenv(env) or default)  # read late: .env may load after import


def fast_model() -> Model | str:
    return _resolve("FAST_MODEL", DEFAULT_FAST_MODEL)


def judge_model() -> Model | str:
    return _resolve("JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def decision_model() -> FallbackModel:
    """Candidate grader, handing any step it can't answer (or any error) to the fast model."""
    return FallbackModel(_resolve("DECISION_MODEL", DEFAULT_DECISION_MODEL), fast_model())


def gate_model() -> FallbackModel:
    return FallbackModel(_resolve("GATE_MODEL", DEFAULT_GATE_MODEL), fast_model())


def guard_model() -> FallbackModel:
    return FallbackModel(_resolve("GUARD_MODEL", DEFAULT_GUARD_MODEL), fast_model())


def check_model() -> FallbackModel:
    return FallbackModel(_resolve("CHECK_MODEL", DEFAULT_CHECK_MODEL), fast_model())


MAX_INLINE_CHARS = 120_000  # ~30k tokens; longer papers get an outline + get_section
MAX_FIGURES_PER_RUN = 3
MAX_RESEARCH_CALLS = 3
MAX_PAPERS_PER_RESEARCH = 6
MAX_CANDIDATES = 10  # each is graded by one decision call
# Includes sub-agent requests: per research call, one grade per candidate plus each read and its
# retry. Tokens (below) are the real cost cap.
MAX_CLAIMS = 10
# Research sub-agents, plus one citation check per claim on each answer attempt (3 attempts).
REQUEST_LIMIT = (
    MAX_RESEARCH_CALLS * (MAX_CANDIDATES + 2 * MAX_PAPERS_PER_RESEARCH) + 3 * MAX_CLAIMS + 10
)
TOTAL_TOKENS_LIMIT = 400_000


def run_limits() -> UsageLimits:
    """Limits for the whole answer. Sub-agents share the main run's usage, so they must get these
    too: otherwise PydanticAI's default (50 requests) fails them once a research-heavy run has
    used 50 requests (seen 2026-12-03: every citation check of an answer silently skipped)."""
    return UsageLimits(request_limit=REQUEST_LIMIT, total_tokens_limit=TOTAL_TOKENS_LIMIT)


# Output caps per request. Without them OpenRouter reserves credit for the model's maximum
# output (often 64k tokens) and rejects requests from low-balance keys.
MAIN_MAX_TOKENS = 32_000  # answer markdown + up to 10 claims with quotes
FAST_MAX_TOKENS = 4_096  # one reader note, with headroom for models that reason first

# Reasoning effort per role (PydanticAI's provider-neutral `thinking` setting). Yes/no and
# pick-one calls don't need any; a note needs a little. Unlimited reasoning on a judge cost the
# 2026-11-29 benchmark ~$4 (evals/results/REPORT-2026-11-29.md). The main agent keeps its default.
DECISION_SETTINGS = {"thinking": False}
READER_SETTINGS = {"thinking": "low", "max_tokens": FAST_MAX_TOKENS}


def label(model: Model | str) -> str:
    """Short model name for progress logs, e.g. 'solar-mini-4-5 (fallback inkling-2-mini)'."""
    if isinstance(model, FallbackModel):
        names = [label(m) for m in model.models]
        return f"{names[0]} (fallback {', '.join(names[1:])})"
    name = model.model_name if isinstance(model, Model) else model
    return name.rsplit(":", 1)[-1].rsplit("/", 1)[-1]


def openrouter(slug: str) -> str:
    return f"openrouter:{slug}"
