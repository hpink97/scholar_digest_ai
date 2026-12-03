"""Command line: `scholar-digest <doi|link|file.pdf> ["question"] [options]`."""

import argparse
import asyncio
import logging
import os
import sys

import dotenv
import pydantic_core
from pydantic_ai.exceptions import AgentRunError

from scholar_digest import config
from scholar_digest.agent import ReaderProfile, Result, ask, load
from scholar_digest.audience import AUDIENCES, LENGTHS
from scholar_digest.paper import Paper


class Elapsed(logging.Formatter):
    """'[  4.2s] message': seconds since start, so slow steps stand out."""

    def format(self, record: logging.LogRecord) -> str:
        return f"[{record.relativeCreated / 1000:6.1f}s] {record.getMessage()}"


DEFAULT_QUESTION = "Summarise the key findings and discuss their implications."


def format_result(res: Result, paper: Paper) -> str:
    lines = [res.answer.markdown, ""]
    lines += [f"Caveat: {c}" for c in res.answer.caveats]
    if res.notes:
        lines.append("\nRelated papers consulted:")
        for n in res.notes:
            lines.append(
                f"- {n.title} ({n.year}) https://openalex.org/{n.work_id} "
                f"[{n.type or 'paper'}, {n.relation}, {n.read_level}]\n  {n.finding}"
            )
    lines.append("\nSources:")
    for i, c in enumerate(res.answer.claims, 1):
        mark = "✓" if c.verified else "⚠ not found verbatim"
        lines.append(f'[{i}] {c.source_id} {mark}: "{c.quote}"')
    u = res.usage
    cost = f", ${u.cost:.4f}" if u.cost else ""
    lines.append(
        f"\n({u.requests} requests, {u.input_tokens:,} in / {u.output_tokens:,} out tokens{cost})"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    tiers = "\n".join(
        f"  {tier}: " + ", ".join(models) + f"  (default {config.DEFAULT_RESEARCH_MODEL[tier]})"
        for tier, models in config.RESEARCH_TIERS.items()
    )
    levels = "\n".join(f"  {k}: {a.blurb}" for k, a in AUDIENCES.items())
    p = argparse.ArgumentParser(
        prog="scholar-digest",
        description="Ask questions about a scientific paper; answers cite verified quotes.",
        epilog=f"Levels (--level):\n{levels}\n\nMain models by tier (--tier, or --model KEY):\n"
        f"{tiers}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("paper", help="DOI, link (PMC, bioRxiv, arXiv, https PDF) or local PDF path")
    p.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    p.add_argument("--level", choices=list(AUDIENCES), default="undergrad", metavar="LEVEL")
    p.add_argument("--length", choices=LENGTHS, default="standard")
    p.add_argument("--language", default="English")
    p.add_argument("--tier", choices=list(config.RESEARCH_TIERS), default="medium")
    p.add_argument("--model", help="tier key (see below) or any OpenRouter slug; overrides --tier")
    p.add_argument("--also", nargs="*", default=[], metavar="DOI", help="papers to consider too")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument(
        "-q", "--quiet", action="store_true", help="don't print progress (models, papers) to stderr"
    )
    p.add_argument(
        "-i", "--interactive", action="store_true", help="ask follow-up questions afterwards"
    )
    return p.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    try:
        paper = await asyncio.to_thread(load, args.paper)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if paper.is_retracted:
        print("WARNING: this paper has been retracted.", file=sys.stderr)

    profile = ReaderProfile(level=args.level, length=args.length, language=args.language)
    history: list[tuple[str, str]] = []
    question = args.question
    while question:
        try:
            model = config.research_model(args.model, args.tier)
            res = await ask(paper, question, profile, model, history, args.also)
        except AgentRunError as e:
            print(f"AI request failed: {e}", file=sys.stderr)
            return 1
        out = (
            pydantic_core.to_json(res, indent=2).decode()
            if args.json
            else format_result(res, paper)
        )
        print(out)
        history.append((question, res.answer.markdown))
        question = _next_question() if args.interactive else None
    return 0


def _next_question() -> str | None:
    try:
        return input("\nFollow-up (Enter to quit)> ").strip() or None
    except EOFError:
        return None


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    dotenv.load_dotenv()
    args = parse_args(argv)
    logger = logging.getLogger("scholar_digest")
    if not args.quiet and not any(isinstance(h.formatter, Elapsed) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(Elapsed())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    if os.getenv("LOGFIRE_TOKEN"):  # full traces: `uv sync --group evals` installs logfire
        import logfire

        logfire.configure(console=False)
        logfire.instrument_pydantic_ai()
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY (environment or .env).")
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
