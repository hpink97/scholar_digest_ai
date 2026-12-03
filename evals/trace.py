"""Per-case model traces for manual review: every model call (guard, pre-check, study type,
grader, reader, main agent, judges) and tool call, plus the case's progress log.

Spans come from `logfire.instrument_pydantic_ai()`. They stay local, and also go to the Logfire
UI if LOGFIRE_TOKEN is set. Each span is tagged with the pydantic-evals case it ran under."""

import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

import logfire
from opentelemetry import trace as otel
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor

MAX_TOOL_RESULT = 4000  # chars of a tool result shown in the readable trace


class CaseSpans(SpanProcessor):
    """Collects finished spans per eval case; also maps span ids to cases for the log handler."""

    def __init__(self):
        self.case_of: dict[int, str] = {}
        self.spans: dict[str, list[ReadableSpan]] = defaultdict(list)

    def on_start(self, span, parent_context=None):
        attrs = span.attributes or {}
        case = attrs.get("case_name") or (span.parent and self.case_of.get(span.parent.span_id))
        if case:
            self.case_of[span.context.span_id] = case

    def on_end(self, span):
        if case := self.case_of.get(span.context.span_id):
            self.spans[case].append(span)


class CaseLog(logging.Handler):
    """Progress log lines per case, found through the current span."""

    def __init__(self, spans: CaseSpans):
        super().__init__(logging.INFO)
        self.spans = spans
        self.lines: dict[str, list[str]] = defaultdict(list)

    def emit(self, record):
        span_id = otel.get_current_span().get_span_context().span_id
        if case := self.spans.case_of.get(span_id):
            stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
            self.lines[case].append(f"[{stamp}] {record.getMessage()}")


def current_case(spans: CaseSpans) -> str | None:
    return spans.case_of.get(otel.get_current_span().get_span_context().span_id)


def start() -> tuple[CaseSpans, CaseLog]:
    spans = CaseSpans()
    logfire.configure(
        send_to_logfire="if-token-present",
        console=False,
        scrubbing=False,  # papers mention "password", "secret" etc.; scrubbing mangles them
        additional_span_processors=[spans],
    )
    logfire.instrument_pydantic_ai()
    handler = CaseLog(spans)
    logger = logging.getLogger("scholar_digest")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    return spans, handler


def _load(value):
    """Span attributes hold JSON as strings; plain text can start with "[" too ("[1] ...")."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def _elide_paper(text: str) -> str:
    """Keep the first 500 characters of a <paper> body; the guides and the rest stay in full."""

    def cut(m):
        body = m.group(2)
        if len(body) <= 500:
            return m.group(0)
        return f"{m.group(1)}{body[:500]}\n[... {len(body) - 500:,} more characters of the paper]"

    return re.sub(r"(<paper title=[^>]*>)(.*?)(?=</paper>)", cut, text, flags=re.DOTALL)


def _part(p: dict) -> str:
    kind = p.get("type")
    if kind == "text":
        return _elide_paper(p.get("content", ""))
    if kind == "tool_call":
        return f"→ tool call `{p.get('name')}`\n```json\n{json.dumps(p.get('arguments'), indent=1)}\n```"
    if kind == "tool_call_response":
        result = str(p.get("result", ""))
        if len(result) > MAX_TOOL_RESULT:
            result = result[:MAX_TOOL_RESULT] + f"\n[... {len(result) - MAX_TOOL_RESULT:,} more]"
        return f"← `{p.get('name')}` returned:\n```\n{result}\n```"
    if kind == "thinking":
        return f"_(thinking)_ {p.get('content', '')}"
    size = len(str(p.get("content", "")))  # images and other binary parts
    return f"[{kind} {p.get('media_type', '')}, {size // 1000:,} KB]"


def _messages(msgs) -> str:
    out = []
    for m in msgs or []:
        parts = "\n\n".join(_part(p) for p in m.get("parts", []))
        out.append(f"**{m.get('role')}:**\n\n{parts}")
    return "\n\n".join(out)


def render(case: str, spans: list[ReadableSpan], lines: list[str]) -> str:
    """Readable trace: every model call in order, each showing only what's new since the
    previous call of the same agent run."""
    out = [f"# Trace: {case}\n"]
    seen: dict[str, int] = {}  # agent call id -> messages already shown
    for s in sorted(spans, key=lambda s: s.start_time):
        a = s.attributes or {}
        if a.get("gen_ai.operation.name") != "chat":
            continue
        call = a.get("gen_ai.agent.call.id", "")
        secs = (s.end_time - s.start_time) / 1e9
        cost = a.get("operation.cost")
        out.append(
            f"## {a.get('gen_ai.agent.name', '?')} · {a.get('gen_ai.response.model') or a.get('gen_ai.request.model')}"
            f" · {secs:.1f}s · {a.get('gen_ai.usage.input_tokens', 0):,} in / "
            f"{a.get('gen_ai.usage.output_tokens', 0):,} out" + (f" · ${cost:.4f}" if cost else "")
        )
        inputs = _load(a.get("gen_ai.input.messages")) or []
        if call not in seen:
            instr = _load(a.get("gen_ai.system_instructions")) or []
            text = "\n\n".join(_elide_paper(i.get("content", "")) for i in instr)
            out.append(f"<details><summary>Instructions</summary>\n\n```\n{text}\n```\n</details>")
        out.append(_messages(inputs[seen.get(call, 0) :]))
        out.append(_messages(_load(a.get("gen_ai.output.messages"))))
        seen[call] = len(inputs) + 1
    out.append("## Progress log\n\n```\n" + "\n".join(lines) + "\n```")
    return "\n\n".join(out) + "\n"


def write(directory: Path, spans: CaseSpans, log: CaseLog) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for case, case_spans in spans.spans.items():
        name = re.sub(r"[^\w.-]", "_", case)
        (directory / f"{name}.md").write_text(render(case, case_spans, log.lines[case]))
        with (directory / f"{name}.jsonl").open("w") as f:
            for s in sorted(case_spans, key=lambda s: s.start_time):
                row = {
                    "name": s.name,
                    "start": s.start_time,
                    "end": s.end_time,
                    "attributes": {k: _load(v) for k, v in (s.attributes or {}).items()},
                }
                f.write(json.dumps(row, default=str) + "\n")
