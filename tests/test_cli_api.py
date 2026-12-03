import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import scholar_digest as sd
from scholar_digest import agent as agent_mod
from scholar_digest import cli
from tests.test_agents import PAPER


def answer_model():
    def fn(messages, info):
        n = sum("New question" in str(m) for m in messages)  # follow-ups carry history
        claim = {"source_id": "s1", "quote": "Treated mice slept 20% longer"}
        md = f"Answer {n}: mice slept longer [1]."
        return ModelResponse(
            parts=[ToolCallPart("final_result", {"markdown": md, "claims": [claim]})]
        )

    return FunctionModel(fn)


@pytest.fixture
def offline_cli(monkeypatch):
    monkeypatch.setattr(cli, "load", lambda source: PAPER)
    with agent_mod.agent.override(model=answer_model()):
        yield


def test_cli_text_output(offline_cli, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["10.1/x", "What happened?", "--level", "young learner"])
    out = capsys.readouterr().out
    assert exit_.value.code == 0
    assert "Answer 0: mice slept longer [1]." in out and '[1] s1 ✓: "Treated mice' in out


def test_cli_json_and_interactive_followups(offline_cli, capsys, monkeypatch):
    answers = iter(["And then?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    with pytest.raises(SystemExit):
        cli.main(["10.1/x", "--json", "-i"])
    out, docs, pos = capsys.readouterr().out, [], 0
    decoder = json.JSONDecoder()
    while pos < len(out.rstrip()):
        doc, pos = decoder.raw_decode(out, pos)
        docs.append(doc)
        pos += len(out[pos:]) - len(out[pos:].lstrip())
    assert [d["answer"]["markdown"][:8] for d in docs] == ["Answer 0", "Answer 1"]
    assert docs[1]["answer"]["claims"][0]["verified"] is True


def test_cli_reports_unloadable_paper(monkeypatch, capsys):
    monkeypatch.setattr(agent_mod, "load_paper", lambda s: None)
    with pytest.raises(SystemExit) as exit_:
        cli.main(["10.1/missing"])
    assert exit_.value.code == 1 and "Couldn't get the full text" in capsys.readouterr().err


def test_programmatic_ask_sync_accepts_identifier(monkeypatch):
    seen = []
    monkeypatch.setattr(agent_mod, "load", lambda source: seen.append(source) or PAPER)
    with agent_mod.agent.override(model=answer_model()):
        res = sd.ask_sync("10.1/x", "What happened?", sd.ReaderProfile(level="undergrad"))
    assert seen == ["10.1/x"] and res.answer.claims[0].verified


def test_load_reads_local_pdf_paths(monkeypatch, tmp_path):
    pdf = tmp_path / "mine.pdf"
    pdf.write_bytes(b"%PDF-fake")
    monkeypatch.setattr(
        agent_mod, "load_upload", lambda data, name: PAPER.model_copy(update={"source": "upload"})
    )
    assert sd.load(pdf).source == "upload"


def test_cli_tier_and_model_resolution(monkeypatch):
    seen = []

    async def fake_ask(paper, question, profile, model, history, extra):
        seen.append(model)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "load", lambda source: PAPER)
    monkeypatch.setattr(cli, "ask", fake_ask)
    for argv in (
        ["x"],
        ["x", "--tier", "high"],
        ["x", "--model", "google_carbon"],
        ["x", "--model", "anthropic/claude-haiku-5.5"],
    ):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert seen == [
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-opus-5.5",
        "google/gemini-4-carbon",
        "anthropic/claude-haiku-5.5",
    ]
