import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel


def says(**output) -> FunctionModel:
    """A model whose structured output is always `output`."""
    return FunctionModel(
        lambda messages, info: ModelResponse(parts=[ToolCallPart("final_result", output)])
    )


def gate_says(needs: bool) -> FunctionModel:
    return says(needs_literature=needs)


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    from scholar_digest import agent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")  # models are overridden; never called
    monkeypatch.setattr("scholar_digest.etl.CACHE_DIR", tmp_path / "cache")
    # Tests assume these budgets, whatever config.py is tuned to.
    monkeypatch.setattr("scholar_digest.config.MAX_RESEARCH_CALLS", 2)
    monkeypatch.setattr("scholar_digest.config.MAX_PAPERS_PER_RESEARCH", 3)
    with (
        agent.gate.override(model=gate_says(False)),
        agent.classifier.override(model=says(study_type="lab or animal experiment")),
        agent.guard.override(model=says(scope="about the research")),
        agent.citation_check.override(model=says(backed=True)),
    ):
        yield
