import asyncio
import logging
import os
from contextlib import contextmanager

import dotenv
import streamlit as st
from pydantic_ai.exceptions import AgentRunError, UsageLimitExceeded
from streamlit.runtime.scriptrunner import get_script_run_ctx

from scholar_digest import config
from scholar_digest.agent import ReaderProfile, Result, ask, load
from scholar_digest.audience import AUDIENCES, LENGTHS
from scholar_digest.etl import figure_image, load_upload
from scholar_digest.paper import Paper
from scholar_digest.research import enrich

DEFAULT_DOI = "https://doi.org/10.1038/s41586-021-03819-2"

dotenv.load_dotenv()
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

if os.getenv("LOGFIRE_TOKEN"):  # optional tracing: `uv sync --group evals` installs logfire
    import logfire

    logfire.configure()
    logfire.instrument_pydantic_ai()


class StatusLog(logging.Handler):
    """Streams scholar_digest progress lines into a Streamlit status box."""

    def __init__(self, box):
        super().__init__(logging.INFO)
        self.box = box

    def emit(self, record: logging.LogRecord) -> None:
        if get_script_run_ctx() is not None:  # worker threads can't draw; their lines are skipped
            self.box.text(record.getMessage())


@contextmanager
def progress(label: str):
    logger = logging.getLogger("scholar_digest")
    with st.status(label, expanded=True) as box:
        handler, level = StatusLog(box), logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            yield box
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)


@st.cache_data(show_spinner=False, max_entries=50)
def load_public_paper(identifier: str) -> Paper | None:
    if identifier.lower().endswith(".pdf") and not identifier.startswith("https://"):
        return None  # never read server-side files named in the text box
    try:
        return load(identifier)
    except ValueError:
        return None


def get_paper(identifier: str | None, upload) -> Paper | None:
    """Public papers are cached across sessions; uploads only live in this session."""
    if identifier:
        key = identifier.strip()
        paper = load_public_paper(key)
    else:
        key = f"upload:{upload.name}:{upload.size}"
        if st.session_state.get("paper_key") != key:
            paper = load_upload(upload.getvalue(), upload.name)
            st.session_state["upload_paper"] = paper and enrich(paper)
        paper = st.session_state["upload_paper"]
    if st.session_state.get("paper_key") != key:  # new paper: forget the old conversation
        st.session_state["paper_key"], st.session_state["history"] = key, []
    return paper


def render(res: Result, paper: Paper) -> None:
    answer = res.answer
    st.markdown("### Answer")
    st.markdown(answer.markdown)
    for caveat in answer.caveats:
        st.caption(f"⚠️ {caveat}")

    if res.notes:
        full = sum(n.read_level == "fulltext" for n in res.notes)
        st.markdown(
            f"**Consulted {len(res.notes)} related paper(s):** "
            f"{full} full text, {len(res.notes) - full} abstract only."
        )
        with st.expander("Related papers"):
            for n in res.notes:
                st.markdown(
                    f"**{n.title}** ({n.year}) · {n.type or 'paper'} · *{n.relation}* · {n.read_level} · "
                    f"[OpenAlex](https://openalex.org/{n.work_id})\n\n{n.finding}\n\n"
                    f"> {n.quote} {'✅' if n.verified else '⚠️ quote not verified'}"
                )

    with st.expander("Sources and verified quotes"):
        for i, c in enumerate(answer.claims, 1):
            mark = "✅" if c.verified else "⚠️ not found verbatim in the source"
            st.markdown(f"**[{i}]** `{c.source_id}` {mark}\n\n> {c.quote}")

    cited = {c.source_id for c in answer.claims}
    for fig in (f for f in paper.figures if f.id in cited):
        image = figure_image(paper, fig) if paper.figures_displayable else None
        if image:
            credit = paper.authors or "the authors"
            licence = "your upload" if paper.source == "upload" else (paper.license or "")[:80]
            st.image(image, caption=f"{fig.label}. {credit}, {paper.title}. Licence: {licence}")
        elif paper.doi:
            st.markdown(
                f"{fig.label}: see the [original paper](https://doi.org/{paper.doi}) "
                "(not reproduced here: the licence does not allow it or the image is unavailable)."
            )

    u = res.usage
    cost = f" · ${u.cost:.4f}" if u.cost else ""
    st.caption(
        f"{u.requests} model requests · {u.input_tokens:,} input tokens "
        f"({u.cache_read_tokens:,} cached) · {u.output_tokens:,} output tokens{cost}"
    )


def main():
    st.set_page_config(page_title="ScholarDigestAI", page_icon="📄")
    st.title("ScholarDigestAI")
    st.markdown(
        "Understand scientific papers at your level. Enter a DOI or a link from "
        "[PubMed Central](https://pmc.ncbi.nlm.nih.gov/), [bioRxiv](https://www.biorxiv.org/) "
        "or [arXiv](https://arxiv.org/), or upload a PDF. Every claim cites a quote checked "
        "against the source, and related papers are read when your question needs them."
    )
    if not os.getenv("OPENROUTER_API_KEY"):
        st.error("Set OPENROUTER_API_KEY (environment or .env) to use this app.")
        return

    doi_option, pdf_option = "Enter a DOI 🔗", "Upload a PDF 📄"
    mode = st.radio("Choose your input method:", [doi_option, pdf_option], horizontal=True)
    identifier = upload = None
    if mode == doi_option:
        identifier = st.text_input("DOI or URL:", value=DEFAULT_DOI)
    else:
        upload = st.file_uploader("Upload a PDF file", type=["pdf"])

    question = st.text_area(
        "Ask a question or request a summary:",
        value="Please provide a summary of the key findings, and discuss their implications.",
        height=80,
    )

    with st.expander("Additional Settings ⚙️"):
        level = st.selectbox("Reader", list(AUDIENCES), index=1)
        st.caption(AUDIENCES[level].blurb)
        length = st.radio("Length", LENGTHS, index=1, horizontal=True)
        language = st.text_input("Response language:", "English")
        options = [f"{t} · {k}" for t, models in config.RESEARCH_TIERS.items() for k in models]
        tier, key = st.selectbox("Model", options).split(" · ")
        st.caption(config.RESEARCH_TIERS[tier][key]["strength"])
        model = config.research_model(key)
        extra = st.text_area("Also consider these papers (DOIs, one per line):", height=68)

    if not st.button("Ask AI"):
        return
    if not (identifier and identifier.strip()) and not upload:
        st.error("Please enter a DOI or upload a PDF.")
        return
    if not question.strip():
        st.error("Please enter a question.")
        return

    with progress("⏳ Loading paper…") as box:
        paper = get_paper(identifier, upload)
        box.update(
            label="Paper loaded" if paper else "Couldn't load the paper",
            expanded=False,
            state="complete" if paper else "error",
        )
    if paper is None:
        st.error(
            "Couldn't get the paper's full text. bioRxiv often blocks automated downloads, "
            "and paywalled papers aren't available: try uploading the PDF instead."
        )
        return
    words = sum(len(s.text.split()) for s in paper.sections)
    st.success(f"Loaded **{paper.title}** ({words:,} words, {len(paper.figures)} figures).")
    if paper.is_retracted:
        st.error("⚠️ This paper has been retracted.")

    profile = ReaderProfile(level=level, length=length, language=language)
    extra_dois = [d.strip() for d in extra.splitlines() if d.strip()]
    with progress("🤖 Working: models, papers and decisions appear here") as box:
        try:
            res = asyncio.run(
                ask(paper, question, profile, model, st.session_state["history"], extra_dois)
            )
        except UsageLimitExceeded:
            box.update(label="Stopped: token budget", state="error")
            st.error("This question hit the token budget. Try a narrower question.")
            return
        except AgentRunError as e:
            box.update(label="The AI request failed", state="error")
            st.error(f"The AI request failed: {e}")
            return
        box.update(label="Done: how this answer was built", state="complete", expanded=False)
    st.session_state["history"].append((question, res.answer.markdown))
    render(res, paper)


if __name__ == "__main__":
    main()
