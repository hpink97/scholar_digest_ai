from scholar_digest import research
from scholar_digest.etl import CAPTION_RE, parse_jats
from scholar_digest.paper import Paper, Section, quote_in
from scholar_digest.research import Candidate, dedupe, enrich, rebuild_abstract

JATS = """<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<title-group><article-title>Gut microbes and sleep</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Lee</surname><given-names>Ana</given-names></name></contrib></contrib-group>
<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"><p>CC BY</p></license></permissions>
<abstract><p>We studied mice. Sleep improved by 20%.</p></abstract></article-meta></front>
<body><sec><title>Results</title><p>Treated mice slept longer than controls (<xref ref-type="fig" rid="F1">Fig. 1a</xref>). Nothing else changed.</p>
<fig id="F1"><label>Figure 1</label><caption><p>Sleep duration by group.</p></caption><graphic xlink:href="fig1"/></fig></sec>
<sec><title>Discussion</title><p>Microbes matter.</p></sec></body></article>"""


def test_parse_jats_structure_figures_licence():
    p = parse_jats(JATS, image_base="https://host/PMC1.1/")
    assert p.title == "Gut microbes and sleep" and p.authors == "Ana Lee"
    assert p.license == "https://creativecommons.org/licenses/by/4.0/" and p.figures_displayable
    assert [s.id for s in p.sections] == ["abstract", "s1", "s2"]
    assert "Sleep duration by group" not in p.text_for("s1")  # caption moved to the figure
    fig = p.figures[0]
    assert (fig.id, fig.label, fig.caption) == ("F1", "Figure 1", "Sleep duration by group.")
    assert fig.image_url == "https://host/PMC1.1/fig1.jpg"
    assert fig.mentions == ["Treated mice slept longer than controls ( Fig. 1a )."]
    assert quote_in("treated mice slept longer than controls", p.text_for("F1"))


def test_quote_in_normalises_but_rejects_fabrication():
    src = "The effect was “large” (p < 0.01) and pro-\ntein levels rose."
    assert quote_in('The effect was "large" (p<0.01)', src)
    assert quote_in("protein levels rose", src)
    assert quote_in("The effect was ... protein levels rose", src)
    assert not quote_in("The effect was small", src)
    assert not quote_in("effect", src)  # too short to ground anything
    assert not quote_in("anything at all", None)


def test_caption_regex_only_matches_line_starts():
    text = "as shown in Figure 3 above\nFigure 2: Model architecture.\nFig. 4 Results"
    assert [m.group(1) for m in CAPTION_RE.finditer(text)] == ["2", "4"]


def test_rebuild_abstract_and_dedupe():
    assert rebuild_abstract({"world": [1], "hello": [0], "again": [2]}) == "hello world again"
    cands = [
        Candidate(id="W1", title="A Study", abstract="x"),
        Candidate(id="W2", title="A study!", abstract="x"),  # same title, other id
        Candidate(id="W3", title="No abstract"),  # nothing to read
        Candidate(id="W4", title="Main paper", abstract="x"),
    ]
    assert [c.id for c in dedupe(cands, exclude={"W4"})] == ["W1"]


def test_outline_and_text_for():
    p = Paper(title="t", sections=[Section(id="p1", heading="Page 1", text="one two")])
    assert p.outline() == "[p1] Page 1 (2 words)" and p.text_for("nope") is None
    assert not p.figures_displayable  # no licence, not an upload


def test_upload_is_linked_by_its_printed_doi_only_if_the_title_matches(monkeypatch):
    page1 = "Gut microbes and sleep\nA. Lee\ndoi:10.1234/gut.5. Cites 10.9/other."
    works = {
        "10.1234/gut.5": {"id": "https://openalex.org/W1", "title": "Gut microbes and sleep"},
        "10.9/other": {"id": "https://openalex.org/W2", "title": "Unrelated work on stars"},
    }
    monkeypatch.setattr(research, "lookup_doi", works.get)

    def upload(text):
        return Paper(
            title="mine.pdf",
            source="upload",
            sections=[Section(id="p1", heading="Page 1", text=text)],
        )

    p = enrich(upload(page1))
    assert (p.doi, p.work_id, p.title) == ("10.1234/gut.5", "W1", "Gut microbes and sleep")
    p = enrich(upload("Some other paper\nCites 10.9/other."))  # a reference's DOI: not this paper
    assert (p.doi, p.work_id, p.title) == (None, None, "mine.pdf")
