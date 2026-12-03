# scholar_digest/etl.py
"""Fetch a paper by DOI/URL or from an uploaded PDF and turn it into a typed Paper."""

import hashlib
import io
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urljoin

import feedparser
import httpx
import pdfplumber
from bs4 import BeautifulSoup

from scholar_digest.paper import Figure, Paper, Section

CACHE_DIR = (
    Path(os.getenv("SCHOLAR_DIGEST_CACHE", Path.home() / ".cache" / "scholar-digest")) / "http"
)
MAX_BYTES = 25_000_000
HEADERS = {"User-Agent": "ScholarDigestAI/2.0 (open-source paper explainer)"}
CAPTION_RE = re.compile(r"^\s*(?:Fig\.?|Figure)\s*(\d+)\b", re.IGNORECASE | re.MULTILINE)
PMC_S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
log = logging.getLogger("scholar_digest")


def fetch(url: str, params: dict | None = None) -> bytes | None:
    """HTTPS GET with timeout, size cap and disk cache. None on any failure.

    shortcut: the cache never expires and is per-instance; add a TTL if citing-work
    lookups go stale, or a shared store if this ever serves many users.
    """
    if not url.startswith("https://"):
        return None
    full_url = str(httpx.Request("GET", url, params=params).url)
    path = CACHE_DIR / hashlib.sha256(full_url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    try:
        with (
            httpx.Client(follow_redirects=True, timeout=60, headers=HEADERS) as client,
            client.stream("GET", full_url) as r,
        ):
            if r.status_code != 200 or not str(r.url).startswith("https://"):
                return None
            body = bytearray()
            for chunk in r.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    return None
    except httpx.HTTPError:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(body))
    return bytes(body)


def fetch_json(url: str, params: dict | None = None) -> dict | None:
    body = fetch(url, params)
    try:
        return json.loads(body) if body else None
    except ValueError:
        return None


def _extract_doi_suffix(raw_doi: str) -> str:
    """Strip known prefixes like https://doi.org/ or doi:."""
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_doi.strip())
    return re.sub(r"^doi:", "", doi)


def _extract_arxiv_id(raw_doi: str) -> str | None:
    for marker in ("arxiv.org/abs/", "arxiv.org/pdf/", "arxiv."):
        if marker in raw_doi:
            return raw_doi.split(marker, 1)[1].removesuffix(".pdf")
    return None


def _text(el) -> str:
    return " ".join(el.get_text(" ", strip=True).split()) if el else ""


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)


# --- JATS (Europe PMC, bioRxiv) ------------------------------------------------


def parse_jats(xml: str | bytes, image_base: str | None = None, **meta) -> Paper:
    """Structured sections, figures (caption, in-text mentions, image) and licence."""
    soup = BeautifulSoup(xml, "xml")

    mentions: dict[str, list[str]] = {}
    for xref in soup.find_all("xref", {"ref-type": "fig"}):
        para, label = xref.find_parent("p"), _text(xref)
        if not para or not label:
            continue
        sentence = next((s for s in _sentences(_text(para)) if label in s), None)
        for rid in (xref.get("rid") or "").split():
            if sentence and sentence not in mentions.setdefault(rid, []) and len(mentions[rid]) < 3:
                mentions[rid].append(sentence)

    figures = []
    for i, fig in enumerate(soup.find_all("fig"), 1):
        fid = fig.get("id") or f"fig{i}"
        graphic = fig.find("graphic")
        href = graphic.get("xlink:href") or graphic.get("href") if graphic else None
        if href and image_base:
            href = urljoin(image_base, href if "." in href.rsplit("/", 1)[-1] else href + ".jpg")
        figures.append(
            Figure(
                id=fid,
                label=_text(fig.find("label")),
                caption=_text(fig.find("caption")),
                mentions=mentions.get(fid, []),
                image_url=href if image_base else None,
            )
        )
        fig.decompose()  # captions live on the Figure, not in section text

    lic = soup.find("license")
    license_ = meta.pop("license", None) or (
        (lic.get("xlink:href") or lic.get("href") or _text(lic)[:200]) if lic else None
    )
    contribs = soup.select("contrib[contrib-type=author] name")
    names = [f"{_text(n.find('given-names'))} {_text(n.find('surname'))}".strip() for n in contribs]
    authors = ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")

    abstract = _text(soup.find("abstract"))
    sections = [Section(id="abstract", heading="Abstract", text=abstract)] if abstract else []
    body = soup.find("body")
    top_secs = body.find_all("sec", recursive=False) if body else []
    for i, sec in enumerate(top_secs, 1):
        sections.append(Section(id=f"s{i}", heading=_text(sec.find("title")), text=_text(sec)))
    if body and not top_secs:
        sections.append(Section(id="s1", heading="Body", text=_text(body)))

    return Paper(
        title=meta.pop("title", None) or _text(soup.find("article-title")) or "Untitled",
        authors=meta.pop("authors", None) or authors,
        abstract=abstract,
        sections=sections,
        figures=figures,
        license=license_,
        source="jats",
        **meta,
    )


def doi_to_pmcid(doi: str) -> dict | None:
    """Retrieve PMCID from Europe PMC by DOI."""
    data = fetch_json(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        {"query": f'DOI:"{_extract_doi_suffix(doi)}"', "format": "json"},
    )
    papers = (data or {}).get("resultList", {}).get("result", [])
    if papers and "pmcid" in papers[0]:
        return {
            "pmcid": papers[0]["pmcid"],
            "title": papers[0].get("title", "Unknown title"),
            "authors": papers[0].get("authorString", "Unknown authors"),
        }
    return None


def get_europe_pmc_fulltext(pmcid: str) -> bytes | None:
    """Retrieve full text (JATS XML) from Europe PMC by PMCID."""
    return fetch(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")


def load_pmc(pmcid: str, doi: str | None = None, **meta) -> Paper | None:
    xml = get_europe_pmc_fulltext(pmcid)
    if not xml:
        return None
    # shortcut: assumes article version 1 in the PMC open-data bucket; images of later
    # versions 404 and get_figure falls back to caption-only.
    paper = parse_jats(xml, image_base=f"{PMC_S3}/{pmcid}.1/", doi=doi, **meta)
    return paper if len(paper.full_text()) >= 1_000 else None


def extract_text_pubmed(doi: str) -> Paper | None:
    data = doi_to_pmcid(doi)
    if not data:
        return None
    return load_pmc(data["pmcid"], doi=_extract_doi_suffix(doi), title=data["title"])


# --- bioRxiv / arXiv / PDFs ----------------------------------------------------


def get_biorxiv_metadata(raw_doi: str) -> dict | None:
    """Latest version's metadata from the bioRxiv API."""
    url = f"https://api.biorxiv.org/details/biorxiv/{_extract_doi_suffix(raw_doi)}/na/json"
    collection = (fetch_json(url) or {}).get("collection", [])
    return collection[-1] if collection else None


def extract_biorxiv(doi: str) -> Paper | None:
    meta = get_biorxiv_metadata(doi)
    if not meta:
        return None
    common = {"doi": meta["doi"], "title": meta.get("title", ""), "license": meta.get("license")}
    if meta.get("jatsxml") and (xml := fetch(meta["jatsxml"])):
        return parse_jats(xml, image_base=meta["jatsxml"], **common)
    pdf_url = f"https://www.biorxiv.org/content/{meta['doi']}v{meta.get('version', '1')}.full.pdf"
    pdf = fetch(pdf_url)
    return parse_pdf(pdf, **common) if pdf else None


def get_arxiv_metadata(doi: str):
    arxiv_id = _extract_arxiv_id(doi)
    body = arxiv_id and fetch("https://export.arxiv.org/api/query", {"id_list": arxiv_id})
    entries = feedparser.parse(body).get("entries", []) if body else []
    return entries[-1] if entries else None


def extract_arxiv(doi: str) -> Paper | None:
    meta = get_arxiv_metadata(doi)
    if not meta:
        return None
    pdf_url = next((link["href"] for link in meta["links"] if link.get("title") == "pdf"), None)
    pdf = pdf_url and fetch(pdf_url.replace("http://", "https://"))
    if not pdf:
        return None
    return parse_pdf(pdf, title=" ".join(meta.get("title", "").split()), doi=meta.get("id"))


def parse_pdf(pdf: bytes, title: str = "Uploaded PDF", source="pdf", **meta) -> Paper | None:
    """One section per page; figures found from caption lines ('Figure 2 ...')."""
    sections, figures, seen = [], [], set()
    try:
        with pdfplumber.open(io.BytesIO(pdf)) as doc:
            for page_no, page in enumerate(doc.pages, 1):
                text = page.extract_text(x_tolerance=1.5) or ""  # default merges words
                sections.append(Section(id=f"p{page_no}", heading=f"Page {page_no}", text=text))
                # shortcut: first line-start "Figure N" is taken as the caption; switch to a
                # layout-aware parser if evals show wrong captions.
                for m in CAPTION_RE.finditer(text):
                    if m.group(1) not in seen:
                        seen.add(m.group(1))
                        figures.append(
                            Figure(
                                id=f"fig{m.group(1)}",
                                label=f"Figure {m.group(1)}",
                                caption=text[m.start() : m.start() + 600].strip(),
                                page=page_no,
                            )
                        )
    except Exception:  # noqa: BLE001 - pdfplumber raises many types on malformed files
        return None
    if sum(len(s.text) for s in sections) < 1_000:
        return None  # scanned or empty PDF
    return Paper(
        title=title, sections=sections, figures=figures, source=source, pdf_bytes=pdf, **meta
    )


def extract_url_pdf(url: str) -> Paper | None:
    body = fetch(url)
    return parse_pdf(body, title=url) if body and body.startswith(b"%PDF") else None


def load_paper(identifier: str) -> Paper | None:
    """DOI, doi.org link, arXiv link or https PDF URL -> Paper, trying each source in turn."""
    doi = identifier.strip().lower()
    attempts = []
    if "arxiv" in doi:
        attempts.append(("arXiv (PDF)", lambda: extract_arxiv(doi)))
    if "10.1101" in doi:
        attempts.append(("bioRxiv (JATS, then PDF)", lambda: extract_biorxiv(doi)))
    attempts.append(("Europe PMC (JATS)", lambda: extract_text_pubmed(doi)))
    if identifier.strip().startswith("https://"):
        attempts.append(("the link as a PDF", lambda: extract_url_pdf(identifier.strip())))
    for name, attempt in attempts:
        if (paper := attempt()) is not None:
            log.info("  Got full text from %s", name)
            return paper
        log.info("  Not available from %s", name)
    return None


def load_upload(data: bytes, filename: str) -> Paper | None:
    return parse_pdf(data, title=filename, source="upload")


# --- Figure images -------------------------------------------------------------


def figure_image(paper: Paper, fig: Figure, max_side: int = 1400) -> bytes | None:
    """JPEG bytes for a figure: the rendered PDF page, or the JATS image, downscaled."""
    from PIL import Image  # installed with pdfplumber

    try:
        if fig.page and paper.pdf_bytes:
            import pypdfium2 as pdfium  # installed with pdfplumber

            img = pdfium.PdfDocument(paper.pdf_bytes)[fig.page - 1].render(scale=2).to_pil()
        elif fig.image_url and (raw := fetch(fig.image_url)):
            img = Image.open(io.BytesIO(raw))
        else:
            return None
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))  # bounds vision-token cost
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        return buf.getvalue()
    except Exception:  # noqa: BLE001 - corrupt image / PDF: degrade to caption-only
        return None
