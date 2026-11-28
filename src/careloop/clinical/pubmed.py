"""PubMed via NCBI E-utilities (esearch + efetch), https://www.ncbi.nlm.nih.gov/books/NBK25501/.

Respectful by construction: the shared HTTP client limits eutils.ncbi.nlm.nih.gov to 3 req/s
(10 req/s is allowed with ``NCBI_API_KEY``; the key is sent but never written to fixtures), sends a
``tool`` identifier, and caches responses on disk.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

from pydantic import BaseModel, Field

from careloop.clinical.http import HttpClient, default_client
from careloop.models import SourceRef

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
TOOL = "careloop"


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    abstract: str = ""
    journal: str | None = None
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_types: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    url: str
    source: SourceRef

    @property
    def citation(self) -> str:
        first = self.authors[0] if self.authors else "Anon"
        etal = " et al." if len(self.authors) > 1 else ""
        return f"{first}{etal} {self.title} {self.journal or ''} {self.year or ''}. PMID {self.pmid}".strip()


class PubMedSearchResult(BaseModel):
    query: str
    count: int
    pmids: list[str]
    query_translation: str | None = None


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _year(article: ET.Element) -> int | None:
    for path in (".//Article/Journal/JournalIssue/PubDate/Year", ".//Article/ArticleDate/Year",
                 ".//PubmedData/History/PubMedPubDate[@PubStatus='pubmed']/Year"):
        el = article.find(path)
        if el is not None and (el.text or "").strip().isdigit():
            return int(el.text.strip())
    md = article.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
    if md is not None and md.text:
        m = re.search(r"(19|20)\d{2}", md.text)
        if m:
            return int(m.group(0))
    return None


def parse_efetch(xml_text: str) -> list[PubMedArticle]:
    """Parse ``efetch.fcgi?db=pubmed&retmode=xml`` output (PubmedArticleSet)."""
    root = ET.fromstring(xml_text)
    out: list[PubMedArticle] = []
    for art in root.findall("PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        if not pmid:
            continue
        parts = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            label = ab.get("Label")
            txt = _text(ab)
            if txt:
                parts.append(f"{label}: {txt}" if label and label.upper() != "UNLABELLED" else txt)
        authors = []
        for au in art.findall(".//Article/AuthorList/Author"):
            last, init = au.findtext("LastName"), au.findtext("Initials")
            coll = au.findtext("CollectiveName")
            if last:
                authors.append(f"{last} {init or ''}".strip())
            elif coll:
                authors.append(coll.strip())
        doi = None
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = (aid.text or "").strip() or None
        journal = art.findtext(".//Article/Journal/ISOAbbreviation") or art.findtext(".//Article/Journal/Title")
        title = _text(art.find(".//Article/ArticleTitle"))
        url = PUBMED_URL.format(pmid=pmid)
        out.append(PubMedArticle(
            pmid=pmid,
            title=title,
            abstract="\n".join(parts),
            journal=journal,
            year=_year(art),
            authors=authors,
            doi=doi,
            publication_types=[_text(p) for p in art.findall(".//Article/PublicationTypeList/PublicationType")],
            mesh_terms=[_text(m.find("DescriptorName")) for m in art.findall(".//MeshHeadingList/MeshHeading")],
            url=url,
            source=SourceRef(kind="pubmed", id=pmid, url=url, label=title[:120]),
        ))
    return out


class PubMedClient:
    def __init__(self, http: HttpClient | None = None, api_key: str | None = None):
        self._http = http
        self.api_key = api_key if api_key is not None else os.getenv("NCBI_API_KEY")

    @property
    def http(self) -> HttpClient:
        return self._http or default_client()

    def _params(self, **kw: object) -> dict:
        p = {"db": "pubmed", "tool": TOOL, **kw}
        if self.api_key:
            p["api_key"] = self.api_key
        return p

    def esearch(self, query: str, n: int = 10, sort: str = "relevance", mindate: str | None = None,
                maxdate: str | None = None) -> PubMedSearchResult:
        params = self._params(term=query, retmode="json", retmax=n, sort=sort)
        if mindate or maxdate:
            params.update(datetype="pdat", mindate=mindate or "1900", maxdate=maxdate or "3000")
        data = self.http.get_json(f"{EUTILS}/esearch.fcgi", params)
        res = data.get("esearchresult", {})
        return PubMedSearchResult(query=query, count=int(res.get("count", 0) or 0), pmids=res.get("idlist", []),
                                  query_translation=res.get("querytranslation"))

    def efetch(self, pmids: list[str]) -> list[PubMedArticle]:
        pmids = list(dict.fromkeys(str(p).strip() for p in pmids if str(p).strip()))
        if not pmids:
            return []
        out: list[PubMedArticle] = []
        for i in range(0, len(pmids), 100):  # efetch is happiest with <=200 ids per call
            chunk = pmids[i:i + 100]
            xml = self.http.get_text(f"{EUTILS}/efetch.fcgi", self._params(id=",".join(chunk), retmode="xml"))
            out.extend(parse_efetch(xml))
        order = {p: i for i, p in enumerate(pmids)}
        return sorted(out, key=lambda a: order.get(a.pmid, 1 << 30))

    def search(self, query: str, n: int = 5, sort: str = "relevance", mindate: str | None = None) -> list[PubMedArticle]:
        res = self.esearch(query, n=n, sort=sort, mindate=mindate)
        return self.efetch(res.pmids)


@lru_cache(maxsize=256)
def _cached_fetch(pmids: tuple[str, ...], mode: str) -> tuple[PubMedArticle, ...]:
    return tuple(PubMedClient().efetch(list(pmids)))


def fetch(pmids: list[str]) -> list[PubMedArticle]:
    return [a.model_copy(deep=True) for a in _cached_fetch(tuple(str(p) for p in pmids), default_client().mode)]
