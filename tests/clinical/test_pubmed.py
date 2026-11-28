"""PubMed E-utilities search + efetch XML parsing."""
from __future__ import annotations

from careloop.clinical.pubmed import PubMedClient, parse_efetch

BEERS_PMID = "37139824"
BEERS_QUERY = "American Geriatrics Society 2023 updated AGS Beers Criteria potentially inappropriate medication"


def test_esearch_finds_beers_2023():
    res = PubMedClient().esearch(BEERS_QUERY, n=5)
    assert res.count >= 1 and BEERS_PMID in res.pmids


def test_efetch_parses_real_record():
    (art,) = PubMedClient().efetch([BEERS_PMID])
    assert art.pmid == BEERS_PMID
    assert "Beers Criteria" in art.title and "2023" in art.title
    assert art.journal == "J Am Geriatr Soc" and art.year == 2023
    assert len(art.abstract) > 300 and art.authors
    assert art.source.kind == "pubmed" and art.source.id == BEERS_PMID
    assert art.url == f"https://pubmed.ncbi.nlm.nih.gov/{BEERS_PMID}/"
    assert art.doi and art.doi.startswith("10.")


def test_search_returns_articles_in_rank_order():
    arts = PubMedClient().search("SGLT2 inhibitors chronic kidney disease outcomes randomized", n=3)
    assert 1 <= len(arts) <= 3
    assert all(a.pmid.isdigit() and a.title for a in arts)


def test_parse_structured_abstract_offline():
    xml = """<?xml version="1.0"?><PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID>
    <Article><Journal><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue>
    <ISOAbbreviation>Test J</ISOAbbreviation></Journal><ArticleTitle>A <i>trial</i> of X</ArticleTitle>
    <Abstract><AbstractText Label="BACKGROUND">Why <sup>2</sup>.</AbstractText>
    <AbstractText Label="RESULTS">It worked.</AbstractText></Abstract>
    <AuthorList><Author><LastName>Doe</LastName><Initials>J</Initials></Author>
    <Author><CollectiveName>Study Group</CollectiveName></Author></AuthorList>
    <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
    </Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId>
    </ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""
    (a,) = parse_efetch(xml)
    assert a.title == "A trial of X"
    assert a.abstract == "BACKGROUND: Why 2.\nRESULTS: It worked."
    assert a.year == 2019 and a.journal == "Test J" and a.doi == "10.1/x"
    assert a.authors == ["Doe J", "Study Group"]
    assert a.publication_types == ["Randomized Controlled Trial"]
    assert a.citation.startswith("Doe J et al.")
