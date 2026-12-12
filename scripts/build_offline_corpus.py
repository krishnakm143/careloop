#!/usr/bin/env python3
"""Build the offline evidence / trial corpus from the recorded real API responses.

The evidence and trial-scout agents work without network access. When PubMed or ClinicalTrials.gov cannot
be reached (offline demo, CI, replay mode without a matching fixture) they search this corpus instead:

* ``data/offline/pubmed.json``  every PubMed article in the recorded E-utilities ``efetch`` responses
* ``data/offline/trials.json``  every study in the recorded ClinicalTrials.gov v2 responses

Nothing here is written by hand: each record is parsed from a response recorded from the real API under
``tests/fixtures/http`` (see NOTES.md), and keeps its source URL and recording time. Re-run after recording
new fixtures:  ``python scripts/build_offline_corpus.py``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careloop.clinical.pubmed import parse_efetch  # noqa: E402
from careloop.clinical.trials import parse_study  # noqa: E402


def _records(directory: Path):
    for path in sorted(directory.glob("*.json*")):
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        yield json.loads(raw)


def build(fixtures: Path, out: Path) -> dict[str, int]:
    articles: dict[str, dict] = {}
    for rec in _records(fixtures / "eutils.ncbi.nlm.nih.gov"):
        if not rec["request"]["url"].endswith("efetch.fcgi") or rec["status"] != 200:
            continue
        body = rec["body"] if isinstance(rec["body"], str) else json.dumps(rec["body"])
        for art in parse_efetch(body):
            if art.abstract:
                articles[art.pmid] = {**art.model_dump(mode="json"), "recorded_at": rec["recorded_at"]}
    trials: dict[str, dict] = {}
    for rec in _records(fixtures / "clinicaltrials.gov"):
        if rec["status"] != 200:
            continue
        body = rec["body"] if isinstance(rec["body"], dict) else json.loads(rec["body"])
        for study in body.get("studies", [body] if "protocolSection" in body else []):
            trial = parse_study(study)
            data = trial.model_dump(mode="json")
            data["locations"] = data["locations"][:10]
            trials[trial.nct_id] = {**data, "recorded_at": rec["recorded_at"]}
    out.mkdir(parents=True, exist_ok=True)
    note = "Derived by scripts/build_offline_corpus.py from real API responses recorded under tests/fixtures/http."
    (out / "pubmed.json").write_text(json.dumps({"note": note, "articles": sorted(articles.values(), key=lambda a: a["pmid"])},
                                                indent=1, ensure_ascii=False) + "\n")
    (out / "trials.json").write_text(json.dumps({"note": note, "trials": sorted(trials.values(), key=lambda t: t["nct_id"])},
                                                indent=1, ensure_ascii=False) + "\n")
    return {"articles": len(articles), "trials": len(trials)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixtures", type=Path, default=ROOT / "tests" / "fixtures" / "http")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "offline")
    args = ap.parse_args(argv)
    counts = build(args.fixtures, args.out)
    print(f"wrote {counts['articles']} PubMed articles and {counts['trials']} trials to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
