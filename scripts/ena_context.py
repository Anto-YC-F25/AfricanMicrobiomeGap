#!/usr/bin/env python3
"""Recover the study text that submitters left out of their sample records.

    python scripts/ena_context.py            # use the cache
    python scripts/ena_context.py --refresh  # re-fetch from ENA and PubMed

``ena_metadata.py`` finds that most African samples record no age, sex, setting
or disease. Some of that information exists, just not in the archive: it is in
the study description the submitter wrote, or in the paper they published. This
fetches both so the strata can be backfilled from text when the structured
field is empty.

Two sources, in decreasing order of trust:

  ENA study DESCRIPTION   written by the submitter, always about this cohort
  PubMed abstract         richer, but only as good as the title match

ENA project records almost never carry a PubMed cross-reference, so the link
has to be made by matching titles. That is a guess, and a wrong guess would
import another cohort's metadata into this one. Matches are therefore accepted
only above a token-overlap threshold, and the score is written to the output so
a reader can see how many studies were linked and how confidently.

Output: ``data/ena_africa_study_context.csv``, one row per African study.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_studies import efetch, esearch

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUT = DATA / "ena_africa_study_context.csv"
BROWSER = "https://www.ebi.ac.uk/ena/browser/api/xml"

# Studies per XML request.
BATCH = 40

# Token overlap required before a PubMed record is accepted as the publication
# of an ENA study. Set from inspection: real matches sit near 1.0 because the
# submitter usually pastes the paper title, and the false matches seen during
# development sat below 0.4. Anything between is left unlinked rather than
# guessed, since an unlinked study only loses backfill while a wrong link
# would attribute another cohort's participants to this one.
MATCH_THRESHOLD = 0.6

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "and", "or", "for", "with", "from",
    "to", "by", "is", "are", "was", "were", "be", "at", "as", "its", "their",
    "study", "analysis", "data", "sequencing", "project", "raw", "reads",
}

# Vocabulary shared by every study in this corpus. These words carry no
# evidence that two titles describe the same cohort: "16S rRNA gene Raw
# sequence reads" scored a perfect match against a coral microbiome paper
# because all four of its surviving words were of this kind.
GENERIC = {
    "16s", "rrna", "rna", "gene", "genes", "sequence", "sequences", "amplicon",
    "metagenome", "metagenomic", "metagenomics", "microbiome", "microbiomes",
    "microbiota", "gut", "human", "humans", "stool", "stools", "faecal",
    "fecal", "feces", "faeces", "dna", "illumina", "shotgun", "wgs", "sample",
    "samples", "bacterial", "bacteria", "profiling", "survey", "cohort",
}

# Informative tokens two titles must share before a link is believed. One
# shared word is coincidence in a corpus where every title is about gut
# microbiomes; two specific ones, such as a country and a condition, are not.
MIN_SHARED_INFORMATIVE = 2


def tokens(title: str) -> set[str]:
    # Deliberately not search_studies.normalise_title, which strips whitespace
    # to build a deduplication key and would return one unsplittable token.
    return {t for t in re.findall(r"[a-z0-9]+", title.lower())
            if t not in STOPWORDS and len(t) > 2}


def informative(title: str) -> set[str]:
    return tokens(title) - GENERIC


def similarity(a: str, b: str) -> float:
    """Token overlap, normalised by the shorter title.

    Jaccard would penalise the common case where an ENA title is a truncated
    or extended form of the paper title, so this asks what fraction of the
    shorter title's words appear in the longer one.
    """
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def african_studies() -> list[str]:
    path = DATA / "ena_africa_studies.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_survey.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        return [r["study_accession"] for r in csv.DictReader(handle)
                if r["study_accession"]]


def fetch_studies(accessions: list[str]) -> dict[str, dict[str, str]]:
    """Study accession -> {title, description} from the ENA project XML."""
    out: dict[str, dict[str, str]] = {}
    batches = [accessions[i:i + BATCH]
               for i in range(0, len(accessions), BATCH)]
    for n, batch in enumerate(batches, 1):
        url = f"{BROWSER}/{','.join(batch)}"
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                root = ET.fromstring(resp.read())
        except (urllib.error.URLError, ET.ParseError) as exc:
            print(f"  study batch {n} failed ({exc})")
            continue
        for node in list(root.findall(".//PROJECT")) + list(root.findall(".//STUDY")):
            acc = node.get("accession") or ""
            title = (node.findtext("TITLE")
                     or node.findtext(".//STUDY_TITLE") or "").strip()
            desc = (node.findtext("DESCRIPTION")
                    or node.findtext(".//STUDY_ABSTRACT") or "").strip()
            if acc:
                out[acc] = {"title": title, "description": desc}
        print(f"  studies {n}/{len(batches)}", end="\r", flush=True)
    print(f"  fetched descriptions for {len(out)} studies")
    return out


def link_pubmed(studies: dict[str, dict[str, str]],
                api_key: str | None) -> dict[str, dict[str, str]]:
    """Best-effort study -> publication link, by title."""
    candidates: dict[str, list[str]] = {}
    for n, (acc, rec) in enumerate(studies.items(), 1):
        title = rec["title"]
        if not informative(title):
            # Titles like "Infant stool metagenomic datasets" are built
            # entirely from corpus-generic words and would match anything.
            continue
        try:
            # Free text first. A "[Title]" phrase search looks stricter and is,
            # but it returns nothing for most of these titles, because
            # submitters paste versions with punctuation and subtitles that
            # PubMed's phrase index does not carry.
            pmids = esearch(title, 5, api_key)
            if not pmids:
                pmids = esearch(" ".join(sorted(tokens(title))[:12]), 5, api_key)
        except Exception as exc:  # network or malformed query
            print(f"  esearch failed for {acc}: {exc}")
            continue
        if pmids:
            candidates[acc] = pmids
        print(f"  searched {n}/{len(studies)}", end="\r", flush=True)
        time.sleep(0.11 if api_key else 0.34)

    wanted = sorted({p for pmids in candidates.values() for p in pmids})
    print(f"\n  {len(wanted)} candidate PubMed records to fetch")
    if not wanted:
        return {}
    articles = {a["pmid"]: a for a in efetch(wanted, api_key)}

    linked: dict[str, dict[str, str]] = {}
    for acc, pmids in candidates.items():
        best, score = None, 0.0
        for pmid in pmids:
            article = articles.get(pmid)
            if not article:
                continue
            shared = informative(studies[acc]["title"]) & informative(article["title"])
            if len(shared) < MIN_SHARED_INFORMATIVE:
                continue
            s = similarity(studies[acc]["title"], article["title"])
            if s > score:
                best, score = article, s
        if best and score >= MATCH_THRESHOLD:
            linked[acc] = {"pmid": best["pmid"], "title": best["title"],
                           "abstract": best["abstract"],
                           "score": f"{score:.2f}"}
    return linked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--api-key", default=None,
                        help="NCBI API key, raises the rate limit")
    args = parser.parse_args()

    if OUT.exists() and not args.refresh:
        print(f"using cached {OUT.relative_to(REPO)} (--refresh to re-fetch)")
        return

    accessions = african_studies()
    print(f"{len(accessions)} African studies")
    studies = fetch_studies(accessions)
    linked = link_pubmed(studies, args.api_key)

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study_accession", "ena_title", "ena_description",
                         "pmid", "match_score", "pubmed_title", "abstract"])
        for acc in accessions:
            rec = studies.get(acc, {"title": "", "description": ""})
            pub = linked.get(acc, {})
            writer.writerow([acc, rec["title"], rec["description"],
                             pub.get("pmid", ""), pub.get("score", ""),
                             pub.get("title", ""), pub.get("abstract", "")])

    with_desc = sum(1 for r in studies.values() if r["description"])
    print(f"\n  {with_desc}/{len(accessions)} studies have an ENA description")
    print(f"  {len(linked)}/{len(accessions)} matched a PubMed abstract "
          f"at overlap >= {MATCH_THRESHOLD}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
