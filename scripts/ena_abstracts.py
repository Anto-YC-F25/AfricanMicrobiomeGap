#!/usr/bin/env python3
"""Find the paper behind every African study, and write a dossier to read.

    python scripts/ena_abstracts.py            # use the cache
    python scripts/ena_abstracts.py --refresh  # re-query Europe PMC

``ena_context.py`` links studies to publications by matching titles, which is
guesswork: it only works when the submitter named the project after the paper,
and it needs a similarity threshold and a stopword list to avoid matching a
study called "16S rRNA gene Raw sequence reads" to a paper about coral.

Europe PMC indexes the accessions a paper cites, so asking it which article
mentions PRJNA986115 inverts the problem. The answer is authoritative rather
than probabilistic: the paper itself names the dataset. ENA project records
carry no PubMed cross-reference of their own, which is why this route is
needed at all.

Every study is then written out as a block of prose in
``data/ena_study_dossier.md``, one heading per study, with whatever text
exists. That file is the input to a reading pass by an agent, so it holds no
labels, no keyword hits and no counts: only what a human reader would be given.

Outputs:

  data/ena_study_abstracts.csv  one row per study, with the article and its
                                provenance
  data/ena_study_dossier.md     the same text laid out for reading

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_context import (MATCH_THRESHOLD, MIN_SHARED_INFORMATIVE, informative,
                         similarity)
from ena_survey import CACHE, DATA, REPO

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PORTAL = "https://www.ebi.ac.uk/ena/portal/api/search"
EPMC_CACHE = CACHE / "europepmc"

# Europe PMC asks for a contact address in the user agent so it can tell
# scripted traffic from a browser.
AGENT = "samson-perspective/1.0 (academic use; ENA study to paper linking)"


def request(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except urllib.error.URLError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def studies() -> list[dict[str, str]]:
    path = DATA / "ena_africa_studies.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_survey.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def context() -> dict[str, dict[str, str]]:
    """ENA titles and descriptions, plus any title-matched paper."""
    path = DATA / "ena_africa_study_context.csv"
    if not path.exists():
        print(f"note: {path.name} missing; run scripts/ena_context.py first")
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {r["study_accession"]: r for r in csv.DictReader(handle)}


def secondary(accessions: list[str], refresh: bool) -> dict[str, str]:
    """PRJEB24771 -> ERP106787.

    A paper may cite either form, and Europe PMC indexes the string it was
    given, so both have to be searched.
    """
    path = CACHE / "study_secondary.tsv"
    if path.exists() and not refresh:
        with path.open(newline="") as handle:
            return {r["study_accession"]: r["secondary_study_accession"]
                    for r in csv.DictReader(handle, delimiter="\t")}
    out: dict[str, str] = {}
    batch = 100
    for i in range(0, len(accessions), batch):
        chunk = accessions[i:i + batch]
        query = " OR ".join(f"study_accession={a}" for a in chunk)
        url = (f"{PORTAL}?result=study&format=tsv&limit=0"
               f"&fields=study_accession,secondary_study_accession"
               f"&query={urllib.parse.quote(query)}")
        try:
            text = request(url).decode()
        except urllib.error.URLError as exc:
            print(f"  secondary lookup failed ({exc}); continuing")
            continue
        for row in csv.DictReader(text.splitlines(), delimiter="\t"):
            out[row["study_accession"]] = row.get(
                "secondary_study_accession", "")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        w = csv.writer(handle, delimiter="\t")
        w.writerow(["study_accession", "secondary_study_accession"])
        w.writerows(sorted(out.items()))
    return out


def epmc(query: str, refresh: bool) -> list[dict]:
    """Europe PMC search, cached by query."""
    EPMC_CACHE.mkdir(parents=True, exist_ok=True)
    key = urllib.parse.quote(query, safe="")[:150]
    path = EPMC_CACHE / f"{key}.json"
    if path.exists() and not refresh:
        payload = json.loads(path.read_text())
    else:
        url = (f"{EPMC}?query={urllib.parse.quote(query)}"
               "&format=json&pageSize=10&resultType=core")
        try:
            payload = json.loads(request(url))
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            print(f"  query failed ({exc}): {query[:60]}")
            return []
        path.write_text(json.dumps(payload))
        time.sleep(0.34)
    return payload.get("resultList", {}).get("result", [])


def article(hit: dict) -> dict[str, str]:
    return {
        "pmid": hit.get("pmid") or "",
        "doi": hit.get("doi") or "",
        "article_title": (hit.get("title") or "").strip().rstrip("."),
        "journal": (hit.get("journalInfo", {}) or {}).get(
            "journal", {}).get("title", "") or "",
        "year": str(hit.get("pubYear") or ""),
        "abstract": " ".join((hit.get("abstractText") or "").split()),
    }


def by_accession(acc: str, alt: str, refresh: bool) -> tuple[list[dict], str]:
    """Papers citing the accession. The strongest available link."""
    for value, route in ((acc, "accession cited"),
                         (alt, "secondary accession cited")):
        if not value:
            continue
        hits = [h for h in epmc(f'"{value}"', refresh) if h.get("abstractText")]
        if hits:
            return hits, route
    return [], ""


def rank(hits: list[dict], own_text: str) -> list[dict]:
    """Put the paper most likely to have produced the data first.

    Citing an accession does not mean generating it. A Malawian trial of beans
    in stunted children is cited by a paper on bifidobacterial reference
    strains, and the Hadza seasonal-cycling study is cited by one on Amazonian
    temporal dynamics. Both citing papers describe a different cohort
    entirely, so taking the first hit imports the wrong participants, the
    wrong country and the wrong disease.

    Ranking by how much a candidate's title and abstract share with the
    submitter's own title and description favours the study of record, and the
    alternatives are kept so a reader can see what was set aside.
    """
    own = informative(own_text)
    if not own:
        return hits

    def overlap(hit: dict) -> tuple[float, int]:
        text = f"{hit.get('title') or ''} {hit.get('abstractText') or ''}"
        shared = own & informative(text)
        return (len(shared) / len(own), -int(hit.get("pubYear") or 9999))

    return sorted(hits, key=overlap, reverse=True)


def by_title(title: str, refresh: bool) -> tuple[list[dict], str]:
    """Fall back to the title, under the same guard as ena_context.py.

    A shared-token threshold alone is not enough: generic submitter titles
    match anything, so at least two non-generic words have to be common to
    both. Without that an ENA study called "16S rRNA gene Raw sequence reads"
    matches a paper about coral reefs.
    """
    if not title.strip():
        return [], ""
    best, score = None, 0.0
    for hit in epmc(title, refresh):
        if not hit.get("abstractText"):
            continue
        other = hit.get("title") or ""
        if len(informative(title) & informative(other)) < MIN_SHARED_INFORMATIVE:
            continue
        value = similarity(title, other)
        if value > score:
            best, score = hit, value
    if best and score >= MATCH_THRESHOLD:
        return [best], "title match"
    return [], ""


def gather(refresh: bool) -> list[dict[str, str]]:
    rows = studies()
    ctx = context()
    alt = secondary([r["study_accession"] for r in rows], refresh)
    print(f"linking {len(rows)} studies to publications via Europe PMC")

    out: list[dict[str, str]] = []
    for n, row in enumerate(rows, 1):
        acc = row["study_accession"]
        info = ctx.get(acc, {})
        ena_title = info.get("ena_title") or row.get("study_title") or ""
        hits, route = by_accession(acc, alt.get(acc, ""), refresh)
        if not hits:
            hits, route = by_title(ena_title, refresh)
        hits = rank(hits, f"{ena_title} {info.get('ena_description', '')}")

        record = {
            "study_accession": acc,
            "samples": row.get("samples", ""),
            "countries": row.get("countries", ""),
            "runs_16S": row.get("runs_16S", ""),
            "runs_shotgun": row.get("runs_shotgun", ""),
            "first_public": row.get("first_public", ""),
            "ena_title": ena_title,
            "ena_description": info.get("ena_description", ""),
            "abstract_source": route or "none",
            "candidates": str(len(hits)),
            "other_papers": " || ".join(
                f"{h.get('pmid') or '?'}: {(h.get('title') or '').strip()}"
                for h in hits[1:5]),
            **article(hits[0] if hits else {}),
        }
        # The title match in ena_context.py used PubMed rather than Europe PMC
        # and occasionally found an article this does not. Keep it rather than
        # lose text that a reader could have used.
        if not record["abstract"] and info.get("abstract", "").strip():
            record.update({
                "pmid": info.get("pmid", ""),
                "article_title": info.get("pubmed_title", ""),
                "abstract": " ".join(info["abstract"].split()),
                "abstract_source": "title match (pubmed)",
                "candidates": "1",
            })
        out.append(record)
        print(f"  {n:>4}/{len(rows)}  {acc:<14} {record['abstract_source']}",
              end="\r", flush=True)
    print()
    return out


FIELDS = ["study_accession", "samples", "countries", "runs_16S",
          "runs_shotgun", "first_public", "ena_title", "ena_description",
          "pmid", "doi", "article_title", "journal", "year", "abstract",
          "abstract_source", "candidates", "other_papers"]


def write_csv(rows: list[dict[str, str]]) -> None:
    with open(DATA / "ena_study_abstracts.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_dossier(rows: list[dict[str, str]]) -> None:
    """The text of every study, laid out to be read rather than parsed.

    Deliberately free of counts, labels and keyword hits. The point of the
    reading pass is to be an independent second opinion, and a dossier that
    announced what the regexes concluded would not give one.
    """
    wrap = lambda s: textwrap.fill(" ".join(s.split()), width=88)
    parts = [
        "# Study dossier",
        wrap("One block per African study in the ENA gut metagenome record: "
             "the submitter's title and description, and the abstract of the "
             "paper that cites the accession where one exists. Generated by "
             "`scripts/ena_abstracts.py`. This file carries no labels and no "
             "derived counts on purpose: it is the evidence a reader is given "
             "before judging what each study is of."),
    ]
    for row in sorted(rows, key=lambda r: -int(r["samples"] or 0)):
        head = [f"## {row['study_accession']}",
                f"- Samples: {row['samples']}  |  Countries: "
                f"{row['countries']}  |  16S runs: {row['runs_16S']}  |  "
                f"shotgun runs: {row['runs_shotgun']}  |  released: "
                f"{(row['first_public'] or '')[:7]}"]
        if row["ena_title"]:
            head.append(f"- ENA title: {' '.join(row['ena_title'].split())}")
        if row["ena_description"]:
            head.append("\n**ENA description.** "
                        + wrap(row["ena_description"]))
        if row["abstract"]:
            cite = row["article_title"] or "untitled"
            where = ", ".join(filter(None, (row["journal"], row["year"])))
            head.append(f"\n**Linked paper** ({row['abstract_source']}"
                        + (f", PMID {row['pmid']}" if row["pmid"] else "")
                        + f"): {cite}" + (f". {where}." if where else ""))
            head.append("\n**Abstract.** " + wrap(row["abstract"]))
        else:
            head.append("\n**Linked paper.** None found.")
        if row["other_papers"]:
            others = "\n".join(f"  - {p}" for p in
                               row["other_papers"].split(" || "))
            head.append("\n**Other papers citing this accession** (not used "
                        "for the text above):\n" + others)
        parts.append("\n".join(head))
    (DATA / "ena_study_dossier.md").write_text("\n\n".join(parts) + "\n")


def report(rows: list[dict[str, str]]) -> None:
    from collections import Counter
    total = len(rows)
    have = sum(1 for r in rows if r["abstract"])
    print("=" * 68)
    print(f"TEXT FOUND FOR {have} OF {total} STUDIES ({have / total:.0%})")
    print("=" * 68)
    for route, n in Counter(r["abstract_source"] for r in rows).most_common():
        print(f"  {route:<28} {n:>4}")
    only_desc = sum(1 for r in rows
                    if not r["abstract"] and r["ena_description"].strip())
    nothing = sum(1 for r in rows
                  if not r["abstract"] and not r["ena_description"].strip())
    print(f"\n  no abstract but a description  {only_desc:>4}")
    print(f"  no text at all                 {nothing:>4}")
    print("\nwrote data/ena_study_abstracts.csv, data/ena_study_dossier.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="re-query Europe PMC instead of using the cache")
    args = parser.parse_args()
    rows = gather(args.refresh)
    write_csv(rows)
    write_dossier(rows)
    report(rows)


if __name__ == "__main__":
    main()
