#!/usr/bin/env python3
"""Alternative check: find papers by searching PubMed/EuropePMC for accessions.

    python scripts/ena_accession_pubmed_check.py
    python scripts/ena_accession_pubmed_check.py --refresh

For each African ENA study, search PubMed (E-utilities) and Europe PMC for the
BioProject accession and its secondary study accession (SRP/ERP). Compare hits
to the checkpoint's linked PMID/DOI and to our abstract-linker PMID.

This is a verification layer, not a replacement for the curated Excel audit or
the abstract linker. Hits mean "some indexed paper mentions this ID"; they do
not prove primary authorship.

Outputs (not wired into ENA_FINDINGS / README yet):

  data/ena_accession_pubmed_check.csv
  data/ena_accession_pubmed_check.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_survey import CACHE, DATA

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
AGENT = "samson-perspective/1.0 (accession pubmed check; academic)"
OUT_CSV = DATA / "ena_accession_pubmed_check.csv"
OUT_JSON = DATA / "ena_accession_pubmed_check.json"
PUBMED_CACHE = CACHE / "pubmed_accession"
EPMC_HIT_CACHE = CACHE / "europepmc_accession_check"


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


def load_tsv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {r["study_accession"]: r.get("secondary_study_accession", "")
                for r in csv.DictReader(handle, delimiter="\t")}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pubmed_pmids(term: str, refresh: bool) -> list[str]:
    """PubMed all-fields search for an exact accession string."""
    if not term:
        return []
    PUBMED_CACHE.mkdir(parents=True, exist_ok=True)
    path = PUBMED_CACHE / f"{term}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    # Quote the accession so PRJNA123 does not match PRJNA1234 as a token soup.
    query = f'"{term}"'
    params = urllib.parse.urlencode({
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": "20",
    })
    url = f"{EUTILS}/esearch.fcgi?{params}"
    try:
        payload = json.loads(request(url))
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"  pubmed fail {term}: {exc}")
        return []
    ids = payload.get("esearchresult", {}).get("idlist", []) or []
    path.write_text(json.dumps(ids))
    time.sleep(0.34)
    return ids


def epmc_hits(term: str, refresh: bool) -> list[dict[str, str]]:
    """Europe PMC free-text search; return compact hit records."""
    if not term:
        return []
    EPMC_HIT_CACHE.mkdir(parents=True, exist_ok=True)
    path = EPMC_HIT_CACHE / f"{term}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    url = (f"{EPMC}?query={urllib.parse.quote(f'\"{term}\"')}"
           "&format=json&pageSize=20&resultType=lite")
    try:
        payload = json.loads(request(url))
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"  epmc fail {term}: {exc}")
        return []
    rows = []
    for hit in payload.get("resultList", {}).get("result", []) or []:
        rows.append({
            "pmid": hit.get("pmid") or "",
            "doi": (hit.get("doi") or "").lower(),
            "title": (hit.get("title") or "").strip().rstrip("."),
            "year": str(hit.get("pubYear") or ""),
            "source": hit.get("source") or "",
        })
    path.write_text(json.dumps(rows))
    time.sleep(0.34)
    return rows


def norm_doi(value: str) -> str:
    v = (value or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if v.startswith(prefix):
            v = v[len(prefix):]
    return v


def flag_row(row: dict[str, str]) -> str:
    """One-line triage label for the alternative check."""
    cp = row["checkpoint_decision"]
    cp_pmid = row["checkpoint_pmid"]
    linker_pmid = row["linker_pmid"]
    pubmed = set(filter(None, row["pubmed_pmids"].split(";")))
    epmc = set(filter(None, row["epmc_pmids"].split(";")))
    any_pmid = pubmed | epmc
    # Europe PMC often indexes a preprint/DOI before a PMID exists.
    has_index_hit = (
        int(row["pubmed_hit_count"] or 0) > 0
        or int(row["epmc_hit_count"] or 0) > 0
    )

    if cp == "Publication linked" and cp_pmid:
        if cp_pmid in any_pmid:
            return "linked_confirmed_by_accession_hit"
        if has_index_hit:
            return "linked_pmid_absent_but_other_accession_hits"
        return "linked_no_accession_hit_in_indexes"

    if cp == "Rejected automated match":
        if has_index_hit:
            return "rejected_but_accession_hits_exist"
        return "rejected_no_accession_hit"

    # Unresolved
    if has_index_hit:
        if linker_pmid and linker_pmid in any_pmid:
            return "unresolved_hit_agrees_with_linker"
        if linker_pmid:
            return "unresolved_hit_differs_from_linker"
        return "unresolved_new_accession_hit"
    if linker_pmid:
        return "unresolved_linker_only_no_index_hit"
    return "unresolved_still_silent"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="Ignore API caches and re-query")
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional cap for smoke tests")
    args = parser.parse_args()

    studies = load_csv(DATA / "ena_africa_studies.csv")
    if args.limit:
        studies = studies[:args.limit]
    secondary = load_tsv(CACHE / "study_secondary.tsv")
    audit = {r["study_accession"]: r
             for r in load_csv(DATA / "ena_literature_ena_audit.csv")}
    abstracts = {r["study_accession"]: r
                 for r in load_csv(DATA / "ena_study_abstracts.csv")}
    resolutions = {r["study_accession"]: r
                   for r in load_csv(DATA / "ena_literature_ena_resolutions.csv")}

    rows: list[dict[str, str]] = []
    print(f"checking {len(studies)} studies "
          f"(PubMed + EuropePMC; secondary accessions where known)")

    for i, study in enumerate(studies, 1):
        acc = study["study_accession"]
        alt = secondary.get(acc, "")
        cp = audit.get(acc, {})
        ab = abstracts.get(acc, {})
        res = resolutions.get(acc, {})

        pubmed_ids: list[str] = []
        epmc_rows: list[dict[str, str]] = []
        for term in (acc, alt):
            if not term:
                continue
            for pmid in pubmed_pmids(term, args.refresh):
                if pmid not in pubmed_ids:
                    pubmed_ids.append(pmid)
            for hit in epmc_hits(term, args.refresh):
                if hit not in epmc_rows:
                    epmc_rows.append(hit)

        epmc_pmids = []
        epmc_dois = []
        for hit in epmc_rows:
            if hit["pmid"] and hit["pmid"] not in epmc_pmids:
                epmc_pmids.append(hit["pmid"])
            if hit["doi"] and hit["doi"] not in epmc_dois:
                epmc_dois.append(hit["doi"])

        row = {
            "study_accession": acc,
            "secondary_accession": alt,
            "archive_samples": study.get("samples", ""),
            "countries": study.get("countries", ""),
            "checkpoint_decision": cp.get("publication_link_decision", ""),
            "checkpoint_pmid": (cp.get("pmid") or "").strip(),
            "checkpoint_doi": norm_doi(cp.get("doi") or ""),
            "linker_pmid": (ab.get("pmid") or "").strip(),
            "linker_doi": norm_doi(ab.get("doi") or ""),
            "linker_source": ab.get("abstract_source") or "",
            "resolution_status": res.get("resolution_status") or "",
            "pubmed_hit_count": str(len(pubmed_ids)),
            "pubmed_pmids": ";".join(pubmed_ids),
            "epmc_hit_count": str(len(epmc_rows)),
            "epmc_pmids": ";".join(epmc_pmids),
            "epmc_dois": ";".join(epmc_dois),
            "epmc_top_title": epmc_rows[0]["title"] if epmc_rows else "",
            "pubmed_confirms_checkpoint": "",
            "epmc_confirms_checkpoint": "",
            "pubmed_confirms_linker": "",
            "epmc_confirms_linker": "",
            "flag": "",
        }
        cp_pmid = row["checkpoint_pmid"]
        cp_doi = row["checkpoint_doi"]
        link_pmid = row["linker_pmid"]
        row["pubmed_confirms_checkpoint"] = (
            "Y" if cp_pmid and cp_pmid in pubmed_ids else
            ("N" if cp_pmid else ""))
        row["epmc_confirms_checkpoint"] = (
            "Y" if cp_pmid and cp_pmid in epmc_pmids else
            ("Y" if cp_doi and cp_doi in epmc_dois else
             ("N" if cp_pmid or cp_doi else "")))
        row["pubmed_confirms_linker"] = (
            "Y" if link_pmid and link_pmid in pubmed_ids else
            ("N" if link_pmid else ""))
        row["epmc_confirms_linker"] = (
            "Y" if link_pmid and link_pmid in epmc_pmids else
            ("N" if link_pmid else ""))
        row["flag"] = flag_row(row)
        rows.append(row)
        if i % 20 == 0 or i == len(studies):
            print(f"  {i}/{len(studies)}")

    fields = list(rows[0].keys()) if rows else []
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    flags = Counter(r["flag"] for r in rows)
    linked = [r for r in rows if r["checkpoint_decision"] == "Publication linked"]
    unresolved = [r for r in rows
                  if r["checkpoint_decision"] == "Unresolved"]
    pubmed_any = sum(1 for r in rows if int(r["pubmed_hit_count"]) > 0)
    epmc_any = sum(1 for r in rows if int(r["epmc_hit_count"]) > 0)

    summary = {
        "studies": len(rows),
        "with_secondary_accession": sum(1 for r in rows if r["secondary_accession"]),
        "pubmed_any_hit": pubmed_any,
        "epmc_any_hit": epmc_any,
        "checkpoint_linked": len(linked),
        "checkpoint_linked_pubmed_confirms": sum(
            1 for r in linked if r["pubmed_confirms_checkpoint"] == "Y"),
        "checkpoint_linked_epmc_confirms": sum(
            1 for r in linked if r["epmc_confirms_checkpoint"] == "Y"),
        "checkpoint_linked_no_index_hit": sum(
            1 for r in linked
            if r["flag"] == "linked_no_accession_hit_in_indexes"),
        "unresolved": len(unresolved),
        "unresolved_with_pubmed_hit": sum(
            1 for r in unresolved if int(r["pubmed_hit_count"]) > 0),
        "unresolved_with_epmc_hit": sum(
            1 for r in unresolved if int(r["epmc_hit_count"]) > 0),
        "linker_pmid_studies": sum(1 for r in rows if r["linker_pmid"]),
        "linker_confirmed_by_pubmed": sum(
            1 for r in rows if r["pubmed_confirms_linker"] == "Y"),
        "linker_confirmed_by_epmc": sum(
            1 for r in rows if r["epmc_confirms_linker"] == "Y"),
        "flags": dict(flags),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Accession search alternative check ===")
    print(f"Studies: {summary['studies']}")
    print(f"PubMed any hit: {summary['pubmed_any_hit']}")
    print(f"EuropePMC any hit: {summary['epmc_any_hit']}")
    print(f"Checkpoint linked ({summary['checkpoint_linked']}): "
          f"PubMed confirms {summary['checkpoint_linked_pubmed_confirms']}, "
          f"EuropePMC confirms {summary['checkpoint_linked_epmc_confirms']}, "
          f"no index hit {summary['checkpoint_linked_no_index_hit']}")
    print(f"Unresolved ({summary['unresolved']}): "
          f"PubMed hit {summary['unresolved_with_pubmed_hit']}, "
          f"EuropePMC hit {summary['unresolved_with_epmc_hit']}")
    print(f"Linker PMIDs confirmed: PubMed "
          f"{summary['linker_confirmed_by_pubmed']}/"
          f"{summary['linker_pmid_studies']}, EuropePMC "
          f"{summary['linker_confirmed_by_epmc']}/"
          f"{summary['linker_pmid_studies']}")
    print("Flags:")
    for name, n in sorted(flags.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {n:3d}  {name}")
    print(f"\nWrote {OUT_CSV.relative_to(DATA.parent)}")
    print(f"Wrote {OUT_JSON.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
