#!/usr/bin/env python3
"""Full-text screen the PubMed full-text queue, via the Europe PMC API.

    python scripts/fulltext_screen.py               # resume from cache
    python scripts/fulltext_screen.py --refresh      # re-query the API

The title-and-abstract pre-screen (scripts/prescreen.py) leaves a full-text
queue: every candidate whose ``screen_decision`` is still blank. This script
takes that queue and does the full-text stage that a PRISMA flow requires,
mechanically and reproducibly:

1. Resolve each record to Europe PMC by PMID, then by DOI.
2. Where the article is in the Europe PMC open-access subset, download the
   JATS full text and cache it under ``data/ena/fulltext/``.
3. Apply additional exclusions that only the full text can support, on
   affirmative evidence: a retained study must show an African country or
   region, a gut or faecal specimen, and primary sequencing somewhere in the
   full text. A record failing one of these is excluded with the reason.
4. Records with no open-access full text stay pending (they need a human read),
   and are reported as such rather than excluded or retained.
5. Extract every ENA/SRA/BioProject accession mentioned in the full text, and
   cross-reference it against the African ENA study list and its secondary
   (SRA-clone) accessions, so the diagram can state how the literature and the
   archive overlap.

Outputs:

  data/fulltext_screen.csv           one row per full-text-queue record
  data/fulltext_screen_summary.json  counts consumed by the figure
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
CACHE = DATA / "ena"
FT_CACHE = CACHE / "fulltext"
EPMC_RESOLVE_CACHE = CACHE / "europepmc_resolve"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_studies import COUNTRIES, REGIONS, normalise_text  # noqa: E402

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
AGENT = "samson-perspective/1.0 (full-text screen; academic)"

CANDIDATES = DATA / "candidates_screened.csv"
AFRICA_STUDIES = DATA / "ena_africa_studies.csv"
SECONDARY = CACHE / "study_secondary.tsv"
OUT_CSV = DATA / "fulltext_screen.csv"
OUT_JSON = DATA / "fulltext_screen_summary.json"

GUT = (
    "gut", "faecal", "fecal", "stool", "intestin", "colon", "colonic", "enteric",
    "gastrointestinal", "rectal", "caecal", "cecal", "ileal", "duoden",
)
SEQUENCING = (
    "16s", "18s", "amplicon", "metagenom", "metagenome", "metagenomic",
    "shotgun", "rrna gene", "ribosomal rna", "whole-genome", "whole genome",
    "sequencing", "metatranscriptom",
)
# Any accession the field uses to point at a public deposit.
ACCESSION_RE = re.compile(
    r"\b("
    r"PRJ(?:EB|NA|DB)\d+"          # BioProject
    r"|(?:SRP|ERP|DRP)\d{6,}"      # SRA/ENA study
    r"|(?:SRR|ERR|DRR)\d{6,}"      # run
    r"|(?:SRS|ERS|DRS)\d{6,}"      # sample
    r"|(?:SAMN|SAMEA|SAMD)\d+"     # BioSample
    r"|(?:SRX|ERX|DRX)\d{6,}"      # experiment
    r"|GSE\d{3,}"                  # GEO series
    r"|E-[A-Z]{4}-\d+"             # ArrayExpress
    r")\b"
)

_COUNTRY_PATTERNS = {
    code: re.compile(r"\b(" + "|".join(re.escape(n.lower()) for n in names) + r")\b")
    for code, names in COUNTRIES.items()
}
_REGION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(normalise_text(r)) for r in REGIONS) + r")\b"
)


def request(url: str, attempts: int = 4) -> bytes | None:
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == attempts - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _epmc_hit(query: str) -> dict:
    url = f"{EPMC}/search?query={urllib.parse.quote(query)}&format=json&resultType=core&pageSize=1"
    raw = request(url)
    time.sleep(0.2)
    if not raw:
        return {}
    try:
        res = json.loads(raw).get("resultList", {}).get("result", [])
    except json.JSONDecodeError:
        return {}
    if not res:
        return {}
    h = res[0]
    return {
        "source": h.get("source", ""),
        "id": h.get("id", ""),
        "pmcid": h.get("pmcid") or "",
        "is_oa": (h.get("isOpenAccess") == "Y"),
        "in_epmc": (h.get("inEPMC") == "Y"),
    }


def epmc_resolve(pmid: str, doi: str, refresh: bool) -> dict:
    """Return {source, id, pmcid, is_oa, in_epmc} for a record, cached.

    The candidate PMIDs are unreliable in this corpus: some are stub records in
    Europe PMC with no PMC link even when an open-access version exists. The DOI
    is the stable global key, so we resolve by DOI first and fall back to PMID,
    preferring whichever hit actually carries a PMCID.
    """
    EPMC_RESOLVE_CACHE.mkdir(parents=True, exist_ok=True)
    key = (doi.replace("/", "_") if doi else pmid) or ""
    if not key:
        return {}
    path = EPMC_RESOLVE_CACHE / f"{key}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())

    candidates = []
    if doi:
        candidates.append(_epmc_hit(f'doi:"{doi.lower()}"'))
    if pmid:
        candidates.append(_epmc_hit(f"ext_id:{pmid} AND src:med"))
    candidates = [c for c in candidates if c]

    out: dict = {}
    if candidates:
        with_pmc = [c for c in candidates if c.get("pmcid")]
        out = with_pmc[0] if with_pmc else candidates[0]
    path.write_text(json.dumps(out))
    return out


def fetch_fulltext(pmcid: str, refresh: bool) -> str | None:
    """Download and cache JATS full text; return plain text, or None."""
    if not pmcid:
        return None
    FT_CACHE.mkdir(parents=True, exist_ok=True)
    xml_path = FT_CACHE / f"{pmcid}.xml"
    if xml_path.exists() and not refresh:
        raw = xml_path.read_bytes()
    else:
        raw = request(f"{EPMC}/{pmcid}/fullTextXML")
        time.sleep(0.2)
        if not raw:
            return None
        xml_path.write_bytes(raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return raw.decode("utf-8", "replace")
    return " ".join(root.itertext())


def africa_terms(text_norm: str) -> list[str]:
    hits = [code for code, pat in _COUNTRY_PATTERNS.items() if pat.search(text_norm)]
    if _REGION_PATTERN.search(text_norm):
        hits.append("REGION")
    return hits


def screen_fulltext(text: str) -> tuple[str, str]:
    """Additional exclusions from full text, on affirmative evidence."""
    norm = normalise_text(text)
    has_africa = bool(africa_terms(norm))
    has_gut = any(g in norm for g in GUT)
    has_seq = any(s in norm for s in SEQUENCING)
    if not has_africa:
        return "exclude", "no African country or region in full text"
    if not has_gut:
        return "exclude", "no gut or faecal specimen in full text"
    if not has_seq:
        return "exclude", "no primary sequencing in full text"
    return "include", ""


def load_africa_accessions() -> tuple[dict[str, str], dict[str, str]]:
    """Map each African study's primary and secondary accession to itself."""
    primary: dict[str, str] = {}
    with AFRICA_STUDIES.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            primary[r["study_accession"].upper()] = r["study_accession"]
    secondary: dict[str, str] = {}
    if SECONDARY.exists():
        with SECONDARY.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                acc = r["study_accession"]
                sec = (r.get("secondary_study_accession") or "").strip().upper()
                if acc in primary.values() and sec:
                    secondary[sec] = acc
    return primary, secondary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="ignore API caches")
    ap.add_argument("--limit", type=int, default=0, help="cap for smoke tests")
    args = ap.parse_args()

    rows = list(csv.DictReader(CANDIDATES.open(newline="", encoding="utf-8")))
    queue = [r for r in rows if not r.get("screen_decision", "").strip()]
    if args.limit:
        queue = queue[: args.limit]
    print(f"full-text queue: {len(queue)} records", flush=True)

    primary_acc, secondary_acc = load_africa_accessions()
    all_africa_acc = set(primary_acc) | set(secondary_acc)

    out_rows: list[dict] = []
    reasons: Counter = Counter()
    n_ft = n_oa_no_ft = n_no_oa = 0
    cohorts_cited: set[str] = set()
    lit_with_accession = 0

    for i, r in enumerate(queue, 1):
        pmid = (r.get("pmid") or "").strip()
        doi = (r.get("doi") or "").strip()
        meta = epmc_resolve(pmid, doi, args.refresh)
        pmcid = meta.get("pmcid", "")
        text = fetch_fulltext(pmcid, args.refresh) if pmcid else None

        decision = ft_reason = ""
        accessions: list[str] = []
        cited_cohorts: list[str] = []
        if text:
            n_ft += 1
            decision, ft_reason = screen_fulltext(text)
            found = {m.group(1).upper() for m in ACCESSION_RE.finditer(text)}
            accessions = sorted(found)
            for a in found:
                if a in primary_acc:
                    cited_cohorts.append(primary_acc[a])
                elif a in secondary_acc:
                    cited_cohorts.append(secondary_acc[a])
            cited_cohorts = sorted(set(cited_cohorts))
            if decision == "include" and accessions:
                lit_with_accession += 1
            if decision == "include":
                cohorts_cited.update(cited_cohorts)
            if decision == "exclude":
                reasons[ft_reason] += 1
        elif pmcid or meta.get("is_oa"):
            n_oa_no_ft += 1
        else:
            n_no_oa += 1

        out_rows.append({
            "pmid": pmid,
            "doi": doi,
            "priority": r.get("priority", ""),
            "pmcid": pmcid,
            "in_epmc": "Y" if meta.get("in_epmc") else "",
            "is_oa": "Y" if meta.get("is_oa") else "",
            "fulltext": "Y" if text else "",
            "ft_decision": decision,
            "ft_reason": ft_reason,
            "n_accessions": str(len(accessions)),
            "accessions": ";".join(accessions),
            "africa_cohorts_cited": ";".join(cited_cohorts),
        })
        if i % 25 == 0 or i == len(queue):
            print(f"  {i}/{len(queue)}  ft={n_ft} no_oa_ft={n_oa_no_ft} "
                  f"no_oa={n_no_oa} excl={sum(reasons.values())}", flush=True)

    retained = sum(1 for r in out_rows if r["ft_decision"] == "include")
    excluded = sum(reasons.values())
    pending = n_oa_no_ft + n_no_oa

    fields = list(out_rows[0].keys()) if out_rows else []
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    summary = {
        "queue": len(queue),
        "fulltext_retrieved": n_ft,
        "fulltext_unavailable_pending": pending,
        "oa_but_no_ft": n_oa_no_ft,
        "not_open_access": n_no_oa,
        "excluded_fulltext": excluded,
        "excluded_reasons": dict(reasons),
        "retained": retained,
        "lit_retained_with_accession": lit_with_accession,
        "africa_cohorts_total": len(primary_acc),
        "africa_cohorts_cited_by_retained": len(cohorts_cited),
        "africa_cohorts_cited_list": sorted(cohorts_cited),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== full-text screen ===")
    print(f"queue                     {summary['queue']}")
    print(f"full text retrieved (OA)  {summary['fulltext_retrieved']}")
    print(f"  excluded at full text   {summary['excluded_fulltext']}")
    for name, n in reasons.most_common():
        print(f"    {n:4d}  {name}")
    print(f"  retained                {summary['retained']}")
    print(f"pending (no OA full text) {summary['fulltext_unavailable_pending']}")
    print(f"retained citing accession {summary['lit_retained_with_accession']}")
    print(f"ENA African cohorts cited {summary['africa_cohorts_cited_by_retained']}"
          f" / {summary['africa_cohorts_total']}")
    print(f"\nwrote {OUT_CSV.relative_to(REPO)} and {OUT_JSON.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
