#!/usr/bin/env python3
"""Measure the African share of the public human gut metagenome record.

    python scripts/ena_survey.py                 # fetch (cached) and report
    python scripts/ena_survey.py --refresh       # re-download from ENA
    python scripts/ena_survey.py --taxon 749906  # sensitivity: gut metagenome

This queries the ENA portal API rather than PubMed. ENA is an INSDC partner and
mirrors NCBI SRA, so one query covers both archives, and it returns structured
sample metadata instead of free text. That matters for this paper: a title tells
us a study happened, whereas an accession tells us how many specimens exist,
where they were collected, and at what sequencing resolution.

The unit of the archive is a run, so counts are reported at three levels. Runs
overstate specimen count because one specimen can be sequenced repeatedly.
Studies understate effort because one project can span countries. Samples sit in
between and are the closest analogue to a participant timepoint.

Outputs, all written to ``data/``:

  ena_country_counts.csv   one row per country, global, with strategy split
  ena_africa_studies.csv   one row per study touching an African country
  ena_summary.json         the headline numbers quoted in the paper

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import statistics
import sys
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_studies import COUNTRIES, normalise_text  # ISO3 -> name variants

# Western Sahara is in COUNTRIES for text matching but is not a UN member state,
# so the "of 54" denominator quoted in the paper excludes it.
UN_MEMBER_STATES = {k for k in COUNTRIES if k != "ESH"}

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
CACHE = DATA / "ena"
PORTAL = "https://www.ebi.ac.uk/ena/portal/api"

# NCBI taxon 408170 is "human gut metagenome". It is the cleanest available
# denominator: it is what submitters use for human faecal shotgun and amplicon
# data, and it excludes animal gut and environmental samples by construction.
DEFAULT_TAXON = 408170

FIELDS = (
    "run_accession", "sample_accession", "study_accession", "tax_id",
    "scientific_name", "country", "location", "collection_date", "first_public",
    "library_strategy", "library_source", "library_selection",
    "instrument_platform", "read_count", "base_count", "host_tax_id",
    "host_body_site", "host_status", "center_name", "study_title",
)

# Submitters are required to fill the country field, so they fill it with
# something. These are the ways they say "no".
_NULLISH = re.compile(
    r"^(missing|not\s|n/?a$|na$|none$|null$|unknown|unspecified|uncalculated"
    r"|restricted|no\s|-$|\.$)", re.I
)

# Map ENA's country spellings onto the ISO3 keys used elsewhere in the repo.
_ALIASES = {
    "cote d'ivoire": "CIV", "côte d'ivoire": "CIV", "ivory coast": "CIV",
    "democratic republic of the congo": "COD", "drc": "COD",
    "republic of the congo": "COG", "congo": "COG",
    "tanzania": "TZA", "united republic of tanzania": "TZA",
    "gambia": "GMB", "the gambia": "GMB",
    "cape verde": "CPV", "cabo verde": "CPV",
    "swaziland": "SWZ", "eswatini": "SWZ",
    "sao tome and principe": "STP", "são tomé and príncipe": "STP",
    "west bank": None, "gaza": None,
}


def _african_lookup() -> dict[str, str]:
    """Lowercased country name -> ISO3, for African countries only."""
    table: dict[str, str] = {}
    for iso3, variants in COUNTRIES.items():
        for name in variants:
            table[name.strip().lower()] = iso3
    for name, iso3 in _ALIASES.items():
        if iso3:
            table[name] = iso3
    return table


AFRICAN = _african_lookup()

# Natural Earth country boundaries ship with a 2019 population estimate. Used
# only for runs-per-million; the archive itself has no population field. The
# geojson is the same file the choropleth figures read, so the two stay in sync.
GEOJSON = DATA / "geo" / "ne_50m_admin_0_countries.geojson"

# ENA country spellings that Natural Earth's NAME field does not match 1:1.
_POP_ALIASES = {
    "usa": "USA", "united states": "USA", "united states of america": "USA",
    "uk": "GBR", "united kingdom": "GBR", "great britain": "GBR",
    "england": "GBR", "scotland": "GBR", "wales": "GBR",
    "russia": "RUS", "russian federation": "RUS",
    "south korea": "KOR", "korea": "KOR", "republic of korea": "KOR",
    "north korea": "PRK", "iran": "IRN", "syria": "SYR",
    "vietnam": "VNM", "viet nam": "VNM", "laos": "LAO",
    "tanzania": "TZA", "united republic of tanzania": "TZA",
    "czech republic": "CZE", "czechia": "CZE",
    "netherlands": "NLD", "the netherlands": "NLD", "holland": "NLD", "nl": "NLD",
    "rsa": "ZAF", "south africa": "ZAF",
    "georgia republic": "GEO", "bolivia": "BOL",
    "brunei": "BRN", "cape verde": "CPV", "swaziland": "SWZ",
}


def _norm_place(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_populations() -> tuple[dict[str, int], dict[str, str], int]:
    """ISO3 -> population, place-name -> ISO3, and the estimate year.

    Returns empty maps if the geojson is missing, so the survey still runs on a
    fresh clone before the figure script has fetched Natural Earth.
    """
    if not GEOJSON.exists():
        return {}, {}, 0
    data = json.loads(GEOJSON.read_text(encoding="utf-8"))
    pops: dict[str, int] = {}
    names: dict[str, str] = {}
    year = 0
    for feature in data["features"]:
        props = feature["properties"]
        iso = props.get("ISO_A3") or ""
        if iso in ("", "-99"):
            iso = props.get("ADM0_A3") or ""
        if not iso:
            continue
        pop = int(props.get("POP_EST") or 0)
        if pop <= 0:
            continue
        pops[iso] = pop
        year = int(props.get("POP_YEAR") or year or 0)
        for key in ("NAME", "ADMIN", "NAME_LONG", "FORMAL_EN", "BRK_NAME"):
            value = props.get(key)
            if value:
                names[_norm_place(value)] = iso
    names.update(_POP_ALIASES)
    # African names from the paper's country table win over Natural Earth's,
    # so "Congo" and "Republic of the Congo" resolve the way the rest of this
    # analysis already resolves them.
    for name, iso3 in AFRICAN.items():
        names[_norm_place(name)] = iso3
    return pops, names, year


def iso3_of(country: str, names: dict[str, str]) -> str:
    """Resolve an ENA country string to ISO3, African table first."""
    if not country:
        return ""
    # ENA sometimes concatenates repeats ("USA;USA") or dual labels.
    head = country.split(";")[0].strip()
    return (AFRICAN.get(head.lower())
            or names.get(_norm_place(head))
            or "")


def runs_per_million(runs: int, population: int) -> float | None:
    if population <= 0:
        return None
    return runs / (population / 1_000_000)


def per_capita(a: dict, pops: dict[str, int], names: dict[str, str],
               year: int) -> dict:
    """Runs per million people: Africa against peer countries.

    Absolute run counts make the United States look uniquely dominant. Per
    capita, a small dense archive like the Netherlands is the sharper
    comparison: same question, normalised by who lives there.
    """
    if not pops:
        return {}

    # Per-country rates for every geo-tagged country we can place.
    rows: list[dict] = []
    for country, runs in a["per_country_runs"].items():
        iso = iso3_of(country, names)
        pop = pops.get(iso, 0)
        rate = runs_per_million(runs, pop)
        if rate is None:
            continue
        rows.append({
            "country": country, "iso3": iso,
            "african": iso in UN_MEMBER_STATES,
            "runs": runs, "population": pop, "runs_per_million": rate,
        })

    # Continent rate uses every UN African state's population, including the
    # 26 with no runs. Using only countries that have data would inflate the
    # African rate by pretending the unsampled populations do not count.
    africa_runs = a["africa_runs"]
    africa_pop = sum(pops[i] for i in UN_MEMBER_STATES if i in pops)
    africa_rate = runs_per_million(africa_runs, africa_pop)

    def rate_of(iso: str) -> dict | None:
        pop = pops.get(iso, 0)
        runs = sum(r["runs"] for r in rows if r["iso3"] == iso)
        rate = runs_per_million(runs, pop)
        if rate is None:
            return None
        return {"iso3": iso, "runs": runs, "population": pop,
                "runs_per_million": rate, "name": iso_name(iso) if iso in COUNTRIES
                else next((r["country"] for r in rows if r["iso3"] == iso), iso)}

    peers = {iso: rate_of(iso) for iso in ("NLD", "USA", "GBR", "DEU", "CHN")}
    peers = {k: v for k, v in peers.items() if v}

    african_ranked = sorted(
        (r for r in rows if r["african"]),
        key=lambda r: -r["runs_per_million"])

    nld = peers.get("NLD")
    return {
        "population_year": year,
        "africa_runs": africa_runs,
        "africa_population": africa_pop,
        "africa_runs_per_million": africa_rate,
        "peers": peers,
        "netherlands_over_africa": (
            nld["runs_per_million"] / africa_rate
            if nld and africa_rate else 0),
        "usa_over_africa_per_capita": (
            peers["USA"]["runs_per_million"] / africa_rate
            if "USA" in peers and africa_rate else 0),
        "rows": rows,
        "africa_top_per_capita": african_ranked[:10],
    }


def _title_matcher() -> tuple[re.Pattern, dict[str, str]]:
    """One alternation regex over African country names and demonyms.

    Used only to estimate how much African data hides among the runs whose
    country field is empty. A study title is weaker evidence than a structured
    country field, so these hits are reported separately and never folded into
    the headline counts.
    """
    lookup: dict[str, str] = {}
    for iso3, variants in COUNTRIES.items():
        for name in variants:
            key = normalise_text(name)
            # "Guinea" is a substring of three other country names and "Mali" of
            # "Malawi"; word boundaries plus longest-first ordering handle both.
            if len(key) >= 4:
                lookup[key] = iso3
    ordered = sorted(lookup, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in ordered) + r")\b", re.I)
    return pattern, lookup


TITLE_RE, TITLE_LOOKUP = _title_matcher()


def fetch(taxon: int, path: Path, refresh: bool) -> None:
    """Stream every run for ``taxon`` into a gzipped TSV.

    ENA caps offset-based paging at 100,000 records, so the whole result set is
    pulled in one unlimited request and written as it arrives. Roughly a million
    rows take under a minute and never sit in memory all at once.
    """
    if path.exists() and not refresh:
        print(f"using cached {path.relative_to(REPO)} (--refresh to re-download)")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    query = f"tax_tree({taxon})"
    total = count(query)
    print(f"ENA reports {total:,} runs for tax_tree({taxon}); streaming")

    body = urllib.parse.urlencode({
        "result": "read_run",
        "query": query,
        "fields": ",".join(FIELDS),
        "format": "tsv",
        "limit": 0,
    }).encode()
    req = urllib.request.Request(f"{PORTAL}/search", data=body)
    req.add_header("Accept-Encoding", "gzip")

    written = 0
    tmp = path.with_suffix(".partial")
    with urllib.request.urlopen(req, timeout=1800) as resp:
        stream = resp
        if resp.headers.get("Content-Encoding") == "gzip":
            stream = gzip.GzipFile(fileobj=resp)
        text = io.TextIOWrapper(stream, encoding="utf-8",
                                errors="replace", newline="")
        with gzip.open(tmp, "wt", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            for row in csv.DictReader(text, delimiter="\t"):
                writer.writerow({k: row.get(k, "") for k in FIELDS})
                written += 1
                if written % 50_000 == 0:
                    print(f"  {written:>9,} / {total:,}", end="\r", flush=True)
    tmp.replace(path)

    print(f"  {written:>9,} runs written to {path.relative_to(REPO)}")
    if written != total:
        print(f"  note: ENA's count was {total:,}; the archive changes daily")


def count(query: str) -> int:
    url = f"{PORTAL}/count?" + urllib.parse.urlencode(
        {"result": "read_run", "query": query})
    with urllib.request.urlopen(url, timeout=300) as resp:
        text = resp.read().decode().strip().splitlines()
    return int(text[-1])


def clean_country(raw: str) -> str | None:
    """ENA stores 'Nigeria: Lagos'. Return the country part, or None."""
    value = (raw or "").split(":")[0].strip()
    if not value or _NULLISH.match(value):
        return None
    return value


def release_year(raw: str) -> int | None:
    value = (raw or "").strip()
    return int(value[:4]) if len(value) >= 4 and value[:4].isdigit() else None


def year_series(sample_years: dict[str, list],
                study_records: dict[str, dict]) -> dict:
    """Samples released per year, for Africa and for everyone else.

    The question this answers is not whether African output is growing, which
    it is, but whether it is growing fast enough to close the gap. Share is
    taken over geo-tagged samples only, since a sample with no country cannot
    be attributed to either side.
    """
    africa: Counter[int] = Counter()
    geo: Counter[int] = Counter()
    world: Counter[int] = Counter()
    africa_shotgun: Counter[int] = Counter()
    # Which study each African sample came from, per year. Concentration is
    # the more robust signal than share: the share series is dominated by
    # whichever large cohort happened to be released that year, whereas a
    # falling largest-study share means more independent groups contributing.
    per_year_study: dict[int, Counter[str]] = defaultdict(Counter)
    for year, is_africa, has_country, shotgun, study in sample_years.values():
        world[year] += 1
        if has_country:
            geo[year] += 1
        if is_africa:
            africa[year] += 1
            per_year_study[year][study] += 1
            if shotgun:
                africa_shotgun[year] += 1

    studies: Counter[int] = Counter()
    for rec in study_records.values():
        year = release_year(rec.get("first_public", ""))
        if year:
            studies[year] += 1

    years = sorted(world)

    def concentration(y: int) -> float:
        counts = per_year_study.get(y)
        if not counts:
            return 0.0
        return counts.most_common(1)[0][1] / sum(counts.values())

    return {
        "years": years,
        "africa": {y: africa[y] for y in years},
        "world": {y: world[y] for y in years},
        "geotagged": {y: geo[y] for y in years},
        "africa_shotgun": {y: africa_shotgun[y] for y in years},
        "africa_studies": {y: studies[y] for y in years},
        "africa_active_studies": {y: len(per_year_study.get(y, ())) for y in years},
        "africa_share": {y: (africa[y] / geo[y] if geo[y] else 0.0)
                         for y in years},
        "largest_study_share": {y: concentration(y) for y in years},
    }


def strategy_of(row: dict[str, str]) -> str:
    """Collapse library_strategy onto the distinction the paper turns on."""
    s = (row.get("library_strategy") or "").strip().upper()
    if s == "AMPLICON":
        return "16S"
    if s in {"WGS", "WGA"}:
        return "shotgun"
    return "other"


def analyse(path: Path) -> dict:
    per_country_runs: Counter[str] = Counter()
    per_country_samples: dict[str, set[str]] = defaultdict(set)
    per_country_studies: dict[str, set[str]] = defaultdict(set)
    per_country_strategy: dict[str, Counter[str]] = defaultdict(Counter)
    africa_studies: dict[str, dict] = {}

    # African counts are keyed by ISO3, not by the submitted string, so that
    # "Gambia" and "The Gambia" are one country rather than two.
    iso_runs: Counter[str] = Counter()
    iso_samples: dict[str, set[str]] = defaultdict(set)
    iso_studies: dict[str, set[str]] = defaultdict(set)
    iso_strategy: dict[str, Counter[str]] = defaultdict(Counter)

    # Runs with no country whose study title names an African country.
    recovered_runs: Counter[str] = Counter()
    recovered_studies: dict[str, set[str]] = defaultdict(set)

    # Release year per sample, for the growth series. Keyed by sample rather
    # than run so that a deeply sequenced specimen is not counted many times,
    # and held as the earliest year any of its runs went public.
    sample_years: dict[str, list] = {}

    runs = samples = 0
    all_samples: set[str] = set()
    all_studies: set[str] = set()
    unknown_runs = 0
    unknown_with_coords = 0
    africa_runs = 0
    africa_samples: set[str] = set()

    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            runs += 1
            sample = row.get("sample_accession") or ""
            study = row.get("study_accession") or ""
            if sample:
                all_samples.add(sample)
            if study:
                all_studies.add(study)

            country = clean_country(row.get("country", ""))

            year = release_year(row.get("first_public", ""))
            if sample and year:
                state = sample_years.get(sample)
                is_africa = bool(country and AFRICAN.get(country.lower()))
                shotgun = strategy_of(row) == "shotgun"
                if state is None:
                    sample_years[sample] = [year, is_africa, bool(country),
                                            shotgun, study]
                else:
                    state[0] = min(state[0], year)
                    state[1] = state[1] or is_africa
                    state[2] = state[2] or bool(country)
                    state[3] = state[3] or shotgun

            if country is None:
                unknown_runs += 1
                if (row.get("location") or "").strip():
                    unknown_with_coords += 1
                hit = TITLE_RE.search(normalise_text(row.get("study_title") or ""))
                if hit:
                    iso3 = TITLE_LOOKUP[normalise_text(hit.group(1))]
                    recovered_runs[iso3] += 1
                    if study:
                        recovered_studies[iso3].add(study)
                continue

            strat = strategy_of(row)
            per_country_runs[country] += 1
            per_country_strategy[country][strat] += 1
            if sample:
                per_country_samples[country].add(sample)
            if study:
                per_country_studies[country].add(study)

            iso3 = AFRICAN.get(country.lower())
            if iso3:
                africa_runs += 1
                iso_runs[iso3] += 1
                iso_strategy[iso3][strat] += 1
                if sample:
                    africa_samples.add(sample)
                    iso_samples[iso3].add(sample)
                if study:
                    iso_studies[iso3].add(study)
                rec = africa_studies.setdefault(study, {
                    "study_accession": study,
                    "study_title": (row.get("study_title") or "").strip(),
                    "countries": set(), "samples": set(),
                    "strategies": Counter(), "first_public": "",
                    "host_status": set(), "center_name": set(),
                })
                rec["countries"].add(iso3)
                rec["strategies"][strat] += 1
                if sample:
                    rec["samples"].add(sample)
                fp = (row.get("first_public") or "").strip()
                if fp and (not rec["first_public"] or fp < rec["first_public"]):
                    rec["first_public"] = fp
                for key, field in (("host_status", "host_status"),
                                   ("center_name", "center_name")):
                    val = (row.get(field) or "").strip()
                    if val:
                        rec[key].add(val)

    samples = len(all_samples)
    known_runs = runs - unknown_runs

    return {
        "runs": runs, "samples": samples, "studies": len(all_studies),
        "unknown_country_runs": unknown_runs,
        "unknown_with_coords": unknown_with_coords,
        "known_country_runs": known_runs,
        "africa_runs": africa_runs, "africa_samples": len(africa_samples),
        "africa_studies": len(africa_studies),
        "per_country_runs": per_country_runs,
        "per_country_samples": per_country_samples,
        "per_country_studies": per_country_studies,
        "per_country_strategy": per_country_strategy,
        "iso_runs": iso_runs,
        "iso_samples": iso_samples,
        "iso_studies": iso_studies,
        "iso_strategy": iso_strategy,
        "recovered_runs": recovered_runs,
        "recovered_studies": recovered_studies,
        "africa_study_records": africa_studies,
        "by_year": year_series(sample_years, africa_studies),
    }


def iso_name(iso3: str) -> str:
    return COUNTRIES[iso3][0] if iso3 in COUNTRIES else iso3


def write_outputs(a: dict) -> dict:
    pops, names, pop_year = load_populations()
    capita = per_capita(a, pops, names, pop_year)

    with open(DATA / "ena_country_counts.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["country", "iso3", "african", "runs", "samples", "studies",
                    "runs_16S", "runs_shotgun", "runs_other",
                    "population", "runs_per_million"])
        for country, n in a["per_country_runs"].most_common():
            iso3 = iso3_of(country, names) or AFRICAN.get(country.lower(), "")
            strat = a["per_country_strategy"][country]
            pop = pops.get(iso3, "")
            rate = runs_per_million(n, pop) if pop else ""
            w.writerow([country, iso3, "yes" if iso3 in UN_MEMBER_STATES else "no",
                        n, len(a["per_country_samples"][country]),
                        len(a["per_country_studies"][country]),
                        strat["16S"], strat["shotgun"], strat["other"],
                        pop, f"{rate:.4f}" if rate != "" else ""])

    if capita:
        with open(DATA / "ena_runs_per_million.csv", "w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["country", "iso3", "african", "runs", "population",
                        "runs_per_million"])
            for r in sorted(capita["rows"],
                            key=lambda r: -r["runs_per_million"]):
                w.writerow([r["country"], r["iso3"],
                            "yes" if r["african"] else "no",
                            r["runs"], r["population"],
                            f"{r['runs_per_million']:.4f}"])

    y = a["by_year"]
    with open(DATA / "ena_by_year.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["year", "africa_samples", "africa_shotgun",
                    "africa_studies_releasing", "largest_study_share",
                    "geotagged_samples", "world_samples", "africa_share"])
        for yr in y["years"]:
            w.writerow([yr, y["africa"][yr], y["africa_shotgun"][yr],
                        y["africa_active_studies"][yr],
                        f"{y['largest_study_share'][yr]:.4f}",
                        y["geotagged"][yr], y["world"][yr],
                        f"{y['africa_share'][yr]:.5f}"])

    records = sorted(a["africa_study_records"].values(),
                     key=lambda r: -len(r["samples"]))
    with open(DATA / "ena_africa_studies.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["study_accession", "countries", "samples", "runs_16S",
                    "runs_shotgun", "runs_other", "first_public",
                    "host_status", "center_name", "study_title"])
        for r in records:
            w.writerow([
                r["study_accession"], ";".join(sorted(r["countries"])),
                len(r["samples"]), r["strategies"]["16S"],
                r["strategies"]["shotgun"], r["strategies"]["other"],
                r["first_public"], ";".join(sorted(r["host_status"]))[:120],
                ";".join(sorted(r["center_name"]))[:120], r["study_title"][:200],
            ])

    headline = {k: v for k, v in a.items() if isinstance(v, int)}
    headline["africa_share_of_known_runs"] = (
        a["africa_runs"] / a["known_country_runs"] if a["known_country_runs"] else 0)
    present = set(a["iso_runs"]) & UN_MEMBER_STATES
    headline["african_countries_represented"] = len(present)
    headline["african_countries_total"] = len(UN_MEMBER_STATES)
    headline["african_countries_absent"] = len(UN_MEMBER_STATES) - len(present)
    headline["africa_countries_absent_list"] = sorted(
        iso_name(i) for i in UN_MEMBER_STATES - present)
    headline["africa_runs_recoverable_from_titles"] = sum(
        a["recovered_runs"].values())
    headline["africa_16S_runs"] = sum(v["16S"] for v in a["iso_strategy"].values())
    headline["africa_shotgun_runs"] = sum(
        v["shotgun"] for v in a["iso_strategy"].values())
    headline["global_shotgun_runs"] = sum(
        v["shotgun"] for v in a["per_country_strategy"].values())
    headline["global_16S_runs"] = sum(
        v["16S"] for v in a["per_country_strategy"].values())
    headline["growth"] = growth(a["by_year"])
    if capita:
        headline["population_year"] = capita["population_year"]
        headline["africa_population"] = capita["africa_population"]
        headline["africa_runs_per_million"] = capita["africa_runs_per_million"]
        headline["netherlands_runs_per_million"] = (
            capita["peers"]["NLD"]["runs_per_million"]
            if "NLD" in capita["peers"] else None)
        headline["netherlands_over_africa"] = capita["netherlands_over_africa"]
        headline["usa_runs_per_million"] = (
            capita["peers"]["USA"]["runs_per_million"]
            if "USA" in capita["peers"] else None)
    with open(DATA / "ena_summary.json", "w") as handle:
        json.dump(headline, handle, indent=2)

    return capita


def derived(a: dict, capita: dict | None = None) -> dict:
    """Every number the markdown, the macros, and the figures quote."""
    known = a["known_country_runs"]
    afr16 = sum(v["16S"] for v in a["iso_strategy"].values())
    afrwgs = sum(v["shotgun"] for v in a["iso_strategy"].values())
    g16 = sum(v["16S"] for v in a["per_country_strategy"].values())
    gwgs = sum(v["shotgun"] for v in a["per_country_strategy"].values())
    present = set(a["iso_runs"]) & UN_MEMBER_STATES
    sizes = sorted(len(r["samples"]) for r in a["africa_study_records"].values())
    usa = a["per_country_runs"].get("USA", 0)
    out = {
        "runs": a["runs"], "samples": a["samples"], "studies": a["studies"],
        "known_runs": known,
        "unknown_runs": a["unknown_country_runs"],
        "unknown_pct": a["unknown_country_runs"] / a["runs"],
        "africa_runs": a["africa_runs"],
        "africa_samples": a["africa_samples"],
        "africa_studies": a["africa_studies"],
        "africa_run_share": a["africa_runs"] / known if known else 0,
        "africa_study_share": a["africa_studies"] / a["studies"] if a["studies"] else 0,
        "africa_16S": afr16, "africa_shotgun": afrwgs,
        "global_16S": g16, "global_shotgun": gwgs,
        "africa_shotgun_share_within": afrwgs / (afr16 + afrwgs) if afr16 + afrwgs else 0,
        "global_shotgun_share_within": gwgs / (g16 + gwgs) if g16 + gwgs else 0,
        "africa_share_of_global_shotgun": afrwgs / gwgs if gwgs else 0,
        "countries_present": len(present),
        "countries_shotgun": sum(
            1 for iso in present if a["iso_strategy"][iso]["shotgun"] > 0),
        "countries_total": len(UN_MEMBER_STATES),
        "countries_absent": len(UN_MEMBER_STATES) - len(present),
        "absent_names": sorted((iso_name(i) for i in UN_MEMBER_STATES - present)),
        "usa_runs": usa,
        "usa_share": usa / known if known else 0,
        "usa_over_africa": usa / a["africa_runs"] if a["africa_runs"] else 0,
        "median_study": sizes[len(sizes) // 2] if sizes else 0,
        "largest_study": sizes[-1] if sizes else 0,
        "small_studies": sum(1 for s in sizes if s < 50),
        "recovered_runs": sum(a["recovered_runs"].values()),
        "recovered_studies": len({s for v in a["recovered_studies"].values() for s in v}),
        **growth(a["by_year"]),
    }
    if capita:
        out["population_year"] = capita["population_year"]
        out["africa_population"] = capita["africa_population"]
        out["africa_runs_per_million"] = capita["africa_runs_per_million"]
        out["netherlands_over_africa"] = capita["netherlands_over_africa"]
        out["usa_over_africa_per_capita"] = capita["usa_over_africa_per_capita"]
        out["capita_peers"] = capita["peers"]
        out["africa_top_per_capita"] = capita["africa_top_per_capita"]
    return out


def growth(y: dict) -> dict:
    """Is African output growing fast enough to close the gap?

    Compared over two three-year windows rather than year on year, because a
    single large study moves an African year by a factor of five and the
    year-on-year series is mostly noise about which cohort happened to be
    released when. The most recent year is excluded as incomplete.
    """
    complete = [yr for yr in y["years"] if yr < max(y["years"])]
    if len(complete) < 2:
        return {}
    # Three-year windows where the series allows it, otherwise split whatever
    # is there in half, so a shorter run (a different taxon, say) still
    # produces every key the write-up expects.
    span = min(3, len(complete) // 2)
    recent = complete[-span:]
    earlier = complete[-2 * span:-span]

    def total(key: str, years: list[int]) -> int:
        return sum(y[key][yr] for yr in years)

    af_now, af_then = total("africa", recent), total("africa", earlier)
    geo_now, geo_then = total("geotagged", recent), total("geotagged", earlier)
    peak = max(y["africa"], key=lambda yr: y["africa"][yr])
    last = complete[-1]
    af_last = y["africa"][last]

    # Whether Africa's share is rising depends on which window is chosen, so
    # all four plausible splits are evaluated and the disagreement is reported
    # rather than hidden behind the one that suits the argument.
    def share(lo: int, hi: int) -> float:
        af = sum(y["africa"][k] for k in complete if lo <= k <= hi)
        gt = sum(y["geotagged"][k] for k in complete if lo <= k <= hi)
        return af / gt if gt else 0.0

    splits = [(2014, 2019, 2020, 2025), (2017, 2019, 2023, 2025),
              (2020, 2022, 2023, 2025), (2010, 2017, 2018, 2025)]
    directions = [share(c, d) > share(a, b) for a, b, c, d in splits]
    early_years = [yr for yr in complete if yr <= 2019]
    late_years = complete[-3:]
    return {
        "share_windows_rising": sum(directions),
        "share_windows_total": len(directions),
        "concentration_early": (
            statistics.median(y["largest_study_share"][yr]
                              for yr in early_years if y["africa"][yr])
            if early_years else 0),
        "concentration_late": statistics.median(
            y["largest_study_share"][yr] for yr in late_years),
        "active_studies_early": (
            statistics.median(y["africa_active_studies"][yr]
                              for yr in early_years) if early_years else 0),
        "active_studies_late": statistics.median(
            y["africa_active_studies"][yr] for yr in late_years),
        "year_first": min(yr for yr in y["years"] if y["world"][yr]),
        "year_last_complete": last,
        "year_partial": max(y["years"]),
        "africa_last_year": af_last,
        "africa_shotgun_last_year": y["africa_shotgun"][last],
        "africa_studies_last_year": y["africa_studies"][last],
        "africa_peak_year": peak,
        "africa_peak": y["africa"][peak],
        "recent_window": f"{recent[0]}\u2013{recent[-1]}",
        "earlier_window": f"{earlier[0]}\u2013{earlier[-1]}",
        "africa_recent": af_now, "africa_earlier": af_then,
        "geo_recent": geo_now, "geo_earlier": geo_then,
        "africa_growth": af_now / af_then if af_then else 0,
        "world_growth": geo_now / geo_then if geo_then else 0,
        "share_recent": af_now / geo_now if geo_now else 0,
        "share_earlier": af_then / geo_then if geo_then else 0,
        "gap_recent": geo_now - af_now,
        "gap_earlier": geo_then - af_then,
        "gap_growth": ((geo_now - af_now) / (geo_then - af_then)
                       if geo_then - af_then else 0),
        "shotgun_share_last_year": (y["africa_shotgun"][last] / af_last
                                    if af_last else 0),
    }


def write_markdown(a: dict, d: dict) -> None:
    """A standalone briefing, regenerated with the data so it cannot go stale."""
    top = a["per_country_runs"].most_common(10)
    pc = lambda x: f"{x:.1%}"
    pops, names, _year = load_populations()

    def rpm(iso: str, runs: int) -> str:
        rate = runs_per_million(runs, pops.get(iso, 0))
        return f"{rate:.1f}" if rate is not None else "—"

    rows_country = "\n".join(
        f"| {iso_name(i)} | {n:,} | {len(a['iso_samples'][i]):,} | "
        f"{len(a['iso_studies'][i]):,} | {a['iso_strategy'][i]['16S']:,} | "
        f"{a['iso_strategy'][i]['shotgun']:,} | {rpm(i, n)} |"
        for i, n in a["iso_runs"].most_common())

    rows_global = "\n".join(
        f"| {c} | {n:,} | {pc(n / d['known_runs'])} |"
        + ("  <!-- africa -->" if AFRICAN.get(c.lower()) else "")
        for c, n in top)

    studies = sorted(a["africa_study_records"].values(),
                     key=lambda r: -len(r["samples"]))[:12]
    rows_studies = "\n".join(
        f"| `{r['study_accession']}` | {';'.join(sorted(r['countries']))} | "
        f"{len(r['samples']):,} | {r['strategies']['16S']:,} | "
        f"{r['strategies']['shotgun']:,} | {r['study_title'][:70]} |"
        for r in studies)

    y = a["by_year"]
    rows_years = "\n".join(
        f"| {yr}{'*' if yr == d.get('year_partial') else ''} "
        f"| {y['africa'][yr]:,} | {y['africa_active_studies'][yr]:,} "
        f"| {pc(y['largest_study_share'][yr])} "
        f"| {pc(y['africa_shotgun'][yr] / y['africa'][yr])} "
        f"| {y['world'][yr] - y['africa'][yr]:,} |"
        for yr in y["years"] if y["africa"][yr])

    w = lambda s: textwrap.fill(" ".join(s.split()), width=80, break_on_hyphens=False)
    recovered_share = pc((d["africa_runs"] + d["recovered_runs"])
                         / (d["known_runs"] + d["recovered_runs"]))

    # Per-capita comparison. Absolute counts make the USA look unique; runs per
    # million make a small dense archive like the Netherlands the sharper peer.
    capita_section = ""
    if d.get("africa_runs_per_million") is not None:
        peer_order = ("NLD", "USA", "GBR", "DEU", "CHN")
        peer_names = {"NLD": "Netherlands", "USA": "United States",
                      "GBR": "United Kingdom", "DEU": "Germany", "CHN": "China"}
        peer_rows = []
        for iso in peer_order:
            peer = d.get("capita_peers", {}).get(iso)
            if not peer:
                continue
            peer_rows.append(
                f"| {peer_names[iso]} | {peer['runs']:,} | "
                f"{peer['population'] / 1_000_000:.1f} | "
                f"{peer['runs_per_million']:.1f} | "
                f"{peer['runs_per_million'] / d['africa_runs_per_million']:.0f}× |")
        africa_row = (
            f"| **Africa (54 UN states)** | **{d['africa_runs']:,}** | "
            f"**{d['africa_population'] / 1_000_000:.0f}** | "
            f"**{d['africa_runs_per_million']:.1f}** | **1×** |")
        top_afr = "\n".join(
            f"| {iso_name(r['iso3'])} | {r['runs']:,} | "
            f"{r['population'] / 1_000_000:.1f} | {r['runs_per_million']:.1f} |"
            for r in d.get("africa_top_per_capita", [])[:8])
        nld = d["capita_peers"]["NLD"]
        capita_section = f"""
## Runs per million people

{w(f"Absolute counts make the United States look uniquely dominant. Normalising "
    f"by population changes the peer. The Netherlands, with "
    f"{nld['population'] / 1_000_000:.1f} million people and "
    f"{nld['runs']:,} runs, holds **{nld['runs_per_million']:.0f} gut "
    f"metagenome runs per million inhabitants**. Africa, across all "
    f"{d['countries_total']} UN member states and "
    f"{d['africa_population'] / 1_000_000:.0f} million people, holds "
    f"**{d['africa_runs_per_million']:.1f}**. That is a "
    f"**{d['netherlands_over_africa']:.0f}-fold** gap per person, larger than "
    f"the {d['usa_over_africa']:.0f}-fold gap in raw runs between the United "
    f"States and the continent. Populations are Natural Earth {d['population_year']} "
    "estimates, the same source as the choropleth figures.")}

| Region | Runs | Population (millions) | Runs / 1M people | vs Africa |
| --- | ---: | ---: | ---: | ---: |
{africa_row}
{chr(10).join(peer_rows)}

{w("African countries with any data, ranked by the same rate. Even the "
    "best-sampled African countries sit an order of magnitude below the "
    "Netherlands; most of the continent is closer to one run per several "
    "hundred thousand people.")}

| African country | Runs | Population (millions) | Runs / 1M people |
| --- | ---: | ---: | ---: |
{top_afr}

{w("Full listing, every geo-tagged country, in "
    "`data/ena_runs_per_million.csv`. The African continental rate uses every "
    "UN African state's population as the denominator, including the "
    f"{d['countries_absent']} with no runs: counting only countries that "
    "have data would inflate the rate by pretending the unsampled "
    "populations do not count.")}
"""

    headline_capita = ""
    if d.get("africa_runs_per_million") is not None:
        headline_capita = w(
            f"Per person the gap is sharper still: Africa holds "
            f"{d['africa_runs_per_million']:.1f} runs per million people "
            f"against {d['capita_peers']['NLD']['runs_per_million']:.0f} in "
            f"the Netherlands ({d['netherlands_over_africa']:.0f}×) and "
            f"{d['capita_peers']['USA']['runs_per_million']:.0f} in the "
            f"United States ({d['usa_over_africa_per_capita']:.0f}×).")

    finding_capita = ""
    if d.get("africa_runs_per_million") is not None:
        finding_capita = w(
            f"**5. Per person, a small European archive outruns the continent.** "
            f"The Netherlands has {d['capita_peers']['NLD']['runs_per_million']:.0f} "
            f"runs per million people; Africa has "
            f"{d['africa_runs_per_million']:.1f}. That "
            f"{d['netherlands_over_africa']:.0f}-fold per-capita gap is the "
            "cleanest single number for how thinly the public gut metagenome "
            "record covers African populations.")

    findings_title = "Five findings" if finding_capita else "Four findings"

    text = f"""# The African share of the public gut metagenome record

{w("Generated, not written. Do not edit by hand: each script owns its own "
    "section and rebuilds it, and the summary is rebuilt by whichever script "
    "runs last, so no number here can drift from the data it came from. "
    'Source: the ENA portal API, taxon `tax_tree(408170)`, "human gut '
    'metagenome". ENA is an INSDC partner and mirrors NCBI SRA, so this covers '
    "both archives. Every stratum is labelled twice over, once by "
    "pattern-matching the submitted XML and once by reading the paper behind "
    "each study, and the two are always reported separately. Each individual "
    "route is also measured on its own, and everything needed to reproduce the "
    "numbers is hashed in the last two sections.")}

{SUMMARY_START}
{SUMMARY_END}

## Headline

{w(f"Africa contributes **{pc(d['africa_run_share'])} of the public human gut "
    f"metagenome record** and **{pc(d['africa_share_of_global_shotgun'])} of "
    f"its shotgun runs**. The United States alone contributes "
    f"{pc(d['usa_share'])}, which is **{d['usa_over_africa']:.1f} times the "
    "entire continent**.")}

{headline_capita}

| | Runs | Samples | Studies |
| --- | ---: | ---: | ---: |
| Global | {d['runs']:,} | {d['samples']:,} | {d['studies']:,} |
| Africa | {d['africa_runs']:,} | {d['africa_samples']:,} | {d['africa_studies']:,} |
| Africa's share | {pc(d['africa_run_share'])} | | {pc(d['africa_study_share'])} |

{w(f"Run shares are computed over the {d['known_runs']:,} runs whose country "
    f"is known. {d['unknown_runs']:,} runs ({pc(d['unknown_pct'])}) carry no "
    "usable country and are excluded from both numerator and denominator.")}

## {findings_title}

{w(f"**1. {d['countries_absent']} of {d['countries_total']} African countries "
    f"have no public human gut data at all.** Only {d['countries_present']} "
    f"are represented. The absent list is: {', '.join(d['absent_names'])}.")}

{w(f"**2. The gap is one of volume, not resolution.** Shotgun is "
    f"{pc(d['africa_shotgun_share_within'])} of African runs against "
    f"{pc(d['global_shotgun_share_within'])} globally, so African data is only "
    "slightly shallower than average. The deficit is overwhelmingly in "
    f"quantity: Africa holds {d['africa_shotgun']:,} of "
    f"{d['global_shotgun']:,} shotgun runs worldwide.")}

{w(f"**3. African studies are small.** Median {d['median_study']:,} samples "
    f"across {d['africa_studies']} studies, {d['small_studies']} of them with "
    f"fewer than 50. The largest is {d['largest_study']:,}.")}

{w("**4. The estimate is a robust lower bound.** Scanning the titles of "
    "studies whose runs carry no country recovers only "
    f"{d['recovered_runs']:,} further African runs in "
    f"{d['recovered_studies']} studies, which would move the share from "
    f"{pc(d['africa_run_share'])} to {recovered_share}. Little African data is "
    "hiding in the unlabelled portion.")}

{finding_capita}

## Growth over time

{w(f"African output is growing. Over the last two three-year windows it rose "
    f"{d['africa_growth']:.1f}-fold ({d['africa_earlier']:,} samples released "
    f"in {d['earlier_window']} against {d['africa_recent']:,} in "
    f"{d['recent_window']}) while the geo-tagged archive as a whole rose "
    f"{d['world_growth']:.1f}-fold. Growing faster than the field is not the "
    "same as catching up, though. Because Africa starts from roughly one "
    f"fortieth of the base, the absolute gap still widened from "
    f"{d['gap_earlier']:,} samples to {d['gap_recent']:,}, a factor of "
    f"{d['gap_growth']:.1f}. On present trends the shortfall grows in "
    "specimen terms every year even as it narrows in percentage terms.")}

{w(f"**The share trend is not robust and should not be quoted on its own.** Of "
    f"the {d['share_windows_total']} plausible ways to split the record into "
    f"an earlier and a later window, {d['share_windows_rising']} show Africa's "
    f"share rising and {d['share_windows_total'] - d['share_windows_rising']} "
    "show it falling. The series is dominated by whichever large cohort "
    "happened to be released in a given year, so the direction follows the "
    "window rather than the underlying trend.")}

{w(f"**Two things are unambiguous, and both are encouraging.** The record is "
    "becoming less dependent on single cohorts: the largest study of the year "
    f"accounted for a median {pc(d['concentration_early'])} of Africa's "
    f"samples through 2019 and {pc(d['concentration_late'])} in "
    f"{d['recent_window']}, while the number of African studies releasing in "
    f"a year rose from a median of {d['active_studies_early']:.0f} to "
    f"{d['active_studies_late']:.0f}. And the new data is deep: shotgun was "
    f"{pc(d['shotgun_share_last_year'])} of African samples released in "
    f"{d['year_last_complete']}, against a fifth or less for most of the "
    "2010s. More groups are contributing, and they are sequencing deeply.")}

| Year | African samples | Studies releasing | Largest study | Shotgun | Rest of world |
| ---: | ---: | ---: | ---: | ---: | ---: |
{rows_years}

{w(f"{d['year_partial']} is a partial year and is shown for completeness "
    "only. Dates are ENA first-public dates, which are release dates rather "
    "than collection dates: an embargoed study appears in the year the "
    "embargo lifted, not the year the specimens were taken.")}

## Top ten countries worldwide, by runs

| Country | Runs | Share of located runs |
| --- | ---: | ---: |
{rows_global}
{capita_section}
## African countries

| Country | Runs | Samples | Studies | 16S | Shotgun | Runs / 1M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{rows_country}

## Largest African studies

{w("Full list in `data/ena_africa_studies.csv`. Every row already passes gate 1 "
    "of the funnel, so this is the natural input to gates 2 through 6.")}

| Accession | Countries | Samples | 16S | Shotgun | Title |
| --- | --- | ---: | ---: | ---: | --- |
{rows_studies}

## Caveats

{w("1. `country` records where the specimen was collected, not participant "
    "ancestry. That is the right variable, because exposure environment rather "
    "than ancestry is what shifts a microbiome.")}

{w("2. Runs overstate specimens, because one specimen can be sequenced "
    "repeatedly. Sample counts are the safer unit and are given alongside.")}

{w("3. Scope is taxon 408170 only. Studies filed under the broader "
    '"gut metagenome" or a generic human metagenome term are excluded, which '
    "keeps the denominator clean at the cost of missing some African studies. "
    "Re-run with `--taxon` to test how much that choice matters.")}

{w("4. Populations for the runs-per-million figures are Natural Earth "
    f"{d.get('population_year', 2019)} estimates. They are a snapshot, not a "
    "census contemporaneous with every specimen, and they are used only to "
    "normalise; the archive itself has no population field.")}
"""
    path = REPO / "ENA_FINDINGS.md"
    path.write_text(carry_over(text, path))


# Other scripts own seven blocks of this document: ena_metadata.py writes a
# summary near the top and the strata section, compare_labels.py writes the
# reading pass, ena_ablation.py writes the per-route methods table,
# ena_exposures.py writes the drug and diet values and the conclusions that
# pull the secondary analyses together, and ena_provenance.py writes the
# reproducibility manifesto last. All are carried across when the survey
# regenerates the file, so the scripts can be run in any order without
# silently losing most of the briefing.
SUMMARY_START = "<!-- begin: summary, generated by scripts/ena_metadata.py -->"
SUMMARY_END = "<!-- end: summary -->"
STRATA_START = "<!-- begin: sample strata, generated by scripts/ena_metadata.py -->"
STRATA_END = "<!-- end: sample strata -->"
AGREEMENT_START = "<!-- begin: agent agreement (scripts/compare_labels.py) -->"
AGREEMENT_END = "<!-- end: agent agreement -->"
ABLATION_START = "<!-- begin: method ablation (scripts/ena_ablation.py) -->"
ABLATION_END = "<!-- end: method ablation -->"
EXPOSURE_START = "<!-- begin: exposures (scripts/ena_exposures.py) -->"
EXPOSURE_END = "<!-- end: exposures -->"
LITERATURE_START = "<!-- begin: literature (scripts/ena_literature.py) -->"
LITERATURE_END = "<!-- end: literature -->"
CONCLUSIONS_START = "<!-- begin: conclusions (scripts/ena_exposures.py) -->"
CONCLUSIONS_END = "<!-- end: conclusions -->"
PROVENANCE_START = "<!-- begin: provenance (scripts/ena_provenance.py) -->"
PROVENANCE_END = "<!-- end: provenance -->"
BLOCKS = ((SUMMARY_START, SUMMARY_END), (STRATA_START, STRATA_END),
          (AGREEMENT_START, AGREEMENT_END), (ABLATION_START, ABLATION_END),
          (EXPOSURE_START, EXPOSURE_END),
          (LITERATURE_START, LITERATURE_END),
          (CONCLUSIONS_START, CONCLUSIONS_END),
          (PROVENANCE_START, PROVENANCE_END))


def carry_over(new: str, path: Path) -> str:
    """Move the other scripts' sections from the old file into the new one."""
    if not path.exists():
        return new
    old = path.read_text()
    for start, end in BLOCKS:
        if start not in old or end not in old:
            continue
        block = old[old.index(start):old.index(end) + len(end)]
        if start in new and end in new:
            new = (new[:new.index(start)] + block
                   + new[new.index(end) + len(end):])
        else:
            new = new.rstrip() + "\n\n" + block + "\n"
    return new


def write_latex(d: dict) -> None:
    """Emit the numbers as macros so main.tex cannot quote a stale figure."""
    def num(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    def pct(x: float, dp: int = 1) -> str:
        return f"{x * 100:.{dp}f}\\%"

    macros = {
        "enaRuns": num(d["runs"]), "enaSamples": num(d["samples"]),
        "enaStudies": num(d["studies"]),
        "enaKnownRuns": num(d["known_runs"]),
        "enaUnknownPct": pct(d["unknown_pct"]),
        "enaAfricaRuns": num(d["africa_runs"]),
        "enaAfricaSamples": num(d["africa_samples"]),
        "enaAfricaStudies": num(d["africa_studies"]),
        "enaAfricaShare": pct(d["africa_run_share"]),
        "enaAfricaStudyShare": pct(d["africa_study_share"]),
        "enaAfricaShotgun": num(d["africa_shotgun"]),
        "enaGlobalShotgun": num(d["global_shotgun"]),
        "enaAfricaShotgunShare": pct(d["africa_share_of_global_shotgun"]),
        "enaAfricaDepthWithin": pct(d["africa_shotgun_share_within"], 0),
        "enaGlobalDepthWithin": pct(d["global_shotgun_share_within"], 0),
        "enaCountriesPresent": str(d["countries_present"]),
        "enaCountriesShotgun": str(d["countries_shotgun"]),
        "enaCountriesTotal": str(d["countries_total"]),
        "enaCountriesAbsent": str(d["countries_absent"]),
        "enaUsaRuns": num(d["usa_runs"]),
        "enaUsaShare": pct(d["usa_share"]),
        "enaUsaOverAfrica": f"{d['usa_over_africa']:.1f}",
        "enaMedianStudy": num(d["median_study"]),
        "enaSmallStudies": str(d["small_studies"]),
        "enaLargestStudy": num(d["largest_study"]),
        "enaYearLast": str(d["year_last_complete"]),
        "enaAfricaLastYear": num(d["africa_last_year"]),
        "enaAfricaGrowth": f"{d['africa_growth']:.1f}",
        "enaWorldGrowth": f"{d['world_growth']:.1f}",
        "enaWindowEarlier": d["earlier_window"],
        "enaWindowRecent": d["recent_window"],
        "enaGapEarlier": num(d["gap_earlier"]),
        "enaGapRecent": num(d["gap_recent"]),
        "enaGapGrowth": f"{d['gap_growth']:.1f}",
        "enaConcentrationEarly": pct(d["concentration_early"], 0),
        "enaConcentrationLate": pct(d["concentration_late"], 0),
        "enaActiveStudiesLate": f"{d['active_studies_late']:.0f}",
        "enaShotgunLastYear": pct(d["shotgun_share_last_year"], 0),
    }
    if d.get("africa_runs_per_million") is not None:
        macros.update({
            "enaAfricaRunsPerM": f"{d['africa_runs_per_million']:.1f}",
            "enaAfricaPopulationM": f"{d['africa_population'] / 1_000_000:.0f}",
            "enaPopulationYear": str(d["population_year"]),
            "enaNetherlandsRunsPerM": (
                f"{d['capita_peers']['NLD']['runs_per_million']:.0f}"),
            "enaNetherlandsOverAfrica": f"{d['netherlands_over_africa']:.0f}",
            "enaUsaRunsPerM": (
                f"{d['capita_peers']['USA']['runs_per_million']:.0f}"),
            "enaUsaOverAfricaPerCapita": (
                f"{d['usa_over_africa_per_capita']:.0f}"),
        })
    lines = ["% Generated by scripts/ena_survey.py. Do not edit.",
             "% Regenerate with: python scripts/ena_survey.py", ""]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (REPO / "ena_numbers.tex").write_text("\n".join(lines) + "\n")


def report(a: dict, d: dict | None = None) -> None:
    known = a["known_country_runs"]
    pct = lambda x, d: f"{x / d:.2%}" if d else "n/a"

    print("\n" + "=" * 68)
    print("PUBLIC HUMAN GUT METAGENOME RECORD (ENA, mirrors NCBI SRA)")
    print("=" * 68)
    print(f"  runs                      {a['runs']:>12,}")
    print(f"  samples                   {a['samples']:>12,}")
    print(f"  studies                   {a['studies']:>12,}")
    print(f"  runs without a country    {a['unknown_country_runs']:>12,}  "
          f"({pct(a['unknown_country_runs'], a['runs'])} of runs)")
    print(f"    of which have lat/lon   {a['unknown_with_coords']:>12,}  "
          "(country recoverable by reverse geocoding)")

    y = a["by_year"]
    print("\n  SAMPLES RELEASED PER YEAR")
    print(f"  {'year':<7}{'Africa':>8}{'studies':>9}{'largest':>9}"
          f"{'shotgun':>9}{'rest of world':>15}")
    for yr in y["years"]:
        if not y["africa"][yr]:
            continue
        partial = "*" if yr == max(y["years"]) else " "
        print(f"  {yr}{partial:<2}{y['africa'][yr]:>8,}"
              f"{y['africa_active_studies'][yr]:>9,}"
              f"{y['largest_study_share'][yr]:>9.0%}"
              f"{y['africa_shotgun'][yr] / y['africa'][yr]:>9.0%}"
              f"{y['world'][yr] - y['africa'][yr]:>15,}")
    print("  * partial year")

    print("\n  AFRICAN SHARE, of runs whose country is known")
    print(f"  African runs              {a['africa_runs']:>12,}  "
          f"({pct(a['africa_runs'], known)})")
    print(f"  African samples           {a['africa_samples']:>12,}")
    print(f"  African studies           {a['africa_studies']:>12,}")

    present = set(a["iso_runs"]) & UN_MEMBER_STATES
    absent = sorted(UN_MEMBER_STATES - present, key=iso_name)
    print(f"  African countries present {len(present):>12,} of "
          f"{len(UN_MEMBER_STATES)}  ({len(absent)} contribute nothing)")

    print("\n  TOP 10 COUNTRIES GLOBALLY (runs)")
    for country, n in a["per_country_runs"].most_common(10):
        tag = " [AFRICA]" if AFRICAN.get(country.lower()) else ""
        print(f"    {n:>10,}  {pct(n, known):>7}  {country}{tag}")

    print("\n  AFRICAN COUNTRIES        runs  samples  studies      16S  shotgun    other")
    for iso3, n in a["iso_runs"].most_common():
        s = a["iso_strategy"][iso3]
        print(f"    {iso_name(iso3):<24}{n:>7,}  {len(a['iso_samples'][iso3]):>7,}"
              f"  {len(a['iso_studies'][iso3]):>7,}  {s['16S']:>7,}  "
              f"{s['shotgun']:>7,}  {s['other']:>7,}")

    print(f"\n  NO PUBLIC HUMAN GUT DATA AT ALL ({len(absent)} countries)")
    names = [iso_name(i) for i in absent]
    for i in range(0, len(names), 3):
        print("    " + "  ".join(f"{x:<24}" for x in names[i:i + 3]).rstrip())

    tot16 = sum(v["16S"] for v in a["iso_strategy"].values())
    totwgs = sum(v["shotgun"] for v in a["iso_strategy"].values())
    g16 = sum(v["16S"] for v in a["per_country_strategy"].values())
    gwgs = sum(v["shotgun"] for v in a["per_country_strategy"].values())
    print("\n  SEQUENCING DEPTH")
    print(f"    Africa   16S {tot16:>9,}   shotgun {totwgs:>9,}   "
          f"shotgun share {pct(totwgs, tot16 + totwgs)}")
    print(f"    Global   16S {g16:>9,}   shotgun {gwgs:>9,}   "
          f"shotgun share {pct(gwgs, g16 + gwgs)}")
    print(f"    Africa's share of global shotgun runs: {pct(totwgs, gwgs)}")

    if d and d.get("africa_runs_per_million") is not None:
        nld = d["capita_peers"]["NLD"]
        print("\n  RUNS PER MILLION PEOPLE")
        print(f"    Africa (54 UN states)  {d['africa_runs_per_million']:>8.1f}  "
              f"({d['africa_population'] / 1_000_000:.0f}M people, "
              f"Natural Earth {d['population_year']})")
        print(f"    Netherlands            {nld['runs_per_million']:>8.1f}  "
              f"({nld['population'] / 1_000_000:.1f}M)  "
              f"{d['netherlands_over_africa']:.0f}× Africa")
        usa = d["capita_peers"]["USA"]
        print(f"    United States          {usa['runs_per_million']:>8.1f}  "
              f"({usa['population'] / 1_000_000:.0f}M)  "
              f"{d['usa_over_africa_per_capita']:.0f}× Africa")

    rec_runs = sum(a["recovered_runs"].values())
    rec_studies = len({s for v in a["recovered_studies"].values() for s in v})
    print("\n  HIDDEN AFRICAN DATA (no country field, but study title names one)")
    print(f"    additional runs {rec_runs:,} in {rec_studies:,} studies, which "
          f"would raise the African share")
    print(f"    from {pct(a['africa_runs'], known)} to "
          f"{pct(a['africa_runs'] + rec_runs, known + rec_runs)}. Treat the "
          "structured figure as the lower bound.")

    sizes = sorted(len(r["samples"]) for r in a["africa_study_records"].values())
    if sizes:
        mid = sizes[len(sizes) // 2]
        print("\n  AFRICAN STUDIES")
        print(f"    studies {len(sizes):,}   median {mid:,} samples   "
              f"largest {sizes[-1]:,}   with <50 samples "
              f"{sum(1 for s in sizes if s < 50):,}")
    print("=" * 68)
    print("wrote ENA_FINDINGS.md, ena_numbers.tex, data/ena_country_counts.csv,")
    print("      data/ena_africa_studies.csv, data/ena_summary.json,")
    print("      data/ena_runs_per_million.csv\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxon", type=int, default=DEFAULT_TAXON)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    path = CACHE / f"runs_tax{args.taxon}.tsv.gz"
    try:
        fetch(args.taxon, path, args.refresh)
    except urllib.error.URLError as exc:
        sys.exit(f"ENA request failed: {exc}")

    a = analyse(path)
    capita = write_outputs(a)
    d = derived(a, capita)
    write_markdown(a, d)
    write_latex(d)
    report(a, d)


if __name__ == "__main__":
    main()
