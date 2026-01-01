#!/usr/bin/env python3
"""Search PubMed for candidate African gut microbiome studies.

    python scripts/search_studies.py --dry-run          # print the query only
    python scripts/search_studies.py --max 2000         # run it, write candidates

Writes ``data/candidates.csv`` with one row per unique record, ready for title
and abstract screening, and writes the exact query used to
``data/search_query.txt`` so the reported numbers stay tied to a reproducible
search.

The script deliberately over-retrieves. Recall matters more than precision at
this stage, because a study missed here never reaches the funnel, while a false
positive costs one line of screening. Screening decisions belong in
``data/candidates.csv``, not in this query.

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# Country names plus the alternate forms and demonyms that appear in titles and
# abstracts. Regions are included because many studies name only the region.
COUNTRIES: dict[str, tuple[str, ...]] = {
    "DZA": ("Algeria", "Algerian"), "AGO": ("Angola", "Angolan"),
    "BEN": ("Benin", "Beninese"), "BWA": ("Botswana", "Botswanan", "Motswana"),
    "BFA": ("Burkina Faso", "Burkinabe"), "BDI": ("Burundi", "Burundian"),
    "CPV": ("Cabo Verde", "Cape Verde"), "CMR": ("Cameroon", "Cameroonian"),
    "CAF": ("Central African Republic",), "TCD": ("Chad", "Chadian"),
    "COM": ("Comoros",), "COG": ("Republic of the Congo", "Congo-Brazzaville"),
    "COD": ("Democratic Republic of the Congo", "DR Congo", "Congolese"),
    "DJI": ("Djibouti",), "EGY": ("Egypt", "Egyptian"),
    "GNQ": ("Equatorial Guinea",), "ERI": ("Eritrea", "Eritrean"),
    "SWZ": ("Eswatini", "Swaziland"), "ETH": ("Ethiopia", "Ethiopian"),
    "GAB": ("Gabon", "Gabonese"), "GMB": ("Gambia", "Gambian"),
    "GHA": ("Ghana", "Ghanaian"), "GIN": ("Guinea", "Guinean"),
    "GNB": ("Guinea-Bissau",), "CIV": ("Cote d'Ivoire", "Ivory Coast", "Ivorian"),
    "KEN": ("Kenya", "Kenyan"), "LSO": ("Lesotho", "Basotho"),
    "LBR": ("Liberia", "Liberian"), "LBY": ("Libya", "Libyan"),
    "MDG": ("Madagascar", "Malagasy"), "MWI": ("Malawi", "Malawian"),
    "MLI": ("Mali", "Malian"), "MRT": ("Mauritania", "Mauritanian"),
    "MUS": ("Mauritius", "Mauritian"), "MAR": ("Morocco", "Moroccan"),
    "MOZ": ("Mozambique", "Mozambican"), "NAM": ("Namibia", "Namibian"),
    "NER": ("Niger", "Nigerien"), "NGA": ("Nigeria", "Nigerian"),
    "RWA": ("Rwanda", "Rwandan"), "STP": ("Sao Tome",),
    "SEN": ("Senegal", "Senegalese"), "SYC": ("Seychelles",),
    "SLE": ("Sierra Leone", "Sierra Leonean"), "SOM": ("Somalia", "Somali"),
    "ZAF": ("South Africa", "South African"), "SSD": ("South Sudan",),
    "SDN": ("Sudan", "Sudanese"), "TZA": ("Tanzania", "Tanzanian"),
    "TGO": ("Togo", "Togolese"), "TUN": ("Tunisia", "Tunisian"),
    "UGA": ("Uganda", "Ugandan"), "ZMB": ("Zambia", "Zambian"),
    "ZWE": ("Zimbabwe", "Zimbabwean"), "ESH": ("Western Sahara",),
}

REGIONS = (
    "Africa", "African", "sub-Saharan", "subSaharan", "West Africa",
    "East Africa", "Southern Africa", "North Africa", "Central Africa",
    "Sahel", "Hadza", "Maasai", "Bantu", "BaAka", "Batwa", "San people",
)

MICROBIOME_TERMS = (
    "microbiome", "microbiota", "metagenome", "metagenomic", "metagenomics",
    "16S rRNA", "16S ribosomal RNA", "amplicon sequencing", "shotgun sequencing",
    "gut flora", "bacteriome", "metatranscriptom", "microbial community",
)

SPECIMEN_TERMS = (
    "gut", "intestinal", "faecal", "fecal", "stool", "colonic", "enteric",
    "gastrointestinal", "rectal swab",
)


def _or_block(terms, fields=("Title/Abstract",)) -> str:
    parts = [f'"{term}"[{field}]' for term in terms for field in fields]
    return "(" + " OR ".join(parts) + ")"


def build_query() -> str:
    """Geography AND microbiome AND specimen, restricted to human studies."""
    geography = sorted({name for names in COUNTRIES.values() for name in names} | set(REGIONS))
    return " AND ".join((
        _or_block(geography),
        _or_block(MICROBIOME_TERMS),
        _or_block(SPECIMEN_TERMS),
        '("humans"[MeSH Terms] OR "human"[Title/Abstract])',
    ))


def _post(url: str, params: dict, retries: int = 3) -> bytes:
    """POST rather than GET: the geography clause alone exceeds the URI limit."""
    body = urllib.parse.urlencode(params).encode("utf-8")
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries - 1:
                raise SystemExit(
                    f"network request failed: {error}\n"
                    "If this machine has no outbound access, run with --dry-run and "
                    "execute the printed query in the PubMed web interface instead."
                ) from error
            time.sleep(2 * (attempt + 1))
    raise SystemExit("unreachable")


def esearch(query: str, retmax: int, api_key: str | None) -> list[str]:
    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": str(retmax)}
    if api_key:
        params["api_key"] = api_key
    payload = json.loads(_post(f"{EUTILS}/esearch.fcgi", params))
    result = payload.get("esearchresult", {})
    print(f"PubMed reports {result.get('count', '?')} matching records; "
          f"retrieving up to {retmax}.")
    return result.get("idlist", [])


def _text(node, path: str) -> str:
    found = node.find(path)
    return "".join(found.itertext()).strip() if found is not None else ""


def article_doi(article: ET.Element) -> str:
    """Return this article's DOI only — never a reference-list DOI.

    PubMed XML nests cited works under ``ReferenceList``, each with its own
    ``ArticleId[@IdType='doi']``. A bare ``.//ArticleId`` walk therefore
    collides unrelated records on shared citations and silently drops real
    African gut papers at deduplication. Prefer the article ``ArticleIdList``,
    then ``ELocationID``.
    """
    for ident in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if ident.get("IdType") == "doi":
            value = (ident.text or "").strip()
            if value:
                return value
    for eloc in article.findall("./MedlineCitation/Article/ELocationID"):
        if eloc.get("EIdType") == "doi":
            value = (eloc.text or "").strip()
            if value:
                return value
    return ""


def efetch(pmids: list[str], api_key: str | None, batch: int = 200) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for start in range(0, len(pmids), batch):
        chunk = pmids[start:start + batch]
        params = {"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"}
        if api_key:
            params["api_key"] = api_key
        root = ET.fromstring(_post(f"{EUTILS}/efetch.fcgi", params))
        for article in root.findall(".//PubmedArticle"):
            abstract = " ".join(
                "".join(part.itertext()).strip()
                for part in article.findall(".//Abstract/AbstractText")
            )
            pubtypes = ";".join(
                (node.text or "").strip()
                for node in article.findall(".//PublicationType")
            )
            records.append({
                "pmid": _text(article, "./MedlineCitation/PMID") or _text(article, ".//PMID"),
                "doi": article_doi(article),
                "year": _text(article, ".//PubDate/Year") or _text(article, ".//PubDate/MedlineDate")[:4],
                "first_author": _text(article, ".//Author/LastName"),
                "journal": _text(article, ".//Journal/ISOAbbreviation"),
                "title": _text(article, ".//ArticleTitle"),
                "pubtype": pubtypes,
                "abstract": abstract,
            })
        print(f"  fetched {min(start + batch, len(pmids))}/{len(pmids)}")
        time.sleep(0.34 if not api_key else 0.11)
    return records


def normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def deduplicate(records: list[dict[str, str]]) -> list[dict[str, str]]:
    seen_doi: set[str] = set()
    seen_title: set[str] = set()
    unique: list[dict[str, str]] = []
    for record in records:
        doi = record["doi"].lower().strip()
        title = normalise_title(record["title"])
        if (doi and doi in seen_doi) or (title and title in seen_title):
            continue
        if doi:
            seen_doi.add(doi)
        if title:
            seen_title.add(title)
        unique.append(record)
    return unique


# Phrases that look like a country mention but are not one. Checked before the
# country pattern, because "Niger" is a substring of "Nigeria" and "Guinea"
# appears in several unrelated names.
FALSE_FRIENDS: dict[str, tuple[str, ...]] = {
    "GIN": ("guinea pig", "guinea-bissau", "guinea bissau", "equatorial guinea",
            "papua new guinea", "new guinea"),
    "NER": ("nigeria", "nigerian"),
    "COG": ("democratic republic",),
    "SDN": ("south sudan",),
    "GMB": ("the gambia river",),
}

_COUNTRY_PATTERNS = {
    code: re.compile(r"\b(" + "|".join(re.escape(name.lower()) for name in names) + r")\b")
    for code, names in COUNTRIES.items()
}


def normalise_text(text: str) -> str:
    """Lowercase, strip accents, and regularise apostrophes.

    Without this, ``Cote d'Ivoire`` and ``Cote d'Ivoire`` written with an
    accented o and a curly apostrophe are three different strings, and studies
    are silently attributed to no country at all.
    """
    folded = unicodedata.normalize("NFKD", text.lower().replace("\u2019", "'"))
    return "".join(char for char in folded if not unicodedata.combining(char))


def guess_countries(record: dict[str, str]) -> str:
    """Pre-annotate likely countries so screening starts from a suggestion.

    Word-boundary matching, because substring matching silently attributes every
    Nigerian study to Niger and every Somali study to Mali. The suggestion is a
    starting point for the human screener, never a final assignment.
    """
    haystack = normalise_text(f"{record['title']} {record['abstract']}")
    hits = []
    for code, pattern in _COUNTRY_PATTERNS.items():
        masked = haystack
        for phrase in FALSE_FRIENDS.get(code, ()):
            masked = masked.replace(phrase, " " * len(phrase))
        if pattern.search(masked):
            hits.append(code)
    return ";".join(sorted(hits))


CANDIDATE_FIELDS = (
    "pmid", "doi", "year", "first_author", "journal", "title", "pubtype",
    "suggested_countries", "screen_decision", "screen_reason", "abstract",
)


def write_candidates(records: list[dict[str, str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({
                **{field: record.get(field, "") for field in CANDIDATE_FIELDS},
                "suggested_countries": guess_countries(record),
                "screen_decision": "",
                "screen_reason": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the query and exit without touching the network")
    parser.add_argument("--max", type=int, default=5000, help="maximum records to retrieve")
    parser.add_argument("--api-key", default=None,
                        help="NCBI API key; raises the rate limit from 3/s to 10/s")
    parser.add_argument("--out", default="data/candidates.csv")
    parser.add_argument("--annotate-only", action="store_true",
                        help="recompute suggested_countries in an existing candidates file "
                             "without contacting PubMed; screening decisions are preserved")
    args = parser.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out

    if args.annotate_only:
        with out.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        for record in existing:
            record["suggested_countries"] = guess_countries(record)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CANDIDATE_FIELDS)
            writer.writeheader()
            writer.writerows({f: r.get(f, "") for f in CANDIDATE_FIELDS} for r in existing)
        print(f"re-annotated {len(existing)} rows in {out}")
        return

    DATA.mkdir(exist_ok=True)
    query = build_query()
    (DATA / "search_query.txt").write_text(query + "\n", encoding="utf-8")
    print(f"query written to {DATA / 'search_query.txt'} ({len(query)} characters)\n")

    if args.dry_run:
        print(query)
        return

    pmids = esearch(query, args.max, args.api_key)
    if not pmids:
        raise SystemExit("no records returned")
    records = deduplicate(efetch(pmids, args.api_key))
    write_candidates(records, out)
    summary = {
        "identified": len(pmids),
        "unique": len(records),
        "duplicates": len(pmids) - len(records),
    }
    (DATA / "search_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n{len(pmids)} records retrieved, {len(records)} unique, written to {out}")
    print(f"search summary written to {DATA / 'search_summary.json'}")
    print("Next: screen each row, set screen_decision to include or exclude, then "
          "transfer included studies into data/studies.csv.")


if __name__ == "__main__":
    main()
