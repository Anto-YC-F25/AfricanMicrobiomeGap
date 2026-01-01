#!/usr/bin/env python3
"""Heuristically pre-screen the PubMed candidate set.

    python scripts/prescreen.py                 # write data/candidates_screened.csv
    python scripts/prescreen.py --audit 25      # also print a sample of exclusions

Reads ``data/candidates.csv`` and writes ``data/candidates_screened.csv`` with
three columns added: ``priority``, ``auto_flags``, and a pre-filled
``screen_decision`` for records the heuristics can safely discard.

Two rules govern this script.

First, it never auto-includes. Inclusion is a judgement about study design that
the abstract often does not support, so every surviving record still needs a
human decision. The script only removes records that are obviously out of scope,
which is the part of screening that is mechanical.

Second, an existing human ``screen_decision`` is never overwritten. Re-running
after screening has begun is safe.

Auto-exclusions are recall-oriented in the conservative direction: a rule fires
only on strong evidence, because a wrongly excluded study never reaches the
funnel, whereas a wrongly retained one costs one line of reading. Use
``--audit`` to check the rules against real titles before trusting them.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_studies import REGIONS, normalise_text

REGION_TERMS = tuple(normalise_text(term) for term in REGIONS)

SECONDARY_PUBTYPES = {
    "review", "meta-analysis", "systematic review", "scoping review",
    "editorial", "comment", "news", "letter", "case reports",
    "published erratum", "retraction of publication", "biography",
}
PROTOCOL_PUBTYPES = {"clinical trial protocol"}

# Matched against the title only. A title is a deliberate summary of the study
# subject, so a host word there is strong evidence; the same word in an abstract
# is often an aside about a mouse experiment inside a human study.
NON_HUMAN_HOST = (
    "cattle", "bovine", "calf", "calves", "poultry", "chicken", "broiler",
    "swine", "piglet", "porcine", "goat", "sheep", "ovine", "camel", "donkey",
    "equine", "horse", "dog", "canine", "cat", "feline", "rabbit", "buffalo",
    "livestock", "veterinary", "zoo animal", "wildlife", "gorilla", "chimpanzee",
    "baboon", "macaque", "vervet", "lemur", "bat", "rodent", "wild mice",
    "fish", "tilapia", "shrimp", "poultry farm", "termite", "insect", "honeybee",
    "mosquito", "tsetse", "snail", "helminth culture", "murine",
)
HUMAN_ANCHOR = (
    "patient", "children", "child", "infant", "adult", "women", "men", "human",
    "participant", "cohort", "volunteer", "pregnan", "neonat", "student",
    "mother", "elderly", "individuals",
)

ENVIRONMENTAL = (
    "soil", "wastewater", "sewage", "sludge", "river water", "drinking water",
    "borehole", "irrigation", "compost", "abattoir", "slaughterhouse",
    "retail meat", "raw milk", "cheese", "fermented food", "fermented milk",
    "beverage", "cereal", "crop", "rhizosphere", "seawater", "sediment",
)

NON_GUT_SITE = (
    "oral", "saliva", "dental", "periodont", "vaginal", "cervicovaginal",
    "skin", "cutaneous", "nasal", "nasopharyng", "oropharyng", "sputum",
    "lung", "airway", "respiratory", "breast milk", "urinary", "urine",
    "bladder", "ocular", "conjunctiv", "wound", "placenta", "semen", "blood",
)
GUT_ANCHOR = (
    "gut", "faecal", "fecal", "stool", "intestin", "colon", "enteric",
    "gastrointestinal", "rectal", "caecal", "cecal", "ileal", "duoden",
)

DIASPORA = ("african american", "african-american", "black american")

CLINICAL_SIGNAL = (
    "treatment", "therapy", "therapeutic", "drug", "antibiotic", "antimicrobial therapy",
    "antiretroviral", "chemotherapy", "regimen", "dose", "dosing", "adherence",
    "response", "responder", "toxicity", "adverse", "efficacy", "outcome",
    "survival", "remission", "relapse", "progression", "randomi", "trial",
    "longitudinal", "follow-up", "baseline and", "pre-treatment", "post-treatment",
)
DISEASE_SIGNAL = (
    "hiv", "tuberculosis", " tb ", "malaria", "cancer", "carcinoma", "tumour",
    "tumor", "diabetes", "obesity", "malnutrition", "kwashiorkor", "stunting",
    "diarrhoea", "diarrhea", "cholera", "typhoid", "schistosom", "helminth",
    "anaemia", "anemia", "sickle", "hypertension", "inflammatory bowel",
    "colitis", "crohn", "irritable bowel", "cirrhosis", "hepatitis", "covid",
)
DEEP_SEQ = ("shotgun", "metagenomic", "metagenome", "whole genome", "multi-omic", "multiomic")


_MATCHERS: dict[int, list[tuple[str, re.Pattern]]] = {}


def contains(haystack: str, needles: tuple[str, ...]) -> list[str]:
    """Word-boundary matching.

    Substring matching is not safe here. ``cat`` matches ``translocation``,
    ``bat`` matches ``habitat``, and ``fish`` matches ``selfish``, each of which
    silently discards a real human cohort study.
    """
    key = id(needles)
    if key not in _MATCHERS:
        _MATCHERS[key] = [
            (needle, re.compile(r"(?<!\w)" + re.escape(needle.strip()) + r"(?!\w)"))
            for needle in needles
        ]
    return [needle for needle, pattern in _MATCHERS[key] if pattern.search(haystack)]


def classify(row: dict[str, str]) -> tuple[str, str, str, str]:
    """Return (decision, reason, priority, flags) for one candidate record."""
    title = normalise_text(row.get("title", ""))
    abstract = normalise_text(row.get("abstract", ""))
    blob = f"{title} {abstract}"
    pubtypes = {t.strip().lower() for t in row.get("pubtype", "").split(";") if t.strip()}
    countries = [c for c in row.get("suggested_countries", "").split(";") if c]
    flags: list[str] = []

    secondary = pubtypes & SECONDARY_PUBTYPES
    if secondary:
        return "exclude", f"secondary publication ({', '.join(sorted(secondary))})", "", ""
    if pubtypes & PROTOCOL_PUBTYPES:
        return "exclude", "trial protocol, reports no results", "", ""

    hosts = contains(title, NON_HUMAN_HOST)
    if hosts and not contains(title, HUMAN_ANCHOR):
        return "exclude", f"non-human host in title ({hosts[0]})", "", ""

    environmental = contains(title, ENVIRONMENTAL)
    if environmental and not contains(title, HUMAN_ANCHOR):
        return "exclude", f"environmental or food matrix ({environmental[0]})", "", ""

    sites = contains(title, NON_GUT_SITE)
    if sites and not contains(blob, GUT_ANCHOR):
        return "exclude", f"non-gut specimen ({sites[0]}), no gut term anywhere", "", ""

    if contains(blob, DIASPORA) and not countries:
        return "exclude", "African-ancestry population outside Africa", "", ""

    # Region terms are checked against the same list the search used, so a study
    # named only for its population (Hadza, Maasai) is not discarded for lacking
    # a country name.
    if not countries and not contains(blob, REGION_TERMS):
        return "exclude", "no African country or region in title or abstract", "", ""

    # Survives the exclusions. Rank what a human should read first.
    if not countries:
        flags.append("region-only")
    if contains(blob, DEEP_SEQ):
        flags.append("deep-seq")
    has_clinical = bool(contains(blob, CLINICAL_SIGNAL))
    has_disease = bool(contains(blob, DISEASE_SIGNAL))
    if has_clinical:
        flags.append("clinical-signal")
    if has_disease:
        flags.append("disease-signal")

    if countries and has_clinical and has_disease:
        priority = "high"
    elif countries and (has_clinical or has_disease):
        priority = "medium"
    else:
        priority = "low"
    return "", "", priority, ";".join(flags)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="data/candidates.csv")
    parser.add_argument("--out", default="data/candidates_screened.csv")
    parser.add_argument("--audit", type=int, default=0,
                        help="print this many random auto-excluded titles per rule")
    parser.add_argument("--seed", type=int, default=0, help="random seed for the audit sample")
    args = parser.parse_args()

    source = Path(args.candidates)
    if not source.is_absolute():
        source = REPO / source
    target = Path(args.out)
    if not target.is_absolute():
        target = REPO / target

    # Preserve decisions already made in the output file.
    prior: dict[str, dict[str, str]] = {}
    if target.exists():
        with target.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("screen_decision", "").strip():
                    prior[row["pmid"]] = row

    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    reasons: Counter = Counter()
    priorities: Counter = Counter()
    excluded_examples: dict[str, list[str]] = {}
    kept_human = 0

    for row in rows:
        existing = prior.get(row["pmid"])
        if existing:
            row["screen_decision"] = existing["screen_decision"]
            row["screen_reason"] = existing.get("screen_reason", "")
            row["priority"] = existing.get("priority", "")
            row["auto_flags"] = existing.get("auto_flags", "")
            kept_human += 1
            priorities[f"preserved: {row['screen_decision']}"] += 1
            continue
        decision, reason, priority, flags = classify(row)
        row["screen_decision"] = decision
        row["screen_reason"] = reason
        row["priority"] = priority
        row["auto_flags"] = flags
        if decision == "exclude":
            key = reason.split(" (")[0]
            reasons[key] += 1
            excluded_examples.setdefault(key, []).append(row["title"])
        else:
            priorities[priority] += 1

    fields = list(rows[0].keys())
    for extra in ("priority", "auto_flags"):
        if extra not in fields:
            fields.insert(fields.index("screen_reason") + 1, extra)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    total_excluded = sum(reasons.values())
    print(f"read {len(rows)} candidates from {source.name}")
    if kept_human:
        print(f"preserved {kept_human} existing human decisions")
    print(f"\nauto-excluded {total_excluded} ({100 * total_excluded / len(rows):.0f}%):")
    for reason, count in reasons.most_common():
        print(f"  {count:5d}  {reason}")
    print(f"\nremaining for human screening: {len(rows) - total_excluded - kept_human}")
    for level in ("high", "medium", "low"):
        if priorities[level]:
            print(f"  {priorities[level]:5d}  priority {level}")
    print(f"\nwrote {target}")

    if args.audit:
        random.seed(args.seed)
        print("\n" + "=" * 72)
        print("AUDIT: random auto-excluded titles. Any true positive here is a bug.")
        print("=" * 72)
        for reason, titles in excluded_examples.items():
            print(f"\n[{reason}]  n={len(titles)}")
            for title in random.sample(titles, min(args.audit, len(titles))):
                print(f"  - {title[:150]}")


if __name__ == "__main__":
    main()
