#!/usr/bin/env python3
"""Ask what the African gut metagenome samples are actually of.

    python scripts/ena_metadata.py            # use the cache
    python scripts/ena_metadata.py --refresh  # re-download from ENA

``ena_survey.py`` counts specimens. This asks whether a specimen is usable:
who the participant was, what condition they had, where they lived, and
whether anyone recorded the drug they were taking.

The portal API is the wrong tool for that. Its ``age``, ``disease`` and
``host_status`` columns are empty for essentially every African sample, not
because the information is absent but because submitters file it under
submitter-defined tags that the portal's fixed schema never surfaces. The
sample XML carries those tags, so this fetches XML in batches and flattens
every ``SAMPLE_ATTRIBUTE`` into one long table.

That design choice matters for the result. Reading the portal alone would
have shown 0% age coverage and produced a much more damning, and false,
headline. Reading the XML shows what is genuinely recorded and what is
genuinely missing.

Outputs, all written to ``data/``:

  ena_africa_sample_meta.csv   one row per African sample, classified
  ena_africa_strata.json       the strata counts quoted in the paper
  ena_attribute_coverage.csv   every attribute tag seen, and how often

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import statistics
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_survey import (AFRICAN, CACHE, DATA, REPO, STRATA_END,
                        STRATA_START, SUMMARY_END, SUMMARY_START,
                        clean_country, iso_name)

BROWSER = "https://www.ebi.ac.uk/ena/browser/api/xml"
ATTRS = CACHE / "africa_sample_attributes.tsv.gz"

# Accessions per XML request. Long enough to keep the request count in the
# low hundreds, short enough that the URL stays well inside any server limit.
BATCH = 250

# Submitters write "not collected" in a field they are required to fill. Any
# of these counts as absent, otherwise coverage is overstated by every
# submitter who was honest about having nothing.
NULLISH = {
    "", "na", "n/a", "none", "null", "missing", "unknown", "unspecified",
    "not applicable", "not collected", "not provided", "not available",
    "not recorded", "not determined", "no", "-", ".", "restricted access",
    "uncalculated", "not reported", "nan",
}

# For these concepts the fields are usually yes/no questions, so "no" and
# "none" are answers rather than refusals. Counting "no antibiotics" as
# missing data would understate exactly the coverage this script measures.
BOOLEAN_CONCEPTS = {"disease", "medication", "diet"}
NEGATIVE_ANSWERS = {"no", "none", "never", "nil", "negative", "absent"}


def is_null(value: str, concept: str | None = None) -> bool:
    text = value.strip().lower()
    if concept in BOOLEAN_CONCEPTS and text in NEGATIVE_ANSWERS:
        return False
    return text in NULLISH


# ---------------------------------------------------------------- attributes

# Concepts are matched by pattern rather than by an enumerated tag list.
# Submitters do not agree on spellings, and one cohort alone contributes tags
# such as medication_child_sulfa_antibiotics and medication_child_doxycylcine.
# An exact-match list silently scored that study as recording no medication.
CONCEPT_PATTERNS: dict[str, str] = {
    # "age" must not be preceded by a letter, or village_grouping matches on
    # the substring age_group and a Zimbabwean village becomes an age record.
    "age": r"(?<![a-z])age(?![a-z])|host_age|life_stage|dev_stage",
    "sex": r"(^|_)sex($|_)|gender",
    # "symptom" is deliberately absent here and handled as its own concept. A
    # tag recording that a child had a fever states a symptom, not a
    # diagnosis, and folding the two together lets a cohort with no diagnosis
    # at all report disease coverage.
    "disease": r"disease|diagnos|health_state|phenotype|clinical_status|"
               r"host_status|(hiv|tb|malaria|infection)_status|"
               r"case_control|disease_stat",
    "medication": r"medication|antibiot|drug|therapy|chemo|antiretroviral|"
                  r"(^|_)arv($|_)|prophylax|vaccin|(^|_)treatment($|_)",
    "diet": r"(^|_)diet|breastfeed|breast_fed|feeding|formula|weaning",
    "subject": r"subject_id|individual_id|patient_id|(^|_)host_id($|_)|"
               r"anonymized_name|participant|source_material_id",
    "timepoint": r"timepoint|time_point|(^|_)visit($|_)|collection_timestamp|"
                 r"study_day|(^|_)week($|_)",
    "locality": r"geo_loc_name|geographic_location|(^|_)(village|town|city|"
                r"district|province|region|locality)($|_)|sampling_site|"
                r"collection_site",
    "ethnicity": r"ethnic|(^|_)tribe($|_)|(^|_)population($|_)",
    "bmi": r"(^|_)bmi($|_)|body_mass_index",
}

# Symptoms and treatments are reported as coverage but never as a diagnosis,
# so the concept exists for counting without appearing in CONCEPT_PATTERNS,
# which is a map of field-name patterns. Its values come from questionnaire
# tags instead, where the tag names the condition.
EXTRA_CONCEPTS = ("symptom",)
COVERAGE_CONCEPTS = (*CONCEPT_PATTERNS, *EXTRA_CONCEPTS)

# Tags that match a concept pattern but carry no value of their own. Units and
# accession-style fields would otherwise inflate coverage.
# `subset_*` is American Gut's flag for which curated analysis a sample
# qualifies for, so subset_ibd=True marks a sample eligible for the IBD
# comparison, cases and controls alike. Read as data it invents 16 African IBD
# samples on records whose own ibd field says "I do not have this condition",
# and reads subset_bmi=True as a body mass index.
CONCEPT_EXCLUDE = re.compile(
    r"_units$|^units|_accession$|_taxid$|scientific_name|common_name|"
    r"^host$|^organism$|package|checklist|primer|plate|^lat_lon$|^subset_"
)

# Some submitters put the unit in a neighbouring tag instead of the XML UNITS
# element, so "15" and "weeks" arrive separately and must be rejoined.
UNIT_TAGS = re.compile(r"^(host_)?age_units?$|^age_unit$")

# Others put the unit in the tag name: infant_age_(weeks) with value 6 means
# six weeks, not six years. Left unhandled, a cohort of neonates is silently
# reclassified as adults and the age finding inverts.
TAG_UNIT = re.compile(r"[_(]\s*(year|yr|month|mo|week|wk|day)s?\s*\)?($|_)")


def units_from_tag(tag: str) -> str:
    found = TAG_UNIT.search(tag)
    return found.group(1) if found else ""

_CONCEPT_RE = {c: re.compile(p) for c, p in CONCEPT_PATTERNS.items()}

# Tags that name a place below the country, and the "Nigeria: Benin City"
# convention. Every sample here has a country by construction, so counting
# geo_loc_name as locality coverage would report 100% and mean nothing. What
# decides whether a cohort is urban or rural is the part after the colon.
PLACE_TAGS = re.compile(
    r"(^|_)(village|town|city|district|province|locality|sampling_site|"
    r"collection_site|region)($|_)")


def sublocality(tag: str, value: str) -> str | None:
    if PLACE_TAGS.search(tag):
        return value
    if ":" in value:
        rest = value.split(":", 1)[1].strip()
        return rest or None
    return None


def concept_of(tag: str) -> str | None:
    if CONCEPT_EXCLUDE.search(tag):
        return None
    for concept, pattern in _CONCEPT_RE.items():
        if pattern.search(tag):
            return concept
    return None


def normalise_tag(tag: str) -> str:
    return re.sub(r"[\s\-]+", "_", tag.strip().lower())


# ------------------------------------------------------------------- fetching

def african_samples() -> dict[str, str]:
    """Sample accession -> study accession, for African runs in the cache."""
    runs = CACHE / "runs_tax408170.tsv.gz"
    if not runs.exists():
        raise SystemExit(f"{runs} missing. Run scripts/ena_survey.py first.")
    out: dict[str, str] = {}
    with gzip.open(runs, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            country = clean_country(row.get("country", ""))
            if not country or not AFRICAN.get(country.lower()):
                continue
            sample = (row.get("sample_accession") or "").strip()
            if sample:
                out[sample] = (row.get("study_accession") or "").strip()
    return out


def fetch(samples: dict[str, str], refresh: bool) -> None:
    """Flatten every sample's XML attributes into one long TSV."""
    if ATTRS.exists() and not refresh:
        print(f"using cached {ATTRS.relative_to(REPO)} (--refresh to re-fetch)")
        return
    fetch_into(ATTRS, samples)


def fetch_into(target: Path, samples: dict[str, str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    accessions = sorted(samples)
    batches = [accessions[i:i + BATCH] for i in range(0, len(accessions), BATCH)]
    print(f"fetching XML for {len(accessions):,} samples in {len(batches)} batches")

    tmp = target.with_suffix(".partial")
    written = failed = 0
    with gzip.open(tmp, "wt", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["sample_accession", "study_accession", "title",
                         "tag", "value", "units"])
        for n, batch in enumerate(batches, 1):
            try:
                xml = request(f"{BROWSER}/{','.join(batch)}")
            except urllib.error.URLError as exc:
                failed += len(batch)
                print(f"  batch {n} failed ({exc}); continuing")
                continue
            for row in parse(xml, samples):
                writer.writerow(row)
                written += 1
            print(f"  {n:>4}/{len(batches)}  {written:>9,} attributes",
                  end="\r", flush=True)
    tmp.replace(target)
    print(f"\n  {written:,} attributes written"
          + (f"; {failed:,} samples failed" if failed else ""))


def request(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                return resp.read()
        except urllib.error.URLError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def parse(xml: bytes, samples: dict[str, str]):
    root = ET.fromstring(xml)
    for sample in root.findall(".//SAMPLE"):
        acc = sample.get("accession") or ""
        # ENA and NCBI accessions coexist; the run table keys on whichever the
        # submitter used, so try both before giving up on the study link.
        ids = {acc} | {e.text.strip() for e in sample.findall(".//ID")
                       if e.text}
        study = next((samples[i] for i in ids if i in samples), "")
        key = next((i for i in ids if i in samples), acc)
        title = (sample.findtext("TITLE") or "").strip()
        for attr in sample.findall(".//SAMPLE_ATTRIBUTE"):
            tag = (attr.findtext("TAG") or "").strip()
            value = (attr.findtext("VALUE") or "").strip()
            units = (attr.findtext("UNITS") or "").strip()
            if tag:
                yield [key, study, title, normalise_tag(tag), value, units]


BASELINE = CACHE / "baseline_sample_attributes.tsv.gz"

# Non-African samples drawn for the comparison set. The full non-African record
# is roughly a million samples; at this size the coverage percentages are
# already stable to well under a point, and the fetch takes minutes rather
# than hours.
BASELINE_N = 8000
BASELINE_SEED = 20260803


def baseline_samples() -> dict[str, str]:
    """A reproducible random draw of non-African samples."""
    runs = CACHE / "runs_tax408170.tsv.gz"
    pool: dict[str, str] = {}
    with gzip.open(runs, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            country = clean_country(row.get("country", ""))
            if not country or AFRICAN.get(country.lower()):
                continue
            sample = (row.get("sample_accession") or "").strip()
            if sample:
                pool[sample] = (row.get("study_accession") or "").strip()
    chosen = random.Random(BASELINE_SEED).sample(
        sorted(pool), min(BASELINE_N, len(pool)))
    return {s: pool[s] for s in chosen}


def baseline_coverage(refresh: bool) -> dict | None:
    """Concept coverage for the non-African comparison set."""
    samples_index = baseline_samples()
    if not BASELINE.exists() or refresh:
        print(f"fetching baseline of {len(samples_index):,} non-African samples")
        fetch_into(BASELINE, samples_index)
    records, _ = read_attributes(BASELINE)
    if not records:
        return None
    # Questionnaire tags are read here too. The comparison is only meaningful
    # if both sides are scored by the same rules, and the non-African draw is
    # where those tags are most common: `ibd`, `diabetes` and `cancer` are the
    # three most frequent condition-named tags in it.
    asked = sum(1 for r in records.values() if r["answers"])
    # Disease labels for the comparison draw, from the sample record only.
    # There is no study text for these, which is the point: it makes the
    # absence of a condition in Africa checkable against a like-for-like read
    # of the rest of the archive.
    labels: Counter[str] = Counter()
    for rec in records.values():
        affirmed = [l for l, t in rec["answers"].items() if any(t.values())]
        label = (first_disease(affirmed)
                 or classify_disease(rec["values"].get("disease", ("", ""))[0]))
        if label and label not in NON_CONDITIONS:
            labels[label] += 1
    return {
        "samples": len(records),
        "studies": len({r["study"] for r in records.values()}),
        "coverage": coverage_of(records),
        "questionnaire_disease_samples": asked,
        "affirmed": sum(1 for r in records.values()
                        if any(any(t.values()) for t in r["answers"].values())),
        "disease_labels": labels,
        "disease_studies": {
            label: len({r["study"] for r in records.values()
                        if classify_disease(
                            r["values"].get("disease", ("", ""))[0]) == label
                        or label in [l for l, t in r["answers"].items()
                                     if any(t.values())]})
            for label in ("inflammatory bowel disease", "cancer")},
    }


# ---------------------------------------------------------------- classifying

AGE_WORDS = (
    (r"\b(neonat|newborn|birth)", 0.02),
    (r"\b(infant|baby|babies)", 0.5),
    (r"\b(toddler)", 2.0),
    (r"\b(child|children|paediatric|pediatric|schoolchild|juvenile)", 8.0),
    (r"\b(adolescen|teenage)", 15.0),
    (r"\b(adult|grown)", 35.0),
    (r"\b(elderly|geriatric|aged)", 70.0),
)
UNIT_TO_YEARS = {
    "year": 1.0, "years": 1.0, "yr": 1.0, "yrs": 1.0, "y": 1.0, "a": 1.0,
    "month": 1 / 12, "months": 1 / 12, "mo": 1 / 12, "mon": 1 / 12,
    "week": 1 / 52, "weeks": 1 / 52, "wk": 1 / 52, "w": 1 / 52,
    "day": 1 / 365, "days": 1 / 365, "d": 1 / 365,
    "hour": 1 / 8760, "hours": 1 / 8760,
}


def parse_age(value: str, units: str) -> float | None:
    """Best-effort age in years. Returns None when nothing can be trusted."""
    if is_null(value):
        return None
    text = value.strip().lower()

    for pattern, years in AGE_WORDS:
        if re.search(pattern, text):
            return years

    # "Week 15", "day 3": the unit leads the number.
    lead = re.match(r"^(week|wk|month|mo|day|d|year|yr)s?\s*[:# ]?\s*"
                    r"(\d+(?:\.\d+)?)$", text)
    if lead:
        return float(lead.group(2)) * UNIT_TO_YEARS.get(lead.group(1), 1.0)

    # "34", "2.5 years", "18-65", "6 months"
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not numbers:
        return None
    value_num = sum(float(n) for n in numbers[:2]) / len(numbers[:2])

    unit = (units or "").strip().lower()
    if not unit:
        trailing = re.search(r"([a-z]+)\s*$", text)
        unit = trailing.group(1) if trailing else ""
    factor = UNIT_TO_YEARS.get(unit)
    if factor is None:
        # A bare number is years by convention in MIxS host_age. Flagged in
        # the write-up, because a submitter recording infant weeks without a
        # unit would be misread as an adult.
        factor = 1.0
    return value_num * factor


def age_class(years: float | None) -> str:
    if years is None:
        return "unknown"
    if years < 18:
        return "paediatric"
    return "adult"


SEX_MAP = {
    "male": "male", "m": "male", "man": "male", "men": "male", "boy": "male",
    "female": "female", "f": "female", "woman": "female", "women": "female",
    "girl": "female",
}


def parse_sex(value: str) -> str | None:
    if is_null(value):
        return None
    return SEX_MAP.get(value.strip().lower())


# Ordered: the first match wins, so specific conditions are listed before the
# generic ones they would otherwise be swallowed by.
DISEASE_PATTERNS = (
    ("HIV", r"\bhiv\b|aids|antiretroviral|\bart[- ]?(naive|exposed)|heu\b|hei\b"),
    ("tuberculosis", r"tuberculosis|\btb\b|mycobacterium"),
    ("malaria", r"malaria|plasmodium"),
    ("malnutrition", r"malnutr|kwashiorkor|marasmus|\bsam\b|\bmam\b|stunt|wasting|underweight"),
    ("enteric infection", r"diarrh|cholera|vibrio|rotavirus|shigell|salmonell|"
                          r"campylobact|\betec\b|enteropath|giardia|crypto"
                          r"sporidi|typhoid|dysentery"),
    ("helminth", r"helminth|schistosom|ascaris|hookworm|trichuris|deworm"),
    ("inflammatory bowel disease", r"inflammatory bowel|crohn|ulcerative colitis|\bibd\b"),
    ("cancer", r"cancer|carcinoma|tumour|tumor|neoplas|oncolog|colorectal|"
               r"leukaemia|leukemia|lymphoma|myeloma|sarcoma|malignan"),
    ("diabetes", r"diabet|glycaem|glycem|insulin resist"),
    ("obesity or metabolic", r"obes|overweight|metabolic syndrome|\bbmi\b"),
    ("anaemia", r"an[ae]emi|iron deficien"),
    ("COVID-19", r"covid|sars-cov|coronavirus"),
    ("other infection", r"infect|sepsis|fever|pathogen"),
    ("healthy or control", r"healthy|control|non-?disease|normal|asymptomatic|\bnone\b"),
)


def classify_disease(text: str) -> str | None:
    lowered = text.lower()
    for label, pattern in DISEASE_PATTERNS:
        if re.search(pattern, lowered):
            return label
    return None


# ------------------------------------------------------- questionnaire tags
#
# A second way of recording a condition, which a map of field-name patterns
# cannot see. Instead of host_disease="Crohn's disease", the tag *is* the
# condition and the value is the answer: American Gut asks `ibd` and gets
# back "I do not have this condition"; a paediatric cohort asks
# `tuberculosis_child_is_treated`. Reading only fields named like disease
# scored 4,116 African samples as recording no clinical status when they
# record one, and missed that every African answer to the IBD question is a
# denial rather than a silence.

# Tag spellings that name a condition but are too ambiguous to trust in prose.
# `colitis` alone is an American Gut questionnaire item; in a paper's prose it
# as often means infectious colitis as inflammatory bowel disease.
TAG_ALIASES = (
    ("inflammatory bowel disease", r"(^|_)colitis($|_)"),
    ("diabetes", r"(^|_)glucose_intoleran"),
)

# A symptom or a treatment is evidence about the participant but not a
# diagnosis, so these are labelled separately and never become a disease.
SYMPTOM_TAG = re.compile(
    r"symptom|_now($|_)|_current($|_)|fever|diarrh|cough|vomit|nausea|"
    r"transmission|_exposure($|_)|contact_with")
TREATMENT_TAG = re.compile(
    r"_treated($|_)|is_treated|(^|_)treatment_|deworm|prophylax|_therapy")

# The value answers "does this participant have it?". Denial is tested first,
# because "never diagnosed" contains the affirmative token.
DENIAL = re.compile(
    r"^(n|no|false|negative|neg|never|none|nil|absent|normal)$|"
    r"do(es)? not have|never (had|diagnos)|not diagnos|no history")
AFFIRMATIVE = re.compile(
    r"^(y|yes|true|positive|pos|present)$|diagnos|i have|currently have|"
    r"(^|_)confirmed")

# 0 and 1 are an answer only where the tag says it is asking a yes/no
# question. Accepting bare numerals everywhere inverted a Malawian cohort:
# malnutrition_whz and stunting_haz carry 1, 2 and 3, which are severity
# codes, and reading 1 as "yes" made 103 of 107 children malnourished while
# the same records' underweight_waz_yn=0 said 102 of 108 were not.
BOOLEAN_TAG = re.compile(r"_yn($|_)|_bool($|_)|_yesno|_flag($|_)|^is_|_is_")
NUMERIC = re.compile(r"^-?\d+(\.\d+)?$")

# Tags whose name says the number is a count of episodes or days. Zero is a
# denial and anything above it an affirmation, which is unambiguous in a way
# that a bare severity code is not.
COUNT_TAG = re.compile(
    r"_num_|_number|_count($|_)|_days($|_)|_episodes|_times($|_)|freq")


def canonical(value: str) -> str:
    """"1.0" and "1" are the same answer and must not look like two codes."""
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number)


def boolean_tags(domains: dict[str, set[str]]) -> set[str]:
    """Condition tags that are yes/no questions, judged by their values.

    Naming is not a reliable guide either way: `laz_stunting` holds only 0 and
    1 without saying so, while `malnutrition_whz` holds 1, 2 and 3 and would
    pass any name-based test. So a tag counts as boolean when it declares
    itself one, or when every number it ever carries is 0 or 1.
    """
    out: set[str] = set()
    for tag, values in domains.items():
        numeric = {canonical(v) for v in values if NUMERIC.match(v)}
        if not numeric:
            continue
        if numeric <= {"0", "1"} and (BOOLEAN_TAG.search(tag)
                                      or numeric == {"0", "1"}):
            out.add(tag)
    return out


def answer(value: str) -> bool | None:
    """True, False, or None when the value answers nothing."""
    text = value.strip().lower()
    if DENIAL.search(text):
        return False
    if AFFIRMATIVE.search(text):
        return True
    return None


def reply_to(tag: str, tag_label: str, value: str,
             boolean: bool = False) -> tuple[str, bool] | None:
    """(label, answer) for one questionnaire tag and its value.

    Not every such value is yes or no. A tag named `diabetes` carries "Type 1
    diabetes" on 20 African samples and "Healthy control" on 26, so the value
    is checked for a condition of its own first and only then for an answer.
    Reading it as a plain yes/no question dropped all 46.

    Returns None where the value cannot be read, which includes any bare
    number on a tag that has not declared itself boolean. Those are counted
    as ambiguous rather than guessed at, because the codebook that would
    decode them is not in the archive.
    """
    named = classify_disease(value)
    if named and named not in NON_CONDITIONS:
        return named, True
    if named in NON_CONDITIONS:
        return tag_label, False
    text = value.strip().lower()
    if NUMERIC.match(text):
        if COUNT_TAG.search(tag):
            return tag_label, float(text) > 0
        if boolean:
            return tag_label, canonical(text) == "1"
        return None
    reply = answer(text)
    return (tag_label, reply) if reply is not None else None


def question_tag(tag: str) -> tuple[str, str] | None:
    """(kind, label) for a tag whose name is itself a clinical question."""
    if concept_of(tag) or CONCEPT_EXCLUDE.search(tag):
        return None
    kind = ("symptom or treatment"
            if SYMPTOM_TAG.search(tag) or TREATMENT_TAG.search(tag)
            else "diagnosis")
    for label, pattern in (*DISEASE_PATTERNS, *TAG_ALIASES):
        if label == "healthy or control":
            continue
        if re.search(pattern, tag):
            return kind, label
    # A tag named `symptoms` names no condition but still records one.
    if kind == "symptom or treatment" and SYMPTOM_TAG.search(tag):
        return kind, "unspecified"
    return None


# Labels that describe the absence of a condition. They are real recorded
# values, so they count towards coverage, but a case-control study must not be
# labelled by them.
NON_CONDITIONS = {"healthy or control", "none reported"}

# Methods that read the sample's own record. Everything else reconstructs the
# value from a study description or a paper, which a reuser can only do by
# hand. The split between the two is what the write-up calls the archive tax.
RECORDED_METHODS = {"structured field", "questionnaire tag"}


def first_disease(labels) -> str | None:
    """The most specific of several labels, by DISEASE_PATTERNS order."""
    order = {label: i for i, (label, _) in enumerate(DISEASE_PATTERNS)}
    ranked = sorted(labels, key=lambda l: order.get(l, len(order)))
    return ranked[0] if ranked else None


# Abstracts name diseases they did not study. A cohort paper opens by noting
# that the microbiome is "linked to many increasingly common diseases such as
# obesity, allergy, and inflammatory bowel disease", and a plain keyword match
# turns every infant in it into a case of all three. A disease found in prose
# therefore has to look like the cohort's condition: named near the people
# studied, and not inside a list of examples.
COHORT_RE = re.compile(
    r"patients?|participants?|subjects?|\bcases?\b|controls?|cohort|"
    r"recruited|enrolled|diagnos|(children|adults|women|men|infants|"
    r"individuals)\s+(with|living with|suffering)|undergoing|admitted|"
    r"treated for|presenting with")
BACKGROUND_RE = re.compile(
    r"such as|including|e\.g\.|for example|linked to|implicated in|"
    r"associated with|range of|variety of|diseases like|conditions like|"
    r"risk factor|risk of|likelihood of|protective against|prevention of|"
    r"contributes? to|leads? to|cause of|predispos")

# Some titles name a disease the participants do not have. A survey of who
# attends cervical cancer screening is not a cancer cohort, and its PubMed
# title says "cancer" more prominently than any real cancer study in the
# record. These titles are refused a disease label outright rather than
# falling through to the abstract, which describes the same survey.
NON_COHORT_TITLE = re.compile(
    r"screening (for|uptake|programme|program|coverage)|awareness of|"
    r"knowledge (of|and attitudes)|vaccination against|willingness to")

# How far either side of the disease word to look for those cues.
COHORT_WINDOW = 140
BACKGROUND_LOOKBEHIND = 70


def classify_disease_in_prose(text: str) -> str | None:
    """Disease from free prose, accepted only when it names the cohort."""
    lowered = text.lower()
    for label, pattern in DISEASE_PATTERNS:
        for hit in re.finditer(pattern, lowered):
            before = lowered[max(0, hit.start() - BACKGROUND_LOOKBEHIND):hit.start()]
            if BACKGROUND_RE.search(before):
                continue
            window = lowered[max(0, hit.start() - COHORT_WINDOW):
                             hit.end() + COHORT_WINDOW]
            if COHORT_RE.search(window):
                return label
    return None


SETTING_PATTERNS = (
    ("traditional", r"hunter[- ]?gather|forager|hadza|\bbaka\b|pygmy|pastoralist|"
                    r"nomad|fulani|traditional (lifestyle|community|diet)"),
    ("rural", r"\brural|village|countryside|subsistence|farming communit"),
    ("peri-urban", r"peri[- ]?urban|semi[- ]?urban|township|informal settlement|slum"),
    ("urban", r"\burban|\bcity\b|metropolitan|town centre"),
)


# The endpoint the paper's worked example needs: a graded drug response or
# toxicity outcome recorded alongside the specimen. Searched over sample and
# study text rather than asserted, because "no African cohort does this" is a
# strong claim and should be a measurement.
OUTCOME_RE = re.compile(
    r"toxicit|adverse event|chemotherap|fluoropyrimidine|(^|\W)5-?fu(\W|$)|"
    r"capecitabine|dose reduc|ctcae|drug respons|treatment outcome|"
    r"treatment failure|pharmacokinet|therapeutic respons", re.I)


def classify_setting(text: str) -> str | None:
    lowered = text.lower()
    for label, pattern in SETTING_PATTERNS:
        if re.search(pattern, lowered):
            return label
    return None


# Backfill from study text. Applied only where the sample itself records
# nothing, and tracked separately, because the two are different claims. A
# recorded value is what a reuser gets from the archive; an inferred one is
# what they could reconstruct by reading the study description and the paper.
# The gap between the two is the cost the archive imposes on reuse.
PAEDIATRIC_RE = re.compile(
    r"\b(infant|neonat|newborn|child|children|paediatric|pediatric|toddler|"
    r"under[- ]?five|under[- ]?5|school[- ]?age|adolescen|weaning|breastfed)")
ADULT_RE = re.compile(
    r"\b(adult|elderly|geriatric|pregnan|maternal|mother|men and women|"
    r"women and men|aged \d{2})")
FEMALE_RE = re.compile(r"\b(women|woman|female|mother|maternal|pregnan)")
MALE_RE = re.compile(r"\b(men|man|male|father|paternal)\b")


def classify_study_age(text: str) -> str | None:
    paed = bool(PAEDIATRIC_RE.search(text.lower()))
    adult = bool(ADULT_RE.search(text.lower()))
    if paed and adult:
        return "mixed"
    if paed:
        return "paediatric"
    if adult:
        return "adult"
    return None


def classify_study_sex(text: str) -> str | None:
    lowered = text.lower()
    # "female" is a substring of nothing useful, but "men" is a substring of
    # "women", so the male pattern is word-bounded and checked after.
    female = bool(FEMALE_RE.search(lowered))
    male = bool(MALE_RE.search(lowered))
    if female and male:
        return "mixed"
    if female:
        return "female"
    if male:
        return "male"
    return None


def load_context() -> dict[str, dict[str, str]]:
    """Study accession -> its text, split by how far it can be trusted.

    Titles state what the study is of. Abstracts state that and much else
    besides, so the two are kept apart and matched under different rules.
    """
    path = DATA / "ena_africa_study_context.csv"
    if not path.exists():
        print(f"note: {path.name} missing; run scripts/ena_context.py to "
              "enable backfill from study text")
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            title = " | ".join(filter(None, (row["ena_title"],
                                             row["pubmed_title"])))
            prose = " | ".join(filter(None, (row["ena_description"],
                                             row["abstract"])))
            out[row["study_accession"]] = {
                "title": title, "prose": prose,
                "all": " | ".join(filter(None, (title, prose))),
            }
    return out


# ------------------------------------------------------------------ analysing

def load_attributes() -> tuple[dict[str, dict], Counter]:
    return read_attributes(ATTRS)


def read_attributes(path: Path) -> tuple[dict[str, dict], Counter]:
    """sample -> {study, title, concepts...}, plus raw tag frequencies."""
    samples: dict[str, dict] = {}
    tag_counts: Counter[str] = Counter()
    tag_samples: dict[str, set[str]] = defaultdict(set)
    # Questionnaire answers cannot be decoded until every value a tag ever
    # carries is known, so they are held here and resolved after the pass.
    pending: list[tuple[str, str, str, str, str]] = []
    domains: dict[str, set[str]] = defaultdict(set)
    if not path.exists():
        return samples, Counter()

    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            acc = row["sample_accession"]
            rec = samples.setdefault(acc, {
                "study": row["study_accession"], "title": row["title"],
                "text": [row["title"]], "values": {}, "age_units": "",
                "date": "", "answers": defaultdict(dict),
                "symptoms": defaultdict(dict), "tags": {}, "ambiguous": {},
            })
            tag, value, units = row["tag"], row["value"], row["units"]
            tag_counts[tag] += 1
            tag_samples[tag].add(acc)
            if tag == "collection_date" and not is_null(value):
                rec["date"] = value
            if UNIT_TAGS.match(tag) and not is_null(value):
                rec["age_units"] = value
                continue
            if not is_null(value):
                rec["text"].append(f"{tag} {value}")
            concept = concept_of(tag)
            if not concept:
                question = question_tag(tag)
                if question and not is_null(value):
                    pending.append((acc, tag, question[0], question[1], value))
                    domains[tag].add(value)
                continue
            if is_null(value, concept):
                continue
            rec["tags"].setdefault(concept, tag)
            if concept == "locality":
                place = sublocality(tag, value)
                if place is None:
                    continue
                value = place
            if concept == "age" and not units:
                units = units_from_tag(tag)
            rec["values"].setdefault(concept, (value, units))

    booleans = boolean_tags(domains)
    for acc, tag, kind, tag_label, value in pending:
        rec = samples[acc]
        reply = reply_to(tag, tag_label, value, tag in booleans)
        if reply:
            label, verdict = reply
            bucket = "answers" if kind == "diagnosis" else "symptoms"
            rec[bucket].setdefault(label, {})[tag] = verdict
        else:
            rec["ambiguous"][tag] = value

    for rec in samples.values():
        rec["text"] = " | ".join(rec["text"])
        rec["answers"] = dict(rec["answers"])
        rec["symptoms"] = dict(rec["symptoms"])
    return samples, Counter({t: len(s) for t, s in tag_samples.items()})


def concepts_present(rec: dict) -> set[str]:
    """Concepts this sample records, from named fields or questionnaires."""
    present = set(rec["values"])
    if rec["answers"]:
        present.add("disease")
    if rec["symptoms"]:
        present.add("symptom")
    return present


def coverage_of(records: dict[str, dict]) -> dict[str, float]:
    total = len(records) or 1
    present = [concepts_present(r) for r in records.values()]
    return {c: sum(1 for p in present if c in p) / total
            for c in COVERAGE_CONCEPTS}


def classify(samples: dict[str, dict], titles: dict[str, str],
             context: dict[str, str] | None = None) -> None:
    context = context or {}
    # Study text is classified once per study, not once per sample. With
    # 30,414 samples over 133 studies, doing it per sample runs the same
    # regexes hundreds of times over the same paragraph.
    study_age: dict[str, str | None] = {}
    study_sex: dict[str, str | None] = {}
    study_disease: dict[str, tuple[str | None, str]] = {}
    study_setting: dict[str, str | None] = {}
    for study, parts in context.items():
        study_age[study] = classify_study_age(parts["all"])
        study_sex[study] = classify_study_sex(parts["all"])
        # The title is taken at face value; the abstract has to name the
        # cohort, or every paper's background section donates its diseases.
        # Which of the two spoke is carried forward, because a label from a
        # title is worth more than one dug out of an abstract.
        if NON_COHORT_TITLE.search(parts["title"].lower()):
            study_disease[study] = (None, "none")
        elif classify_disease(parts["title"]):
            study_disease[study] = (classify_disease(parts["title"]),
                                    "study title")
        else:
            study_disease[study] = (classify_disease_in_prose(parts["prose"]),
                                    "study abstract")
        study_setting[study] = classify_setting(parts["all"])

    for acc, rec in samples.items():
        values = rec["values"]
        study = rec["study"]
        study_text = (context.get(study, {}).get("all")
                      or titles.get(study, ""))

        age_value, age_units = values.get("age", ("", ""))
        years = parse_age(age_value, age_units or rec["age_units"])
        rec["age_years"] = years
        rec["age_class"] = age_class(years)
        rec["age_source"] = "recorded" if years is not None else "none"
        rec["age_method"] = "structured field" if years is not None else "none"
        rec["study_age"] = study_age.get(study)
        if years is None and study_age.get(study) in ("paediatric", "adult"):
            rec["age_class"] = study_age[study]
            rec["age_source"] = "inferred"
            rec["age_method"] = "study text"

        rec["sex"] = parse_sex(values.get("sex", ("", ""))[0])
        rec["sex_source"] = "recorded" if rec["sex"] else "none"
        rec["sex_method"] = "structured field" if rec["sex"] else "none"
        rec["study_sex"] = study_sex.get(study)
        if not rec["sex"] and study_sex.get(study) in ("male", "female"):
            rec["sex"] = study_sex[study]
            rec["sex_source"] = "inferred"
            rec["sex_method"] = "study text"

        rec["affirmed"] = [l for l, t in rec["answers"].items()
                           if any(t.values())]
        rec["denied"] = [l for l, t in rec["answers"].items()
                         if not any(t.values())]
        rec["symptoms_affirmed"] = [l for l, t in rec["symptoms"].items()
                                    if any(t.values())]
        rec["field_disease"] = classify_disease(values.get("disease", ("", ""))[0])
        study_label, study_method = study_disease.get(study, (None, "none"))
        rec["study_disease"] = study_label

        # Ordered by how directly the source speaks about this participant.
        # An affirmed questionnaire answer outranks a named field, because a
        # field saying "control" and a questionnaire saying "diagnosed with
        # diabetes" describe the same person and only one of them is a
        # positive statement. Disagreements are logged rather than hidden.
        label, method = None, "none"
        if rec["affirmed"]:
            label, method = first_disease(rec["affirmed"]), "questionnaire tag"
        elif rec["field_disease"]:
            label, method = rec["field_disease"], "structured field"
        elif rec["denied"]:
            # The question was asked and the answer was no. That is recorded
            # clinical status, and counting it as silence is what let the
            # archive look emptier than it is.
            label, method = "none reported", "questionnaire tag"
        elif classify_disease(rec["title"]):
            label, method = classify_disease(rec["title"]), "sample title"
        elif study_label:
            label, method = study_label, study_method
        rec["disease"] = label
        rec["disease_method"] = method
        rec["disease_source"] = (
            "recorded" if method in RECORDED_METHODS
            else ("inferred" if label else "none"))

        rec["setting"] = classify_setting(rec["text"])
        rec["setting_source"] = "recorded" if rec["setting"] else "none"
        rec["setting_method"] = ("sample record" if rec["setting"] else "none")
        if not rec["setting"] and study_setting.get(study):
            rec["setting"] = study_setting[study]
            rec["setting_source"] = "inferred"
            rec["setting_method"] = "study text"

        rec["has_outcome"] = bool(OUTCOME_RE.search(rec["text"])
                                  or OUTCOME_RE.search(study_text))
        rec["has_medication"] = "medication" in values
        rec["has_subject_id"] = "subject" in values
        rec["subject"] = values.get("subject", ("", ""))[0]
        rec["locality"] = values.get("locality", ("", ""))[0]


def disagreements(samples: dict[str, dict]) -> list[dict]:
    """Every place two sources describe the same sample differently.

    Worth logging rather than silently resolving. A study whose paper says
    "inflammatory bowel disease" over samples that each answer "I do not have
    this condition" is not a labelling near-miss; it is the difference between
    a cohort and a sentence in an introduction. This log is what caught
    subset_ibd=True about to invent 16 African IBD samples on records whose own
    ibd field denies the condition, at a point where the aggregate count still
    looked plausible.
    """
    out: list[dict] = []

    def note(acc: str, rec: dict, concept: str, kind: str,
             first: str, second: str, detail: str = "") -> None:
        out.append({"sample_accession": acc, "study_accession": rec["study"],
                    "concept": concept, "kind": kind, "value": first,
                    "competing_value": second, "detail": detail})

    for acc, rec in samples.items():
        for label, answers in rec["answers"].items():
            if len(set(answers.values())) > 1:
                yes = sorted(t for t, v in answers.items() if v)
                no = sorted(t for t, v in answers.items() if not v)
                note(acc, rec, "disease", "questionnaire tags disagree",
                     label, label,
                     f"affirmed by {', '.join(yes)}; denied by {', '.join(no)}")

        if len(rec["affirmed"]) > 1:
            note(acc, rec, "disease", "several conditions affirmed",
                 rec["disease"] or "", ", ".join(sorted(rec["affirmed"])),
                 "most specific label kept")

        if rec["field_disease"] and rec["affirmed"] and \
                rec["field_disease"] not in rec["affirmed"]:
            note(acc, rec, "disease", "field contradicts questionnaire",
                 rec["field_disease"], ", ".join(sorted(rec["affirmed"])),
                 "questionnaire kept")

        # The case that matters most: the study's text names a condition the
        # sample itself denies having.
        if rec["study_disease"] and rec["study_disease"] in rec["denied"]:
            note(acc, rec, "disease", "study text contradicts a denial",
                 "none reported", rec["study_disease"],
                 "denial kept; study text rejected")

        if rec["age_source"] == "recorded" and rec["study_age"] in (
                "paediatric", "adult") and rec["age_class"] != rec["study_age"]:
            note(acc, rec, "age", "field contradicts study text",
                 rec["age_class"], rec["study_age"], "field kept")

        if rec["sex_source"] == "recorded" and rec["study_sex"] in (
                "male", "female") and rec["sex"] != rec["study_sex"]:
            note(acc, rec, "sex", "field contradicts study text",
                 rec["sex"] or "", rec["study_sex"] or "", "field kept")
    return out


def undecodable(samples: dict[str, dict]) -> list[dict]:
    """Condition-named tags this script refuses to read, aggregated by tag.

    These are not silences in the archive; they are values whose codebook is
    not in it. `schisto_infect_intensity` grades an infection, and
    `infectious_transmission` says "high" or "low" about the setting rather
    than the participant. Guessing at either would be worse than reporting
    the refusal, so the refusal is reported.
    """
    per_tag: dict[str, dict] = {}
    for rec in samples.values():
        for tag, value in rec["ambiguous"].items():
            entry = per_tag.setdefault(tag, {
                "tag": tag, "condition": (question_tag(tag) or ("", ""))[1],
                "read_as": (question_tag(tag) or ("", ""))[0],
                "samples": 0, "studies": set(), "values": Counter()})
            entry["samples"] += 1
            entry["studies"].add(rec["study"])
            entry["values"][value] += 1
    rows = []
    for entry in sorted(per_tag.values(), key=lambda e: -e["samples"]):
        rows.append({
            "tag": entry["tag"], "condition": entry["condition"],
            "read_as": entry["read_as"], "samples": entry["samples"],
            "studies": len(entry["studies"]),
            "distinct_values": len(entry["values"]),
            "example_values": "; ".join(
                v for v, _ in entry["values"].most_common(4))[:90],
        })
    return rows


def study_profiles(samples: dict[str, dict]) -> dict[str, dict]:
    studies: dict[str, dict] = {}
    for acc, rec in samples.items():
        study = rec["study"] or "unassigned"
        prof = studies.setdefault(study, {
            "samples": 0, "sexes": Counter(), "ages": Counter(),
            "diseases": Counter(), "settings": Counter(),
            "subjects": set(), "medication": 0, "age_values": [],
            "text_sex": None, "disease_sources": Counter(), "outcome": False,
            "disease_methods": Counter(), "symptoms": Counter(),
            "asked": Counter(), "denied": Counter(),
        })
        prof["samples"] += 1
        # Composition is computed from recorded values only. Study-text
        # inference assigns one label to every sample in the study, so a
        # mother-and-infant cohort described as "women living with HIV" would
        # otherwise be scored as a single-sex, all-adult study.
        if rec["sex"] and rec["sex_source"] == "recorded":
            prof["sexes"][rec["sex"]] += 1
        if rec["age_source"] == "recorded":
            prof["ages"][rec["age_class"]] += 1
        if rec["sex_source"] == "inferred" and rec["sex"]:
            prof["text_sex"] = rec["sex"]
        if rec["disease"]:
            prof["diseases"][rec["disease"]] += 1
            prof["disease_sources"][rec["disease_source"]] += 1
            prof["disease_methods"][rec["disease_method"]] += 1
        for label in rec["answers"]:
            prof["asked"][label] += 1
        for label in rec["denied"]:
            prof["denied"][label] += 1
        for label in rec["symptoms_affirmed"]:
            prof["symptoms"][label] += 1
        prof["outcome"] = prof["outcome"] or rec["has_outcome"]
        if rec["setting"]:
            prof["settings"][rec["setting"]] += 1
        if rec["has_medication"]:
            prof["medication"] += 1
        if rec["age_years"] is not None:
            prof["age_values"].append(rec["age_years"])

    for prof in studies.values():
        known = prof["sexes"]
        prof["sex_known"] = sum(known.values())
        prof["single_sex"] = (len(known) == 1 and prof["sex_known"] >= 5)
        prof["sex_label"] = (next(iter(known)) if prof["single_sex"]
                             else ("mixed" if len(known) > 1 else "unknown"))
        # A strict single-sex test misses the cohorts that matter clinically,
        # such as a maternal study with a handful of male infants. Skew is the
        # more useful measure, and is only defined where sex is recorded.
        prof["female_share"] = (known["female"] / prof["sex_known"]
                                if prof["sex_known"] else None)
        prof["sex_skewed"] = (prof["sex_known"] >= 5
                              and (prof["female_share"] >= 0.9
                                   or prof["female_share"] <= 0.1))
        ages = prof["ages"]
        classified = ages["paediatric"] + ages["adult"]
        if not classified:
            prof["age_label"] = "unknown"
        elif ages["paediatric"] == 0:
            prof["age_label"] = "adult"
        elif ages["adult"] == 0:
            prof["age_label"] = "paediatric"
        else:
            prof["age_label"] = "mixed"
        # A case-control study is labelled by its cases. Taking the most
        # common value instead labelled the only African CRC cohort with
        # shotgun data "healthy or control", because its controls outnumbered
        # its cases, and dropped it out of every disease listing.
        cases = Counter({k: v for k, v in prof["diseases"].items()
                         if k not in NON_CONDITIONS})
        prof["disease_label"] = (
            cases.most_common(1)[0][0] if cases
            else (prof["diseases"].most_common(1)[0][0]
                  if prof["diseases"] else "unrecorded"))
        prof["setting_label"] = (prof["settings"].most_common(1)[0][0]
                                 if prof["settings"] else "unrecorded")
    return studies


def parse_date(value: str) -> date | None:
    """First resolvable date in a collection_date field.

    Submitters write "2015/2018", "2017-07/2017-08", "2014-02-11" and "2016".
    Only the first component is used, which is enough to measure the span
    between a subject's first and last sample.
    """
    found = re.search(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", value)
    if not found:
        return None
    year, month, day = found.group(1), found.group(2), found.group(3)
    try:
        return date(int(year), int(month or 1), int(day or 1))
    except ValueError:
        return None


def longitudinal(samples: dict[str, dict]) -> dict:
    """How much of the record follows the same person over time.

    A cross-sectional archive cannot answer questions about change under
    treatment, however many specimens it holds, so this counts subjects with
    more than one sample rather than samples.
    """
    subjects: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in samples.values():
        if rec["subject"]:
            subjects[(rec["study"], rec["subject"])].append(rec)

    repeat = {k: v for k, v in subjects.items() if len(v) > 1}
    spans: list[int] = []
    for recs in repeat.values():
        dates = sorted(d for d in (parse_date(r["date"]) for r in recs) if d)
        if len(dates) > 1:
            spans.append((dates[-1] - dates[0]).days)

    repeat_studies = {study for study, _ in repeat}
    longitudinal_samples = sum(len(v) for v in repeat.values())
    return {
        "subjects": len(subjects),
        "repeat_subjects": len(repeat),
        "repeat_studies": len(repeat_studies),
        "longitudinal_samples": longitudinal_samples,
        "median_samples_per_repeat_subject": (
            statistics.median(len(v) for v in repeat.values()) if repeat else 0),
        "max_samples_per_subject": (
            max((len(v) for v in subjects.values()), default=0)),
        "spans_measured": len(spans),
        "median_span_days": statistics.median(spans) if spans else 0,
        "spans_over_year": sum(1 for s in spans if s >= 365),
    }


def study_facts() -> dict[str, dict[str, str]]:
    """Per-study country, platform, release date and publication link."""
    facts: dict[str, dict[str, str]] = {}
    path = DATA / "ena_africa_studies.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                facts[row["study_accession"]] = dict(row)
    context = DATA / "ena_africa_study_context.csv"
    if context.exists():
        with context.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                facts.setdefault(row["study_accession"], {})["pmid"] = row["pmid"]
    return facts


def load_survey() -> dict:
    """Headline counts from scripts/ena_survey.py, for the summary section."""
    path = DATA / "ena_summary.json"
    if not path.exists():
        return {}
    with path.open() as handle:
        return json.load(handle)


def study_titles() -> dict[str, str]:
    path = DATA / "ena_africa_studies.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {r["study_accession"]: r["study_title"]
                for r in csv.DictReader(handle)}


# ------------------------------------------------------------------ reporting

def strata_disease_count(samples: dict[str, dict], label: str) -> int:
    return sum(1 for r in samples.values() if r["disease"] == label)


def write_outputs(samples: dict[str, dict], studies: dict[str, dict],
                  tags: Counter) -> dict:
    with open(DATA / "ena_africa_sample_meta.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["sample_accession", "study_accession", "age_years",
                    "age_class", "sex", "disease", "setting", "locality",
                    "has_medication", "has_subject_id"])
        for acc, rec in sorted(samples.items()):
            w.writerow([acc, rec["study"],
                        "" if rec["age_years"] is None else f"{rec['age_years']:.2f}",
                        rec["age_class"], rec["sex"] or "", rec["disease"] or "",
                        rec["setting"] or "", rec["locality"][:60],
                        int(rec["has_medication"]), int(rec["has_subject_id"])])

    titles = study_titles()
    with open(DATA / "ena_africa_study_profile.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["study_accession", "samples", "disease", "disease_source",
                    "age", "sex", "setting", "subjects", "repeat_sampling",
                    "medication_samples", "drug_outcome_mentioned", "title"])
        for study, prof in sorted(studies.items(),
                                  key=lambda kv: -kv[1]["samples"]):
            members = [r for r in samples.values() if r["study"] == study]
            sources = Counter(r["disease_source"] for r in members
                              if r["disease"])
            subjects = Counter(r["subject"] for r in members if r["subject"])
            w.writerow([
                study, prof["samples"], prof["disease_label"],
                sources.most_common(1)[0][0] if sources else "none",
                prof["age_label"], prof["sex_label"], prof["setting_label"],
                len(subjects),
                "yes" if any(v > 1 for v in subjects.values()) else "no",
                prof["medication"],
                "yes" if any(r["has_outcome"] for r in members) else "no",
                titles.get(study, "")[:160],
            ])

    with open(DATA / "ena_attribute_coverage.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["tag", "concept", "read_as", "condition", "samples",
                    "share_of_samples"])
        total = len(samples) or 1
        for tag, n in tags.most_common():
            concept = concept_of(tag)
            question = question_tag(tag) if not concept else None
            w.writerow([tag, concept or "",
                        "named field" if concept else
                        (question[0] if question else "ignored"),
                        question[1] if question else "",
                        n, f"{n / total:.4f}"])

    # Which route supplied each label, per sample. Coverage alone cannot
    # distinguish a value a machine can read from one recovered by hand.
    with open(DATA / "ena_label_methods.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["stratum", "method", "records_value", "samples", "share"])
        total = len(samples) or 1
        for field in ("age", "sex", "disease", "setting"):
            counts = Counter(r[f"{field}_method"] for r in samples.values())
            for method, n in counts.most_common():
                w.writerow([field, method,
                            "yes" if method in RECORDED_METHODS else
                            ("no" if method != "none" else ""),
                            n, f"{n / total:.4f}"])

    conflicts = disagreements(samples)
    with open(DATA / "ena_label_conflicts.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=[
            "sample_accession", "study_accession", "concept", "kind",
            "value", "competing_value", "detail"])
        w.writeheader()
        w.writerows(sorted(conflicts, key=lambda c: (c["kind"], c["study_accession"])))

    refused = undecodable(samples)
    with open(DATA / "ena_undecodable_tags.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=[
            "tag", "condition", "read_as", "samples", "studies",
            "distinct_values", "example_values"])
        w.writeheader()
        w.writerows(refused)

    facts = study_facts()
    total = len(samples)
    strata = {
        "samples": total,
        "studies": len(studies),
        "age": Counter(r["age_class"] for r in samples.values()),
        "sex": Counter(r["sex"] or "unknown" for r in samples.values()),
        "disease": Counter(r["disease"] or "unrecorded" for r in samples.values()),
        "setting": Counter(r["setting"] or "unrecorded" for r in samples.values()),
        # The same four strata counting only what the sample record itself
        # states, which is what a reuser gets without reading 133 papers.
        "age_recorded": Counter(
            r["age_class"] if r["age_source"] == "recorded" else "unknown"
            for r in samples.values()),
        "sex_recorded": Counter(
            r["sex"] if r["sex_source"] == "recorded" else "unknown"
            for r in samples.values()),
        "disease_recorded": Counter(
            r["disease"] if r["disease_source"] == "recorded" else "unrecorded"
            for r in samples.values()),
        "setting_recorded": Counter(
            r["setting"] if r["setting_source"] == "recorded" else "unrecorded"
            for r in samples.values()),
        "study_age": Counter(p["age_label"] for p in studies.values()),
        "study_sex": Counter(p["sex_label"] for p in studies.values()),
        "study_disease": Counter(p["disease_label"] for p in studies.values()),
        "study_setting": Counter(p["setting_label"] for p in studies.values()),
        "single_sex_studies": sum(1 for p in studies.values() if p["single_sex"]),
        "sex_skewed_studies": sum(1 for p in studies.values() if p["sex_skewed"]),
        "text_single_sex_studies": sum(1 for p in studies.values()
                                       if p["text_sex"] in ("male", "female")),
        "studies_with_sex": sum(1 for p in studies.values() if p["sex_known"] >= 5),
        "studies_no_sex": sum(1 for p in studies.values() if p["sex_known"] == 0),
        "studies_no_age": sum(1 for p in studies.values()
                              if p["age_label"] == "unknown"),
        "studies_no_setting": sum(1 for p in studies.values()
                                  if p["setting_label"] == "unrecorded"),
        "studies_no_disease": sum(1 for p in studies.values()
                                  if p["disease_label"] == "unrecorded"),
        "studies_with_medication": sum(1 for p in studies.values()
                                       if p["medication"] > 0),
        "medication_samples": sum(1 for r in samples.values() if r["has_medication"]),
        "outcome_studies": len({r["study"] for r in samples.values()
                                if r["has_outcome"]}),
        "ibd_samples": strata_disease_count(samples, "inflammatory bowel disease"),
        "cancer_samples": strata_disease_count(samples, "cancer"),
        "diabetes_samples": strata_disease_count(samples, "diabetes"),
        "hiv_samples": strata_disease_count(samples, "HIV"),
        "deep_studies": {
            label: sum(
                1 for acc, p in studies.items()
                if p["disease_label"] == label
                and int(facts.get(acc, {}).get("runs_shotgun") or 0) > 0)
            for label in ("cancer", "diabetes", "HIV",
                          "inflammatory bowel disease")
        },
        "subject_id_samples": sum(1 for r in samples.values() if r["has_subject_id"]),
        "coverage": coverage_of(samples),
        "symptom": Counter(l for r in samples.values()
                           for l in r["symptoms_affirmed"]),
        "symptom_samples": sum(1 for r in samples.values() if r["symptoms"]),
        # The questionnaire route, reported separately because it is the one
        # this script originally missed. "asked" counts samples where a tag
        # named the condition and the value answered the question either way.
        "questionnaire": {
            "disease_samples": sum(1 for r in samples.values() if r["answers"]),
            "affirmed_samples": sum(1 for r in samples.values() if r["affirmed"]),
            "denied_only_samples": sum(1 for r in samples.values()
                                       if r["denied"] and not r["affirmed"]),
            "asked": Counter(l for r in samples.values() for l in r["answers"]),
            "affirmed": Counter(l for r in samples.values() for l in r["affirmed"]),
            "denied": Counter(l for r in samples.values() for l in r["denied"]),
        },
        "methods": {
            field: Counter(r[f"{field}_method"] for r in samples.values())
            for field in ("age", "sex", "disease", "setting")
        },
        "conflicts": {
            "total": len(conflicts),
            "samples": len({c["sample_accession"] for c in conflicts}),
            "studies": len({c["study_accession"] for c in conflicts}),
            "by_kind": Counter(c["kind"] for c in conflicts),
        },
        "undecodable": {
            "tags": len(refused),
            "samples": sum(1 for r in samples.values() if r["ambiguous"]),
            "studies": len({r["study"] for r in samples.values()
                            if r["ambiguous"]}),
        },
        # Recorded in the sample record, versus recoverable only by reading
        # the study description and the paper. The difference is what the
        # archive costs a reuser who cannot phone the authors.
        "recorded": {
            field: sum(1 for r in samples.values()
                       if r[f"{field}_source"] == "recorded") / total
            for field in ("age", "sex", "disease", "setting")
        },
        "inferred": {
            field: sum(1 for r in samples.values()
                       if r[f"{field}_source"] == "inferred") / total
            for field in ("age", "sex", "disease", "setting")
        },
    }
    with open(DATA / "ena_africa_strata.json", "w") as handle:
        json.dump(strata, handle, indent=2, default=dict)
    return strata


SMALL_NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven",
                 "eight", "nine", "ten")


def spell(n: int) -> str:
    """Words for small numbers, so a sentence never opens with a digit."""
    return SMALL_NUMBERS[n] if 0 <= n < len(SMALL_NUMBERS) else f"{n:,}"


# Concept keys double as table headings, where "bmi" is fine, and as prose,
# where a lowercase acronym in a list of plain words is not.
CONCEPT_PROSE = {"bmi": "body mass index", "subject": "subject identifier",
                 "locality": "locality below the country level"}


def join_words(items) -> str:
    items = [CONCEPT_PROSE.get(i, i) for i in items]
    if len(items) < 2:
        return items[0] if items else "nothing"
    return f"{', '.join(items[:-1])} and {items[-1]}"


def control(strata: dict, label: str) -> str:
    """Evidence that a zero is real and not a hole in the search.

    An absence only means something if the same code would have found the
    condition had it been there, so the comparison draw doubles as a positive
    control: it is read by the identical classifier over the identical fields.
    """
    base = strata.get("baseline")
    if not base or "disease_labels" not in base:
        return ""
    found = Counter(base["disease_labels"])[label]
    if not found:
        return (" No comparison draw evidence either way: the condition is "
                "absent from the non-African sample too, so this run cannot "
                "show that the search would have found it.")
    studies = base.get("disease_studies", {}).get(label, 0)
    return (f" The identical search over a random {base['samples']:,}-sample "
            f"non-African draw finds it on {found} samples in {studies} "
            "studies, stated in the same fields this script reads. So the "
            "vocabulary exists in this archive and the classifier picks it "
            "up. The absence is in the data, not in the search.")


def read_absence(label: str) -> str:
    """Corroborate an absence with the other labelling method, if it exists.

    A zero found by pattern-matching is only as good as the patterns. The same
    zero reached by reading every abstract is a different kind of evidence, so
    it is worth one clause here.
    """
    reading = load_reading_pass()
    if not reading:
        return ""
    if label == "inflammatory bowel disease" and not reading["ibd"]:
        return (f", and reading all {reading['studies']} abstracts finds no "
                "cohort with it either")
    return ""


def condition_listing(strata: dict, studies: dict[str, dict],
                      facts: dict[str, dict[str, str]],
                      titles: dict[str, str]) -> str:
    """Name every study covering the conditions the paper turns on.

    The aggregate counts elsewhere are heuristic. IBD, cancer, diabetes and
    HIV carry the clinical argument, so the studies behind them are listed
    individually and can be checked one by one against the archive.
    """
    w = lambda s: textwrap.fill(" ".join(s.split()), width=80,
                                break_on_hyphens=False)
    out: list[str] = []

    for label in ("inflammatory bowel disease", "cancer", "diabetes", "HIV"):
        hits = sorted(((acc, p) for acc, p in studies.items()
                       if p["disease_label"] == label),
                      key=lambda kv: -kv[1]["diseases"][label])
        # Headings the paper can quote. The archive's diabetes label does not
        # separate type 1 from type 2 in sample fields, so the listing uses
        # the classifier's word rather than claiming a T2D count it cannot
        # support. HIV is kept as the acronym the rest of the document uses.
        heading = {"inflammatory bowel disease": "Inflammatory bowel disease",
                   "cancer": "Cancer",
                   "diabetes": "Diabetes",
                   "HIV": "HIV"}[label]
        q = strata["questionnaire"]
        asked = Counter(q["asked"])[label]
        affirmed = Counter(q["affirmed"])[label]
        if not hits:
            # Absence is a strong claim, so state what was searched and what
            # was found rather than asserting a zero. The condition is named
            # in the archive; every African sample that names it denies it.
            out.append(w(
                f"**{heading}: no African cohort, and "
                f"{spell(affirmed) if affirmed < 11 else affirmed} samples "
                f"affirming it out of {asked} asked.** Searching every tag "
                "name, value and sample title across all "
                f"{strata['samples']:,} African samples returns the condition "
                f"only as a question: {asked} samples carry a tag named for "
                "it, and every one answers in the negative. No African study "
                "title, description or linked abstract mentions it at all"
                f"{read_absence(label)}.{control(strata, label)}"))
            continue

        cases = sum(p["diseases"][label] for _, p in hits)
        deep = sum(1 for acc, _ in hits
                   if int(facts.get(acc, {}).get("runs_shotgun") or 0) > 0)
        note = ""
        if label == "diabetes":
            note = (" The archive's fields almost never write type 1 or "
                    "type 2, so this is diabetes as labelled, not a verified "
                    "T2D count.")
        elif label == "HIV":
            note = (" Case counts follow the production labels: where only "
                    "the study text spoke, every sample in the accession is "
                    "counted, including matched controls and HIV-exposed "
                    "uninfected infants.")
        if deep == 0:
            depth = ("None of them sequenced deeply enough to resolve a gene "
                     "rather than a genus.")
        else:
            depth = (f"{spell(deep).capitalize()} of them sequenced deeply "
                     "enough to resolve a gene rather than a genus.")
        out.append(w(
            f"**{heading}: {len(hits)} studies, {cases:,} cases.** "
            f"{depth}{note}"))
        header = (
            "| Study | Cases | Samples | Country | 16S | Shotgun | Released | "
            "Label | Title |\n"
            "| --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |")
        rows = []
        for acc, prof in hits:
            f = facts.get(acc, {})
            sources = prof.get("disease_sources", Counter())
            source = sources.most_common(1)[0][0] if sources else "recorded"
            pmid = f.get("pmid") or ""
            title = (titles.get(acc) or f.get("study_title") or "")[:54]
            if pmid:
                title = f"[{title}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
            rows.append(
                f"| `{acc}` | {prof['diseases'][label]:,} | "
                f"{prof['samples']:,} | {f.get('countries', '?')} | "
                f"{f.get('runs_16S', '0')} | {f.get('runs_shotgun', '0')} | "
                f"{(f.get('first_public') or '?')[:7]} | {source} | {title} |")
        out.append("\n".join([header, *rows]))

    outcome = sorted(((acc, p) for acc, p in studies.items()
                      if p.get("outcome")), key=lambda kv: -kv[1]["samples"])
    if outcome:
        named = ", ".join(f"`{acc}`" for acc, _ in outcome)
        # This is the count the reading method most disagrees with, so it is
        # given here rather than left for the reader to find further down.
        reading, exposures = load_reading_pass(), load_exposures()
        second = ""
        if reading and exposures:
            second = (
                f" Reading the abstracts instead finds {reading['treatment']} "
                "studies relating a drug to an outcome, almost all of them "
                "antiretroviral therapy, vaccines or mass drug administration, "
                f"and {exposures['drug_studies']['any']} of those record the "
                "medication in a sample field.")
        out.append(w(
            f"**Studies mentioning any drug response or toxicity endpoint, by "
            f"pattern: {len(outcome)}.** {named}. None pairs a graded toxicity "
            f"outcome with a stool metagenome.{second} The closest is a "
            "paediatric acute myeloid leukaemia cohort followed through "
            "chemotherapy, which is the right design at the wrong scale and "
            "the wrong assay: 16S only, and children rather than the treated "
            "adults the fluoropyrimidine example concerns."))
    return "\n\n".join(out)


def load_reading_pass() -> dict:
    """What the other labelling method concluded, if it has been run.

    This script labels by pattern; ``compare_labels.py`` labels by reading the
    paper behind each study. The summary has to speak for both, but it must not
    require the second to exist, or the scripts would stop being runnable in
    any order and a fresh clone would fail on its first command.
    """
    path = DATA / "ena_agent_labels.json"
    if not path.exists():
        return {}
    labels = json.loads(path.read_text())["labels"]
    if not labels:
        return {}
    blank = {"unknown", "unrecorded", ""}
    out = {
        "studies": len(labels),
        "treatment": sum(1 for r in labels if r["treatment"] == "yes"),
        "cancer": spell(sum(1 for r in labels if r["disease"] == "cancer")),
        "ibd": sum(1 for r in labels
                   if r["disease"] == "inflammatory bowel disease"),
        "disease_known": sum(1 for r in labels if r["disease"] not in blank),
    }
    # What neither method could establish is the number worth quoting: one
    # method's blank may be the other's answer, and the pair is the floor.
    path = DATA / "ena_label_agreement.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for concept in ("setting", "sex", "disease"):
            out[f"{concept}_neither"] = sum(
                1 for r in rows if r[f"{concept}_verdict"] == "neither")
    return out


def load_exposures() -> dict:
    """What the recorded drugs and diets actually were, if that has been run."""
    path = DATA / "ena_exposures.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_literature() -> dict:
    """Structured literature search layer, if that has been merged."""
    path = DATA / "ena_literature.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def write_summary(strata: dict) -> str:
    """The whole briefing in one screen, spliced near the top of the file."""
    s = load_survey()
    g = s.get("growth", {})
    w = lambda s_: textwrap.fill(" ".join(s_.split()), width=80,
                                 break_on_hyphens=False)
    cov, base = strata["coverage"], strata.get("baseline")
    rec_age = strata["age_recorded"]
    lon = strata["longitudinal"]
    n = strata["studies"]
    cancer_studies = Counter(strata["study_disease"])["cancer"]

    reading = load_reading_pass()
    exposures = load_exposures()
    literature = load_literature()

    scripts = (
        "`ena_survey.py` counts specimens, `ena_metadata.py` reads the sample "
        "XML to ask whether they are usable, `compare_labels.py` reads the "
        "paper behind each study and labels it a second time, "
        "`ena_ablation.py` measures what each labelling route achieves on its "
        "own, `ena_exposures.py` reads what the recorded drug and diet "
        "actually were"
        + (", `ena_literature.py` merges the structured literature search "
           "with the ENA audit" if literature else "")
        + ", and `ena_provenance.py` records the hashes needed to reproduce "
        "all of it."
    )
    parts = [SUMMARY_START, "## Summary", w(
        "Everything below is measured from the public archive rather than "
        "cited. The scripts that produce this document each regenerate their "
        "own section, so no number here can drift from the data it came from: "
        + scripts)]

    if reading:
        parts.append(w(
            "**Two labelling methods, kept apart on purpose.** The first is "
            "mechanical: regular expressions over submitter attributes, "
            "sample titles and study text. It is what any reuser scraping the "
            "archive gets, so it measures the archive as it is. The second is "
            f"a reading pass over the {reading['studies']} African studies, "
            "judging each cohort from its abstract, and it measures what "
            "careful curation could recover. Neither is ground truth. Where "
            "they differ the method is named, and the study-by-study "
            "comparison is in `data/ena_label_agreement.csv`. Both methods "
            "decompose further: every individual route, from a named XML field "
            "to a keyword match against one text source, is measured on its "
            "own below, so no figure in this document rests on a method that "
            "has not been reported separately."))

    if s:
        parts.append(
            "| | |\n| --- | ---: |\n"
            f"| African samples, studies | {s.get('africa_samples', 0):,} in "
            f"{s.get('africa_studies', 0)} studies |\n"
            f"| Africa's share of located runs | "
            f"{s.get('africa_share_of_known_runs', 0):.1%} |\n"
            f"| African countries with no data | "
            f"{s.get('african_countries_absent', 0)} of "
            f"{s.get('african_countries_total', 0)} |\n"
            f"| Age recorded / sex recorded | {cov['age']:.0%} / "
            f"{cov['sex']:.0%} of samples |\n"
            f"| Disease recorded / medication recorded | "
            f"{cov['disease']:.0%} / {cov['medication']:.0%} of samples |")

    if g:
        parts.append(w(
            f"**It is growing, but not catching up.** African releases rose "
            f"{g['africa_growth']:.1f}-fold between {g['earlier_window']} and "
            f"{g['recent_window']}, against {g['world_growth']:.1f}-fold for "
            "the geo-tagged archive as a whole. Because Africa starts from "
            "roughly one fortieth of the base, the absolute gap still widened "
            f"from {g['gap_earlier']:,} samples to {g['gap_recent']:,}. The "
            "share trend itself is not robust and should not be quoted alone: "
            f"of {g['share_windows_total']} plausible window splits, "
            f"{g['share_windows_rising']} show the share rising and "
            f"{g['share_windows_total'] - g['share_windows_rising']} show it "
            "falling, because a single large cohort moves an African year by "
            "a factor of five. Two trends are unambiguous and both are "
            "encouraging: the largest study of the year fell from a median "
            f"{g['concentration_early']:.0%} of Africa's samples through 2019 "
            f"to {g['concentration_late']:.0%} in {g['recent_window']}, and "
            f"shotgun reached {g['shotgun_share_last_year']:.0%} of African "
            f"samples released in {g['year_last_complete']}. More groups are "
            "contributing, and they are sequencing deeply."))

    if base:
        better = sum(1 for c, v in cov.items() if v > base["coverage"][c])
        worse = sorted((c for c, v in cov.items() if v <= base["coverage"][c]),
                       key=lambda c: cov[c] - base["coverage"][c])
        parts.append(w(
            f"**African metadata is not worse than the field's.** Against a "
            f"random {base['samples']:,}-sample draw from the "
            f"{base['studies']:,} non-African studies in the same archive, "
            "which is the whole rest of the world and not only the United "
            f"States, African samples are better documented on {better} of "
            f"{len(cov)} concepts: age {cov['age']:.0%} against "
            f"{base['coverage']['age']:.0%}, sex {cov['sex']:.0%} against "
            f"{base['coverage']['sex']:.0%}, medication "
            f"{cov['medication']:.0%} against "
            f"{base['coverage']['medication']:.0%}. They are worse on "
            f"{join_words(worse)}. The metadata "
            "problem is field-wide, so an argument that leans on African data "
            "being badly annotated is really an argument against the whole "
            "archive. Africa's specific deficit is volume, not discipline."))

    setting_after = (f" from their sample fields and {reading['setting_neither']} "
                     "of them none from either method"
                     if reading.get("setting_neither") else "")
    parts.append(w(
        f"**The participants are not the ones clinical AI is built for.** "
        f"Among samples whose age is recorded, {rec_age['paediatric']:,} are "
        f"under 18 against {rec_age['adult']:,} adults. Sex is balanced where "
        f"it is recorded, but {strata['studies_no_sex']} of {n} studies record "
        f"none, and {strata['studies_no_setting']} of {n} give no usable "
        f"signal of urban or rural setting{setting_after}. "
        f"Repeat sampling, without which change under treatment cannot be "
        f"observed, exists in {lon['repeat_studies']} of {n} studies."))

    q = strata["questionnaire"]
    ibd = "inflammatory bowel disease"
    ibd_base = Counter(base["disease_labels"])[ibd] if base else 0
    # An absence found twice by two unlike methods is a much stronger claim
    # than an absence found once, so the reading pass is cited here even
    # though it agrees.
    both = ("and neither labelling method finds one" if reading
            else "and the sample records do not have one")
    read_ibd = (", and no African abstract describes an IBD cohort"
                if reading else "")
    cancer = (f"Cancer appears in {spell(cancer_studies)} studies, the same "
              "ones under either method, "
              if reading and reading["cancer"] == spell(cancer_studies)
              else f"Cancer appears in {spell(cancer_studies)} studies, ")
    deep = strata.get("deep_studies", {})
    diabetes_n = Counter(strata["study_disease"])["diabetes"]
    hiv_n = Counter(strata["study_disease"])["HIV"]
    diabetes_depth = ("none of them shotgun" if not deep.get("diabetes")
                      else f"{spell(deep['diabetes'])} of them shotgun")
    hiv_depth = ("none with shotgun depth" if not deep.get("HIV")
                 else f"{spell(deep['HIV'])} with shotgun depth")
    parts.append(w(
        "**No African cohort supports the paper's worked example.** Disease "
        "coverage clusters on the infectious and nutritional burden: HIV, "
        f"diarrhoeal disease, malnutrition, malaria, tuberculosis. "
        f"Inflammatory bowel disease appears in no study at all, {both}: "
        f"{Counter(q['asked'])[ibd]} samples carry a tag named for it and "
        f"every one denies it, the same search over the comparison draw "
        f"returns {ibd_base} samples with it, more than any other condition"
        f"{read_ibd}. {cancer}of which {spell(deep.get('cancer', 1))} sequenced "
        "deeply enough to resolve a gene. Diabetes appears in "
        f"{spell(diabetes_n)} studies "
        f"({strata['diabetes_samples']:,} cases), {diabetes_depth}. "
        f"HIV appears in {hiv_n} studies ({strata['hiv_samples']:,} cases), "
        f"{hiv_depth}."))

    if reading and exposures:
        drug = exposures.get("drug_studies", {})
        absent = [k for k, found in exposures.get("wanted", {}).items()
                  if not found]
        parts.append(w(
            "**Drug exposure is where the two methods diverge most, and "
            "neither outcome is reassuring.** The patterns find "
            f"{spell(strata['outcome_studies'])} studies mentioning a drug "
            f"response or toxicity endpoint. Reading the abstracts finds "
            f"{reading['treatment']}, because the pattern vocabulary was "
            "built from oncology language while these cohorts are vaccine "
            "trials, antiretroviral therapy and mass drug administration. "
            "That is the encouraging half, and it stops there: only "
            f"{drug.get('any', 0)} of those {drug.get('studies', 0)} record a "
            "medication in their sample fields at all, "
            f"{exposures['written_samples']} samples in the whole African "
            "record have a drug written into a value rather than ticked in a "
            "checkbox, and the drug classes with the best-known microbiome "
            f"interactions are absent outright: {', '.join(absent)}. Diet is "
            "the same failure mode: "
            f"{exposures['diet'].get('affirmed', 0):,} samples state what was "
            "eaten, the scientifically valuable contrasts (subsistence type, "
            "fibre, legume trial arms) are a few dozen samples each, and the "
            "largest African diet trial does not record which arm a child was "
            "in. The cohorts exist. The exposure is not in the archive, so no "
            "one who did not run them can use them."))
    else:
        parts.append(w(
            f"{spell(strata['outcome_studies']).capitalize()} studies mention "
            "a drug response or toxicity endpoint of any kind, and none pairs "
            "a graded toxicity outcome with a stool metagenome."))

    recoverable = ""
    if reading:
        recoverable = (
            " Reading the paper behind each study raises disease coverage to "
            f"{reading['disease_known']} of {reading['studies']} studies, "
            "which is the ceiling: almost every cohort's condition is stated "
            "in prose somewhere.")
    parts.append(w(
        "**Most of what is missing was written down somewhere else.** Disease "
        f"is stated on {strata['recorded']['disease']:.1%} of sample records "
        f"and recoverable from study text for a further "
        f"{strata['inferred']['disease']:.1%}.{recoverable} The information "
        "largely exists; it is not in a field a machine can read. That is a "
        "cheaper problem to fix than generating new cohorts, and it is the "
        "one place where the archive could be improved without collecting a "
        "single additional specimen."))

    if literature:
        parts.append(w(
            "**A structured literature search finds papers the archive has not "
            "yet absorbed, and the reverse pass recovers papers for unresolved "
            "ENA studies.** Starting from Europe PMC/PubMed rather than from "
            f"geo-tagged runs, the checkpoint retrieves "
            f"{literature['literature_candidates']:,} indexed records, of "
            f"which {literature['potential_human']:,} look like human studies "
            f"and {literature['hiv_candidates']} carry an HIV signal; "
            f"{literature['potential_human_without_ena_link']:,} of those "
            "human candidates and "
            f"{literature['hiv_without_ena_link']} of the HIV ones have no "
            "link yet to the ENA audit. Of the same 133 African ENA studies, "
            f"the checkpoint left {literature['checkpoint_unresolved']} "
            "unresolved; crossing them with the PubMed search proposes "
            f"{literature['unresolved_via_lit_search']} links, the abstract "
            f"linker proposes {literature['unresolved_via_linker']} more, and "
            f"{literature['unresolved_still']} remain without a recoverable "
            "paper. Clinical-AI readiness grading of that intersection remains "
            "pending."))

    parts.append(SUMMARY_END)
    return "\n\n".join(parts)


def write_markdown(strata: dict, studies: dict[str, dict],
                   titles: dict[str, str]) -> None:
    """Splice the strata section into ENA_FINDINGS.md.

    One briefing, several scripts. ``ena_survey.py`` owns the specimen counts
    and ``ena_metadata.py`` owns this section, so each number stays generated
    by the code that computed it while the reader gets a single document.

    Every label here comes from the pattern method. The reading method has its
    own section further down; it is only cited here where a number would
    otherwise read as a ceiling rather than as one method's result.
    """
    total = strata["samples"]
    n = strata["studies"]
    reading = load_reading_pass()
    w = lambda s: textwrap.fill(" ".join(s.split()), width=80,
                                break_on_hyphens=False)
    pc = lambda x, d=None: f"{x / (d or total):.1%}"

    def rows(counter, denom: int, limit: int = 99) -> str:
        return "\n".join(f"| {k} | {v:,} | {v / denom:.1%} |"
                         for k, v in Counter(counter).most_common(limit))

    # Progressive coverage tables are owned by ena_ablation.py and nested
    # inside this section. Carrying the previous fill across means regenerating
    # strata does not blank them until ablation has had a chance to rewrite.
    previous = (REPO / "ENA_FINDINGS.md").read_text() \
        if (REPO / "ENA_FINDINGS.md").exists() else ""

    def stage_block(stratum: str) -> str:
        start = f"<!-- begin: stages {stratum} -->"
        end = f"<!-- end: stages {stratum} -->"
        if start in previous and end in previous:
            return previous[previous.index(start):previous.index(end) + len(end)]
        return (f"{start}\n\n"
                f"*Progressive coverage for {stratum} appears after "
                "`scripts/ena_ablation.py` runs.*\n\n"
                f"{end}")

    def stages_overview_block() -> str:
        start, end = ("<!-- begin: stages overview -->",
                      "<!-- end: stages overview -->")
        if start in previous and end in previous:
            return previous[previous.index(start):previous.index(end) + len(end)]
        return (f"{start}\n\n"
                "*How the labelled share changes with effort appears after "
                "`scripts/ena_ablation.py` runs.*\n\n"
                f"{end}")

    outcome_read = (f", {reading['treatment']} once the abstracts are read"
                    if reading else "")
    disease_read = (f", though reading each study's paper leaves only "
                    f"{reading['disease_neither']} of {n} with none"
                    if reading.get("disease_neither") else "")
    setting_read = ""
    if reading.get("setting_neither"):
        setting_read = (
            " Judging each cohort from its paper rather than by keyword "
            f"rescues some of them, but {reading['setting_neither']} of {n} "
            "studies end up with no setting under either method.")

    base = strata.get("baseline")
    if base:
        coverage_head = "| Concept | Africa | Rest of world | "
        coverage_sep = "| --- | ---: | ---: |"
        coverage_rows = "\n".join(
            f"| {c} | {s:.1%} | {base['coverage'][c]:.1%} |"
            for c, s in sorted(strata["coverage"].items(), key=lambda kv: -kv[1]))
        coverage_head = "| Concept | Africa | Rest of world |"
    else:
        coverage_head = "| Concept | Africa |"
        coverage_sep = "| --- | ---: |"
        coverage_rows = "\n".join(
            f"| {c} | {s:.1%} |" for c, s in
            sorted(strata["coverage"].items(), key=lambda kv: -kv[1]))

    provenance = "\n".join(
        f"| {f} | {strata['recorded'][f]:.1%} | {strata['inferred'][f]:.1%} | "
        f"{strata['recorded'][f] + strata['inferred'][f]:.1%} |"
        for f in ("age", "sex", "disease", "setting"))

    disease_studies = "\n".join(
        f"| {k} | {v} |" for k, v in Counter(strata["study_disease"]).most_common())

    biggest = sorted(studies.items(), key=lambda kv: -kv[1]["samples"])[:12]
    study_rows = "\n".join(
        f"| `{k}` | {p['samples']:,} | {p['age_label']} | {p['sex_label']} | "
        f"{p['setting_label']} | {p['disease_label']} | {titles.get(k, '')[:46]} |"
        for k, p in biggest)

    rec_age, age = strata["age_recorded"], strata["age"]
    known_rec = rec_age["paediatric"] + rec_age["adult"]
    lon = strata["longitudinal"]
    conditions = condition_listing(strata, studies, study_facts(), titles)
    facts = study_facts()

    def deep_for(label: str) -> int:
        return sum(
            1 for acc, p in studies.items()
            if p["disease_label"] == label
            and int(facts.get(acc, {}).get("runs_shotgun") or 0) > 0)

    diabetes_studies = Counter(strata["study_disease"])["diabetes"]
    hiv_studies = Counter(strata["study_disease"])["HIV"]
    cancer_studies_n = Counter(strata["study_disease"])["cancer"]
    deep_cancer = deep_for("cancer")
    deep_diabetes = deep_for("diabetes")
    deep_hiv = deep_for("HIV")

    q = strata["questionnaire"]
    methods_table = "\n".join([
        "| Stratum | Route | On the sample record | Samples | Share |",
        "| --- | --- | --- | ---: | ---: |",
        *(f"| {field} | {method} | "
          f"{'yes' if method in RECORDED_METHODS else 'no'} | {count:,} | "
          f"{pc(count)} |"
          for field in ("age", "sex", "disease", "setting")
          for method, count in Counter(strata["methods"][field]).most_common()
          if method != "none")])

    asked = Counter(q["asked"])
    asked_rows = "\n".join(
        f"| {label} | {n:,} | {Counter(q['affirmed'])[label]:,} | "
        f"{Counter(q['denied'])[label]:,} |"
        for label, n in asked.most_common())

    conflict_rows = "\n".join([
        "| Disagreement | Cases |", "| --- | ---: |",
        *(f"| {kind} | {n:,} |" for kind, n
          in Counter(strata["conflicts"]["by_kind"]).most_common())])

    if base:
        better = [c for c, s in strata["coverage"].items()
                  if s > base["coverage"][c]]
        comparison = w(
            f"African samples are better documented than the rest of the "
            f"archive on {len(better)} of {len(strata['coverage'])} concepts, "
            f"including age ({strata['coverage']['age']:.0%} against "
            f"{base['coverage']['age']:.0%}), sex "
            f"({strata['coverage']['sex']:.0%} against "
            f"{base['coverage']['sex']:.0%}) and medication "
            f"({strata['coverage']['medication']:.0%} against "
            f"{base['coverage']['medication']:.0%}), measured against a "
            f"random {base['samples']:,}-sample draw from the "
            f"{base['studies']:,} non-African studies in the same archive. "
            "This matters for how the gap should be described. African "
            "metadata is not sloppier than the field's; the field's is poor "
            "everywhere, and Africa's specific deficit is volume, not "
            "discipline. Any argument that leans on African data being badly "
            "annotated is arguing against the whole archive.")
    else:
        comparison = w("No comparison set was built for this run.")

    section = f"""{STRATA_START}
## What the samples are actually of

{w("The counts above say how many African specimens exist. This section asks "
    "whether they are usable: who the participant was, what condition they "
    "had, where they lived, and whether anyone recorded the drug they were "
    "taking. Generated by `scripts/ena_metadata.py` from the ENA sample XML, "
    f"covering all {total:,} African samples in the {n} studies above.")}

{w("Reading the XML rather than the portal API is what makes the section "
    "possible. The portal's `age`, `disease` and `host_status` columns are "
    "empty for essentially every African sample, not because the information "
    "is absent but because submitters file it under their own tag names, "
    "which the portal's fixed schema never surfaces.")}

{w("Every label in this section is reached mechanically, by matching patterns "
    "against those tags, the sample titles and the study text. That is "
    "deliberate: it measures what a reuser can extract without human "
    "judgement. The same studies are labelled a second time, by reading the "
    "paper behind each one, in the section on the second labelling method "
    "below, and the two are compared there rather than merged.")}

### Coverage, and how it compares to the rest of the world

{comparison}

{coverage_head}
{coverage_sep}
{coverage_rows}

{stages_overview_block()}

### Age: the record is paediatric

{w(f"Among the {known_rec:,} samples whose age the sample record states, "
    f"{rec_age['paediatric']:,} are under 18 and {rec_age['adult']:,} are "
    f"adults, a ratio of {rec_age['paediatric'] / rec_age['adult']:.1f} to 1. "
    "Adding what can be inferred from study descriptions and papers widens "
    f"the coverage but keeps the skew: {age['paediatric']:,} paediatric "
    f"against {age['adult']:,} adult. At study level "
    f"{strata['studies_no_age']} of {n} state no age in any sample record. This "
    "inverts the age profile of the questions clinical AI is built to answer, "
    "which concern treated adults on chronic medication.")}

| Age class (XML field, then study text) | Samples | Share |
| --- | ---: | ---: |
{rows(strata['age'], total)}

{stage_block('age')}

### Sex: recorded rarely, balanced when it is

{w(f"{strata['studies_no_sex']} of {n} studies record no sex for any sample. "
    f"Among the {strata['studies_with_sex']} that record it for at least "
    f"five, {strata['sex_skewed_studies']} is skewed beyond 90/10 and "
    f"{strata['single_sex_studies']} is strictly single-sex. Separately, "
    f"{strata['text_single_sex_studies']} studies describe a single-sex "
    "population in their text, mostly cohorts of pregnant women or mothers, "
    "but that is a statement about the study, not about each specimen: a "
    "mother-and-infant cohort described as 'women living with HIV' contains "
    "infants of both sexes. So single-sex cohorts are not the problem. The "
    "problem is that sex is usually unknown, which makes it impossible to "
    "check whether a model behaves differently in men and women.")}

| Sex, as recorded on the sample (XML field only) | Samples | Share |
| --- | ---: | ---: |
{rows(strata['sex_recorded'], total)}

The table above is the structured field alone. Titles, abstracts and reading
the paper add study-scoped labels that apply to every sample in the cohort,
which is why the progressive composition table below can change the unknown
share without ever claiming to know the sex of an individual specimen the way
XML does.

{stage_block('sex')}

### Setting: urban versus rural is mostly unrecorded

{w(f"{strata['studies_no_setting']} of {n} studies give no usable signal of "
    "setting, and that is after keyword-matching the study description and the "
    "linked paper as well as the sample record. Where setting is stated, rural "
    "and traditional-lifestyle cohorts outnumber urban ones "
    f"({strata['setting']['rural']:,} rural and "
    f"{strata['setting']['traditional']:,} traditional against "
    f"{strata['setting']['urban']:,} urban samples), which is the opposite of "
    "where African clinical care is delivered. Treat these as a lower bound: "
    "they come from keyword matching, so a cohort that never says where it "
    f"sampled counts as unrecorded.{setting_read}")}

| Setting | Samples | Share |
| --- | ---: | ---: |
{rows(strata['setting'], total)}

{stage_block('setting')}

### Disease: infectious and nutritional, not pharmacological

{w(f"{strata['studies_no_disease']} of {n} studies attach no disease context "
    f"even after their text is keyword-matched{disease_read}. Those that do "
    "cluster on the infectious "
    "and nutritional burden: HIV, diarrhoeal disease, malnutrition, malaria "
    "and tuberculosis. The conditions where microbiome-informed drug response "
    "is being modelled elsewhere are thin. No sample in the record "
    "carries an inflammatory bowel disease label. Cancer accounts for "
    f"{strata['cancer_samples']:,} cases across {cancer_studies_n} studies, "
    f"{spell(deep_cancer)} of which sequenced deeply enough to see a gene. "
    f"Diabetes accounts for {strata['diabetes_samples']:,} cases across "
    f"{diabetes_studies} studies, "
    f"{'none of them shotgun' if deep_diabetes == 0 else spell(deep_diabetes) + ' of them shotgun'}. "
    f"HIV is larger ({strata['hiv_samples']:,} cases across {hiv_studies} "
    f"studies) and "
    f"{'none of those studies have shotgun data' if deep_hiv == 0 else spell(deep_hiv) + ' of those studies have shotgun data'}. "
    f"Only {strata['outcome_studies']} "
    f"studies mention a drug response or toxicity endpoint in words a pattern "
    f"can catch{outcome_read}, and none pairs a graded toxicity outcome with a "
    "stool metagenome, which is precisely the cohort the fluoropyrimidine "
    "example needs.")}

| Disease context | Studies |
| --- | ---: |
{disease_studies}

{stage_block('disease')}

### Following the same person over time

{w(f"Repeat sampling exists but is confined to {lon['repeat_studies']} of {n} "
    f"studies. Of {lon['subjects']:,} identifiable subjects, "
    f"{lon['repeat_subjects']:,} have more than one sample, accounting for "
    f"{lon['longitudinal_samples']:,} samples "
    f"({pc(lon['longitudinal_samples'])} of the record). Where they can be "
    f"dated, the median subject is followed for "
    f"{lon['median_span_days']:.0f} days and {lon['spans_over_year']:,} "
    "subjects for more than a year, with a median of "
    f"{lon['median_samples_per_repeat_subject']:.0f} samples each. A "
    "cross-sectional archive cannot answer questions about change under "
    "treatment however many specimens it holds, so this is the subset that "
    "could in principle support one.")}

### What the archive costs a reuser

{w("Splitting each stratum by where the value came from separates two "
    "different claims: what the sample record states, and what can only be "
    "recovered by reading the study description and the paper. Disease is the "
    f"extreme case, stated on {strata['recorded']['disease']:.1%} of samples "
    f"and recoverable for a further {strata['inferred']['disease']:.1%}. The "
    "information mostly exists. It is simply not in a field a machine can "
    "read, which is a solvable problem and a much cheaper one than generating "
    "new cohorts.")}

| Stratum | Stated on the sample | Recovered from text | Total |
| --- | ---: | ---: | ---: |
{provenance}

### How each label was reached, and where the sources disagree

{w("Coverage figures hide the route. A condition can be stated in a field "
    "named for it, answered in a tag named for the condition itself, written "
    "into the sample title, or recovered from the study's paper, and those "
    "are four different guarantees. All four are mechanical, which is the "
    "point: they are what a reuser gets without reading anything. What reading "
    "adds is measured separately, below. The full per-sample breakdown is in "
    "`data/ena_label_methods.csv`.")}

{methods_table}

{w("The questionnaire route is the one this script originally missed, and "
    "missing it is what made the archive look emptier than it is. Instead of a "
    "`host_disease` field naming Crohn's disease, one cohort asks `ibd` and "
    "another asks `tuberculosis_child_is_treated`: the tag is the condition "
    "and the "
    f"value is the answer. Reading these adds {q['disease_samples']:,} "
    f"samples with a recorded clinical status, {q['affirmed_samples']:,} "
    f"affirming a condition and {q['denied_only_samples']:,} denying every "
    "condition they were asked about. A denial is data. Counting it as "
    "silence is what produced the earlier, lower figure for recorded "
    "disease.")}

| Condition | Asked | Affirmed | Denied |
| --- | ---: | ---: | ---: |
{asked_rows}

{w(f"Symptoms and treatments are kept out of the disease labels and counted "
    f"separately, on {strata['symptom_samples']:,} samples "
    f"({pc(strata['symptom_samples'])}). A record that a child had a fever, "
    "or was treated for tuberculosis, is evidence about the participant but "
    "not a diagnosis, and folding the two together would let a cohort with "
    "no diagnosis at all report disease coverage.")}

{w(f"Where two sources disagree the disagreement is logged rather than "
    f"resolved silently: {strata['conflicts']['total']:,} cases across "
    f"{strata['conflicts']['studies']} studies, in "
    "`data/ena_label_conflicts.csv`. Most are a study described as a cohort "
    "of women containing samples recorded male, which is usually a "
    "mother-and-infant design rather than an error, and is exactly why "
    "composition is computed from recorded values only.")}

{conflict_rows}

{w(f"A further {strata['undecodable']['samples']:,} samples carry one of "
    f"{strata['undecodable']['tags']} condition-named tags whose values "
    "cannot be read, listed in `data/ena_undecodable_tags.csv`. "
    "`schisto_infect_intensity` grades an infection on an undocumented "
    "scale, `infectious_transmission` grades the setting rather than the "
    "participant as high or low, and `malnutrition_whz` carries 1, 2 "
    "and 3 where the codebook that would decode them is not in the archive. "
    "An earlier version read those numbers as yes/no and made 103 of 107 "
    "children malnourished, contradicting the same records' "
    "`underweight_waz_yn=0`. Numbers are now accepted from a condition tag "
    "only where the tag declares itself boolean, where every value it "
    "carries is 0 or 1, or where its name says it is counting days or "
    "episodes. The rest are reported as refusals, because they are values "
    "with a missing codebook rather than missing values.")}

### The conditions the paper's argument depends on

{conditions}

### The largest studies

| Accession | Samples | Age | Sex | Setting | Disease | Title |
| --- | ---: | --- | --- | --- | --- | --- |
{study_rows}

### Caveats

{w("1. Age units are inconsistent. Submitters use the XML UNITS element, a "
    "neighbouring `age_units` tag, the tag name itself as in "
    "`infant_age_(weeks)`, or nothing. All four are handled, and a bare "
    "number is read as years per the MIxS convention, which is the one "
    "assumption that could misclassify an infant cohort as adult.")}

{w("2. Study-level inference assigns one label to every sample in the study. "
    "It is therefore used for coverage and for the per-sample strata, but "
    "never for composition: single-sex and mixed-age judgements come from "
    "recorded values only.")}

{w(f"3. PubMed links are matched by title, not by cross-reference, because "
    f"ENA project records almost never carry one. {strata['linked_studies']} "
    "studies contributed text. Matches are accepted only above a token "
    "overlap threshold and only when the titles share at least two "
    "non-generic words, after an early version matched a study called '16S "
    "rRNA gene Raw sequence reads' to a paper about coral.")}

{w("4. Tags are matched by pattern, not by an enumerated list. An earlier "
    "exact-match version scored a cohort recording "
    "`medication_child_sulfa_antibiotics` as recording no medication, and put "
    f"medication coverage at 1.2% instead of "
    f"{strata['coverage']['medication']:.1%}.")}
{STRATA_END}
"""

    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        path.write_text(section)
        return
    document = path.read_text()
    document = splice(document, section.strip(), STRATA_START, STRATA_END)
    document = splice(document, write_summary(strata),
                      SUMMARY_START, SUMMARY_END)
    path.write_text(document)


def refresh_summary() -> bool:
    """Re-splice the summary from the last run's strata, without re-parsing.

    The summary quotes both labelling methods, so it goes stale the moment
    compare_labels.py or ena_exposures.py runs after this script. Re-reading
    30,000 sample XML records to correct one block would cost half a minute
    and change nothing, and the numbers are already on disk, so those scripts
    call this instead. Whichever runs last leaves the summary consistent.
    """
    strata = DATA / "ena_africa_strata.json"
    path = REPO / "ENA_FINDINGS.md"
    if not strata.exists() or not path.exists():
        return False
    path.write_text(splice(path.read_text(),
                           write_summary(json.loads(strata.read_text())),
                           SUMMARY_START, SUMMARY_END))
    return True


def splice(document: str, block: str, start: str, end: str) -> str:
    """Replace a marked block, or append it if the markers are absent."""
    if start in document and end in document:
        return (document[:document.index(start)] + block
                + document[document.index(end) + len(end):])
    return document.rstrip() + "\n\n" + block + "\n"


def write_latex(strata: dict) -> None:
    def num(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    def pct(x: float, dp: int = 0) -> str:
        return f"{x * 100:.{dp}f}\\%"

    age = strata["age"]
    rec_age = strata["age_recorded"]
    known_age = rec_age["paediatric"] + rec_age["adult"]
    lon = strata["longitudinal"]
    base = strata.get("baseline")
    macros = {
        "enaRecPaediatric": num(rec_age["paediatric"]),
        "enaRecAdult": num(rec_age["adult"]),
        "enaRecPaedRatio": f"{rec_age['paediatric'] / rec_age['adult']:.1f}",
        "enaTextSingleSex": str(strata["text_single_sex_studies"]),
        "enaLonStudies": str(lon["repeat_studies"]),
        "enaLonSubjects": num(lon["repeat_subjects"]),
        "enaLonSamples": num(lon["longitudinal_samples"]),
        "enaLonShare": pct(lon["longitudinal_samples"] / strata["samples"]),
        "enaLonSpanDays": f"{lon['median_span_days']:.0f}",
        "enaLonOverYear": num(lon["spans_over_year"]),
        "enaIbdAsked": str(Counter(strata["questionnaire"]["asked"])[
            "inflammatory bowel disease"]),
        "enaIbdDenied": str(Counter(strata["questionnaire"]["denied"])[
            "inflammatory bowel disease"]),
        "enaQuestionnaireSamples": num(
            strata["questionnaire"]["disease_samples"]),
        "enaQuestionnaireAffirmed": num(
            strata["questionnaire"]["affirmed_samples"]),
        "enaSymptomSamples": num(strata["symptom_samples"]),
        "enaCoverSymptom": pct(strata["coverage"]["symptom"]),
        "enaUndecodableSamples": num(strata["undecodable"]["samples"]),
        "enaUndecodableTags": str(strata["undecodable"]["tags"]),
        "enaDiseaseStated": pct(strata["recorded"]["disease"], 1),
        "enaDiseaseRecovered": pct(strata["inferred"]["disease"], 1),
        "enaOutcomeStudies": str(strata["outcome_studies"]),
        "enaIbdSamples": num(strata["ibd_samples"]),
        "enaCancerSamples": num(strata["cancer_samples"]),
        "enaDiabetesSamples": num(strata["diabetes_samples"]),
        "enaHivSamples": num(strata["hiv_samples"]),
        "enaCancerDeep": str(strata.get("deep_studies", {}).get("cancer", 0)),
        "enaDiabetesDeep": str(strata.get("deep_studies", {}).get("diabetes", 0)),
        "enaHivDeep": str(strata.get("deep_studies", {}).get("HIV", 0)),
        "enaDiabetesStudies": str(Counter(strata["study_disease"])["diabetes"]),
        "enaHivStudies": str(Counter(strata["study_disease"])["HIV"]),
        "enaCancerStudies": str(Counter(strata["study_disease"])["cancer"]),
        "enaStrataSamples": num(strata["samples"]),
        "enaCoverAge": pct(strata["coverage"]["age"]),
        "enaCoverSex": pct(strata["coverage"]["sex"]),
        "enaCoverDisease": pct(strata["coverage"]["disease"]),
        "enaCoverMedication": pct(strata["coverage"]["medication"]),
        "enaCoverSubject": pct(strata["coverage"]["subject"]),
        "enaPaediatricSamples": num(age["paediatric"]),
        "enaAdultSamples": num(age["adult"]),
        "enaKnownAgeSamples": num(known_age),
        "enaPaediatricRatio": f"{age['paediatric'] / age['adult']:.0f}",
        "enaStudiesPaediatric": str(strata["study_age"]["paediatric"]),
        "enaStudiesAdult": str(strata["study_age"]["adult"]),
        "enaStudiesNoAge": str(strata["studies_no_age"]),
        "enaStudiesNoSex": str(strata["studies_no_sex"]),
        "enaStudiesSexKnown": str(strata["studies_with_sex"]),
        "enaStudiesSexSkewed": str(strata["sex_skewed_studies"]),
        "enaStudiesNoSetting": str(strata["studies_no_setting"]),
        "enaStudiesNoDisease": str(strata["studies_no_disease"]),
        "enaRuralSamples": num(strata["setting"]["rural"]),
        "enaUrbanSamples": num(strata["setting"]["urban"]),
        "enaTraditionalSamples": num(strata["setting"]["traditional"]),
        "enaMedicationSamples": num(strata["medication_samples"]),
        "enaStudiesMedication": str(strata["studies_with_medication"]),
    }
    if base:
        macros.update({
            "enaBaselineSamples": num(base["samples"]),
            "enaBaselineStudies": num(base["studies"]),
            "enaBaselineAge": pct(base["coverage"]["age"]),
            "enaBaselineSex": pct(base["coverage"]["sex"]),
            "enaBaselineMedication": pct(base["coverage"]["medication"]),
            "enaBaselineBetter": str(sum(
                1 for c, s in strata["coverage"].items()
                if s > base["coverage"][c])),
            "enaBaselineConcepts": str(len(strata["coverage"])),
            "enaBaselineIbdSamples": num(Counter(base["disease_labels"])[
                "inflammatory bowel disease"]),
            "enaBaselineIbdStudies": str(base["disease_studies"].get(
                "inflammatory bowel disease", 0)),
        })
    lines = ["% Generated by scripts/ena_metadata.py. Do not edit.",
             "% Regenerate with: python scripts/ena_metadata.py", ""]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (REPO / "ena_strata.tex").write_text("\n".join(lines) + "\n")


def report(strata: dict, studies: dict[str, dict]) -> None:
    total = strata["samples"]
    pct = lambda n: f"{n / total:.1%}" if total else "n/a"

    print("\n" + "=" * 70)
    print(f"AFRICAN GUT METAGENOME SAMPLES: WHAT IS RECORDED "
          f"({total:,} samples, {strata['studies']} studies)")
    print("=" * 70)

    print("\n  ATTRIBUTE COVERAGE (share of samples with any usable value)")
    for concept, share in sorted(strata["coverage"].items(),
                                 key=lambda kv: -kv[1]):
        bar = "#" * int(share * 40)
        print(f"    {concept:<12} {share:6.1%}  {bar}")

    for key, label in (("age", "AGE"), ("sex", "SEX"),
                       ("setting", "SETTING"), ("disease", "DISEASE")):
        print(f"\n  {label}, per sample")
        for name, n in Counter(strata[key]).most_common(12):
            print(f"    {name:<28} {n:>8,}  {pct(n)}")

    print(f"\n  STUDIES ({strata['studies']})")
    for key, label in (("study_age", "age"), ("study_sex", "sex"),
                       ("study_setting", "setting")):
        counts = ", ".join(f"{k} {v}" for k, v in
                           Counter(strata[key]).most_common())
        print(f"    by {label:<8} {counts}")
    print(f"    single-sex studies (>=5 known)  {strata['single_sex_studies']}")

    print("\n  CLINICAL USABILITY")
    print(f"    samples recording any medication or antibiotic exposure  "
          f"{strata['medication_samples']:,}  {pct(strata['medication_samples'])}")
    print(f"    samples with a subject identifier (repeat sampling possible) "
          f"{strata['subject_id_samples']:,}  {pct(strata['subject_id_samples'])}")

    print("\n  DISEASE CONTEXTS PRESENT, by study")
    for name, n in Counter(strata["study_disease"]).most_common():
        print(f"    {name:<30} {n:>4} studies")

    lon = strata.get("longitudinal")
    if lon:
        print("\n  FOLLOWING THE SAME PERSON")
        print(f"    subjects with repeat samples   "
              f"{lon['repeat_subjects']:,} of {lon['subjects']:,}"
              f", in {lon['repeat_studies']} studies")
        print(f"    samples in those trajectories  "
              f"{lon['longitudinal_samples']:,}  "
              f"{pct(lon['longitudinal_samples'])}")
        print(f"    median follow-up               "
              f"{lon['median_span_days']:.0f} days"
              f", {lon['spans_over_year']:,} subjects over a year")

    print("\n  WHERE THE VALUE CAME FROM")
    print(f"    {'stratum':<10} {'on sample':>10} {'from text':>10}")
    for field in ("age", "sex", "disease", "setting"):
        print(f"    {field:<10} {strata['recorded'][field]:>9.1%} "
              f"{strata['inferred'][field]:>10.1%}")

    base = strata.get("baseline")
    if base:
        print(f"\n  AFRICA AGAINST A RANDOM {base['samples']:,} NON-AFRICAN SAMPLES")
        print(f"    {'concept':<12} {'Africa':>8} {'world':>8}")
        for concept, share in sorted(strata["coverage"].items(),
                                     key=lambda kv: -kv[1]):
            flag = "" if share > base["coverage"][concept] else "  <-- worse"
            print(f"    {concept:<12} {share:>7.1%} "
                  f"{base['coverage'][concept]:>8.1%}{flag}")
    print("=" * 70)
    print("wrote the strata section of ENA_FINDINGS.md, ena_strata.tex,")
    print("      data/ena_africa_sample_meta.csv,")
    print("      data/ena_africa_strata.json, data/ena_attribute_coverage.csv\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download sample XML from ENA")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="skip the non-African comparison set")
    args = parser.parse_args()

    samples_index = african_samples()
    print(f"{len(samples_index):,} African samples in the run cache")
    fetch(samples_index, args.refresh)

    samples, tags = load_attributes()
    print(f"parsed attributes for {len(samples):,} samples, "
          f"{len(tags):,} distinct tags")
    context = load_context()
    classify(samples, study_titles(), context)
    studies = study_profiles(samples)
    strata = write_outputs(samples, studies, tags)
    strata["longitudinal"] = longitudinal(samples)
    strata["linked_studies"] = sum(1 for p in context.values() if p["all"])
    if not args.skip_baseline:
        strata["baseline"] = baseline_coverage(args.refresh)
    with open(DATA / "ena_africa_strata.json", "w") as handle:
        json.dump(strata, handle, indent=2, default=dict)
    write_markdown(strata, studies, study_titles())
    write_latex(strata)
    report(strata, studies)


if __name__ == "__main__":
    main()
