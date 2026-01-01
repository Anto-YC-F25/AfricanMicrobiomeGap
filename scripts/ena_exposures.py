#!/usr/bin/env python3
"""What drug, and what diet? Not whether one was recorded.

    python scripts/ena_exposures.py

``ena_metadata.py`` answers whether a sample's own record mentions medication
or diet, and writes one boolean per sample. That is the right question for
measuring coverage and the wrong one for every use the coverage was measured
for. A model that predicts fluoropyrimidine toxicity needs to know the patient
was given a fluoropyrimidine; a reference cohort is only a reference for the
diet it ate. `has_medication = True` supports neither.

So this reads the values, which are already in the attribute cache, and asks
three things the boolean cannot answer.

**Is the answer yes?** A questionnaire field counts as recorded metadata when
it is answered "no", because a denial is information. It does not count as an
exposure. Of the samples whose record mentions medication, most say the
participant was not taking one, and pooling the two makes an archive of empty
checkboxes look like a pharmacology resource.

**Is a substance named?** There are two places a drug can be written: in the
tag, where `medication_child_metronidazole=true` names it, and in the value,
where `art_drugs_current=TDF/3TC/EFV` does. A pipeline reading only one finds
half of very little.

**Does the field answer the question it appears to ask?** Some do not.
`treatment` matches the medication pattern on its name and carries the values
"neonatal" and "infant", which are age groups. `treatment_where` carries clinic
names and `treatment_by` carries "nurse". These inflate medication coverage
with samples that record no medication at all, and they are separated here
rather than dropped, because the correction belongs in the record.

Outputs:

  data/ena_medication_values.csv  every medication tag and value, with polarity,
                                  the substance where one is named, and its class
  data/ena_diet_values.csv        the same for diet
  data/ena_exposure_studies.csv   per study: named substances and diet values
  the exposures section of ENA_FINDINGS.md
  ena_exposures.tex               macros for the numbers

Only the Python standard library is required.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_metadata import (ATTRS, concept_of, is_null, normalise_tag,
                          refresh_summary, splice)
from ena_survey import (CONCLUSIONS_END, CONCLUSIONS_START, DATA, REPO)

EXPOSURE_START = "<!-- begin: exposures (scripts/ena_exposures.py) -->"
EXPOSURE_END = "<!-- end: exposures -->"

CONCEPTS = ("medication", "diet")

# Tags whose name matches a concept but which ask where, by whom or when
# rather than whether. treatment_where holds clinic names and treatment_by
# holds "nurse": both are context around an exposure recorded nowhere.
ROLE_TAG = re.compile(r"(_|^)(where|by|who|whom|site|clinic|facility|date|"
                      r"when|reason|type_other)$")

AFFIRM = {"yes", "y", "true", "1", "present", "positive", "on", "ongoing",
          "current", "currently", "taking", "given", "administered"}
DENY = {"no", "n", "false", "0", "none", "never", "nil", "negative", "absent",
        "not on", "none known", "non", "control"}

# A respondent who does not know is not a respondent who was exposed. Left in
# with the free text these would each become a drug exposure: the tag
# antibiotics.last.6.months..y.n. answers "ND" 39 times.
UNCERTAIN = {"nd", "uncertain", "unsure", "unknown", "not sure", "maybe",
             "don't know", "dont know", "no data", "not tested"}

# Free text that denies without using a keyword. American Gut writes its
# denials as sentences, and a substring test for "vaccine" would read the
# sentence "I have not gotten the flu vaccine" as a vaccination.
DENY_PHRASE = re.compile(r"\bi (have )?(not|never)\b|\bnot (taken|gotten|"
                         r"received|on|given)\b|\bdo not\b")

# Values that answer a different question than the one the tag asks. Kept
# explicit rather than inferred, because guessing here is how "neonatal"
# became a medication record in the first place.
NOT_AN_ANSWER = re.compile(
    r"^(neonatal|infant|child|adult|adolescent|newborn|premature)$|"
    r"clinic|school|hospital|^nurse$|^doctor$|^glendale$|labcontrol")

# A duration in a history field records timing, not polarity: antibiotic
# history "6 months" probably means the last course was six months ago, which
# is an exposure of unknown recency rather than a yes or a no.
DURATION = re.compile(r"^\d+\s*(day|week|month|year)s?$|^(day|week|month|year)$"
                      r"|^\d+$")

# Substance names, in the tag or the value. Ordered: the first match wins, so
# specific agents precede the class words that would also match them.
DRUGS: tuple[tuple[str, str, str], ...] = (
    # (pattern, substance, class)
    (r"tdf|tenofovir", "tenofovir", "antiretroviral"),
    (r"3tc|lamivudine", "lamivudine", "antiretroviral"),
    (r"efv|efavirenz", "efavirenz", "antiretroviral"),
    (r"azt|zidovudine", "zidovudine", "antiretroviral"),
    (r"nvp|nevirapine", "nevirapine", "antiretroviral"),
    (r"dtg|dolutegravir", "dolutegravir", "antiretroviral"),
    (r"antiretroviral|(^|_)ar[vt]($|_|s)|haart", "unspecified antiretroviral",
     "antiretroviral"),
    (r"pre.?exposure.prophylax|(^|_)prep($|_)", "pre-exposure prophylaxis",
     "antiretroviral"),
    (r"cotrim|co.trimox|sulfamethox", "cotrimoxazole", "antibiotic"),
    (r"sulfa", "sulfonamide", "antibiotic"),
    (r"doxycy?cl|doxycylcine", "doxycycline", "antibiotic"),
    (r"metronidazol", "metronidazole", "antibiotic"),
    (r"macrolid|azithromy|erythromy", "macrolide", "antibiotic"),
    (r"chloramphenicol", "chloramphenicol", "antibiotic"),
    (r"amoxicillin|penicillin", "penicillin", "antibiotic"),
    (r"ceftriax|cephalospor", "cephalosporin", "antibiotic"),
    (r"antibiot", "unspecified antibiotic", "antibiotic"),
    (r"antimalarial|chloroquin|artemisin|(^|_)act($|_)|malaria.medication",
     "unspecified antimalarial", "antimalarial"),
    (r"albendazol|ivermectin|moxidectin|praziquantel|deworm|anthelmin|"
     r"bilharzia", "unspecified anthelmintic", "anthelmintic"),
    (r"(^|_)zn($|_)|zinc", "zinc", "micronutrient"),
    (r"(^|_)ors($|_)|rehydration", "oral rehydration salts", "rehydration"),
    (r"iron|ferrous|vitamin|folate|folic", "micronutrient", "micronutrient"),
    (r"antiinflammatory|anti.inflammatory|pain.reliev|paracetamol|"
     r"ibuprofen|aspirin", "NSAID or analgesic", "analgesic"),
    (r"herb", "herbal preparation", "traditional"),
    (r"vaccin", "vaccine", "vaccine"),
    (r"chemo|cancer_treatment", "unspecified chemotherapy", "oncology"),
    (r"acne", "acne preparation", "dermatological"),
    (r"azathioprine|prednisol|cyclophospham|steroid", "immunosuppressant",
     "immunosuppressant"),
    (r"metformin|glimepiride|insulin", "antidiabetic", "antidiabetic"),
)
_DRUGS = tuple((re.compile(p), s, c) for p, s, c in DRUGS)

# The drug classes the clinical argument in the paper turns on. Absence here is
# the finding, so the list is fixed rather than derived from what was found.
WANTED = {
    "fluoropyrimidine (5-FU, capecitabine)": r"fluoroura|5.?fu|capecitabin|"
                                             r"fluoropyrimidin",
    "irinotecan": r"irinotecan|cpt.11",
    "digoxin": r"digoxin|digitalis",
    "statin": r"statin",
    "proton pump inhibitor": r"omeprazol|pantoprazol|proton.pump|(^|_)ppi($|_)",
    "metformin": r"metformin",
    "immunosuppressant": r"azathioprine|prednisol|cyclophospham|methotrexate",
    "anti-tuberculous": r"isoniazid|rifampic?in|pyrazinamide|ethambutol",
}


def substances(text: str) -> list[tuple[str, str]]:
    """Every substance named in a string.

    A regimen is one value naming three drugs: TDF/3TC/EFV is tenofovir,
    lamivudine and efavirenz, and returning only the first would lose two
    thirds of the little pharmacology this archive holds.

    A generic name is dropped when a specific one of the same class is also
    present, or medication_child_sulfa_antibiotics would report a sulfonamide
    and an unspecified antibiotic for the same checkbox.
    """
    found = [(name, klass) for pattern, name, klass in _DRUGS
             if pattern.search(text)]
    specific = {klass for name, klass in found
                if not name.startswith("unspecified")}
    return [(name, klass) for name, klass in found
            if not (name.startswith("unspecified") and klass in specific)]


def named_in(tag: str, value: str) -> tuple[list[tuple[str, str]], str]:
    """The most specific source wins, and which source it was.

    A drug can be named in either place, and which one is authoritative
    depends on the field. `medication_child_metronidazole=true` names it in the
    tag, because the value is only a checkbox. `art_drugs_current=TDF/3TC/EFV`
    names it in the value, and its tag says merely "art", so reading the tag
    first records an unspecified antiretroviral and discards the one place in
    the entire African record where a regimen is written down.

    The source is worth keeping. A name in the tag means the submitter chose
    the question, so the vocabulary is fixed by whoever designed the form and
    the answer is yes or no. A name in the value means somebody wrote down what
    the participant was actually given.
    """
    found = substances(value.lower())
    if found:
        return found, "value"
    return substances(tag), "tag"


def diet_label(tag: str, value: str) -> str:
    """What the diet was, from whichever of the two carries it.

    Diet has the same split as medication. `host_diet=Hunter-gatherer` is a
    described diet; `specialized_diet_exclude_dairy=true` is a tick against a
    question, and recording its value would put "true" in a list of diets.
    Reading the tag instead keeps the answer, and keeps visible that the diet
    on offer is one of the questionnaire's own categories.
    """
    if value.strip().lower() in AFFIRM:
        return re.sub(r"^(specialized|special|host)_diet_?", "",
                      tag).replace("_", " ").strip() or tag
    return value.lower()


def polarity(tag: str, value: str) -> str:
    """Whether this value says the exposure happened."""
    text = value.strip().lower()
    if ROLE_TAG.search(tag):
        return "context"
    if NOT_AN_ANSWER.search(text):
        return "not an answer"
    if DENY_PHRASE.search(text):
        return "denied"
    head = text.split(";")[0].strip()
    if head in DENY:
        return "denied"
    if head in AFFIRM:
        return "affirmed"
    if head in UNCERTAIN:
        return "uncertain"
    if is_null(text, "medication"):
        return "absent"
    if DURATION.match(text):
        return "timing only"
    return "free text"


def read() -> tuple[dict, dict]:
    """Every medication and diet attribute, with its value."""
    if not ATTRS.exists():
        raise SystemExit(f"{ATTRS} missing. Run scripts/ena_metadata.py first.")
    rows: dict[str, list[dict]] = {c: [] for c in CONCEPTS}
    # Sample-level, so a participant on two drugs is counted once per drug but
    # once overall.
    per_sample: dict[str, dict] = defaultdict(
        lambda: {"study": "", "drugs": set(), "classes": set(),
                 "diet": set(), "med_state": set(), "diet_state": set(),
                 "written": set()})
    with gzip.open(ATTRS, "rt", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            tag = normalise_tag(row["tag"])
            concept = concept_of(tag)
            if concept not in CONCEPTS:
                continue
            value = (row["value"] or "").strip()
            state = polarity(tag, value)
            found, source = named_in(tag, value)
            sample = row["sample_accession"]
            rec = per_sample[sample]
            rec["study"] = row["study_accession"]
            if concept == "medication":
                rec["med_state"].add(state)
                if state in {"affirmed", "free text"}:
                    rec["drugs"].update(name for name, _ in found)
                    rec["classes"].update(klass for _, klass in found)
                    if found and source == "value":
                        rec["written"].update(name for name, _ in found)
            else:
                rec["diet_state"].add(state)
                if state in {"affirmed", "free text"} and not is_null(value):
                    rec["diet"].add(diet_label(tag, value))
            rows[concept].append({
                "tag": tag, "value": value, "polarity": state,
                "substance": "; ".join(name for name, _ in found),
                "named_by": source if found else "",
                "class": "; ".join(sorted({klass for _, klass in found})),
                "sample_accession": sample,
                "study_accession": row["study_accession"]})
    return rows, per_sample


def aggregate(rows: list[dict]) -> list[dict]:
    """One row per tag and distinct value, with the sample and study counts."""
    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["tag"], row["value"].lower())
        entry = groups.setdefault(key, {
            "tag": row["tag"], "value": row["value"],
            "polarity": row["polarity"], "substance": row["substance"],
            "named_by": row["named_by"], "class": row["class"],
            "samples": 0, "studies": set()})
        entry["samples"] += 1
        entry["studies"].add(row["study_accession"])
    out = []
    for entry in groups.values():
        entry["studies"] = ";".join(sorted(entry.pop("studies")))
        out.append(entry)
    return sorted(out, key=lambda r: (-r["samples"], r["tag"]))


def summarise(per_sample: dict, total: int) -> dict:
    """The numbers the boolean could not give."""
    def state_of(states: set[str]) -> str:
        """One verdict per sample from all its fields on that concept.

        A participant with fourteen medication checkboxes, one true, is
        exposed. One with fourteen falses has answered, and is not.
        """
        for want in ("affirmed", "free text", "timing only", "denied",
                     "uncertain", "not an answer", "context"):
            if want in states:
                return {"free text": "affirmed"}.get(want, want)
        return "absent"

    med = Counter()
    diet = Counter()
    named = 0
    written = 0
    specific = 0
    classes = Counter()
    substances = Counter()
    diet_values = Counter()
    med_studies: dict[str, set] = defaultdict(set)
    diet_studies: dict[str, set] = defaultdict(set)
    for rec in per_sample.values():
        if rec["med_state"]:
            verdict = state_of(rec["med_state"])
            med[verdict] += 1
            if rec["drugs"]:
                named += 1
                if rec["written"]:
                    written += 1
                if any(not d.startswith("unspecified") for d in rec["drugs"]):
                    specific += 1
                for drug in rec["drugs"]:
                    substances[drug] += 1
                    med_studies[drug].add(rec["study"])
                for klass in rec["classes"]:
                    classes[klass] += 1
        if rec["diet_state"]:
            diet[state_of(rec["diet_state"])] += 1
            for value in rec["diet"]:
                diet_values[value] += 1
                diet_studies[value].add(rec["study"])

    missing = {}
    haystack = " ".join(substances) + " " + " ".join(classes)
    for label, pattern in WANTED.items():
        missing[label] = bool(re.search(pattern, haystack, re.I))

    return {
        "total_samples": total,
        "medication": dict(med), "diet": dict(diet),
        "named_samples": named,
        "written_samples": written,
        "specific_samples": specific,
        "substances": dict(substances.most_common()),
        "classes": dict(classes.most_common()),
        "diet_values": dict(diet_values.most_common()),
        "substance_studies": {k: sorted(v) for k, v in med_studies.items()},
        "diet_studies": {k: sorted(v) for k, v in diet_studies.items()},
        "wanted": missing,
    }


DIET_HINT = re.compile(
    r"\b(diet|dietary|food|feed(?:ing)?|bean|cowpea|legume|breast.?milk|"
    r"supplement|nutrition|cassava|sorghum|millet|fermented)\b", re.I)


def study_sizes() -> dict[str, int]:
    """African study accession -> sample count, from the survey table."""
    path = DATA / "ena_africa_studies.csv"
    if not path.exists():
        return {}
    out: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[row["study_accession"]] = int(row["samples"])
    return out


def paper_mentions(per_sample: dict) -> dict:
    """Drugs and diets named in the reading pass, with sample counts.

    The sample-field tables answer what is in the archive. This answers what
    a reader of the papers finds that the fields omit: the albendazole arms,
    the azithromycin trial, the legume intervention that never wrote its arm
    into a sample record.
    """
    path = DATA / "ena_agent_labels.json"
    if not path.exists():
        return {"drugs": [], "diets": []}
    labels = json.loads(path.read_text())["labels"]
    sizes = study_sizes()
    has_drug_field: set[str] = set()
    has_diet_field: set[str] = set()
    for rec in per_sample.values():
        study = rec["study"]
        if rec["drugs"]:
            has_drug_field.add(study)
        if rec["diet"]:
            has_diet_field.add(study)
    drugs: list[dict] = []
    diets: list[dict] = []
    for lab in labels:
        detail = (lab.get("treatment_detail") or "").strip()
        if not detail:
            continue
        study = lab["study"]
        row = {
            "study": study,
            "samples": sizes.get(study, 0),
            "mention": detail,
            "in_sample_fields": "yes" if study in has_drug_field else "no",
        }
        if lab["treatment"] == "yes":
            drugs.append(row)
        elif DIET_HINT.search(detail):
            diets.append({
                **row,
                "in_sample_fields": "yes" if study in has_diet_field else "no",
            })
    drugs.sort(key=lambda r: -r["samples"])
    diets.sort(key=lambda r: -r["samples"])
    return {"drugs": drugs, "diets": diets}


def cross_check(per_sample: dict) -> dict:
    """Do the drug-exposed cohorts the papers describe record the drug?

    ``compare_labels.py`` found 37 studies whose text relates a drug to an
    outcome. If the drug is named in the abstract and nowhere in the sample
    fields, no one can stratify on it without reading the paper, which is the
    whole argument in one number.
    """
    path = DATA / "ena_agent_labels.json"
    if not path.exists():
        return {}
    labels = json.loads(path.read_text())["labels"]
    drug_studies = {r["study"] for r in labels if r["treatment"] == "yes"}
    with_named: set[str] = set()
    with_any: set[str] = set()
    for rec in per_sample.values():
        if rec["study"] not in drug_studies:
            continue
        if rec["drugs"]:
            with_named.add(rec["study"])
        if rec["med_state"] - {"absent", "context", "not an answer"}:
            with_any.add(rec["study"])
    return {"studies": len(drug_studies), "named": len(with_named),
            "any": len(with_any),
            "silent": sorted(drug_studies - with_any)}


def write_csv(name: str, rows: list[dict]) -> None:
    with open(DATA / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_study_csv(summary: dict) -> None:
    per_study: dict[str, dict[str, set]] = defaultdict(
        lambda: {"substances": set(), "diet": set()})
    for drug, studies in summary["substance_studies"].items():
        for study in studies:
            per_study[study]["substances"].add(drug)
    for value, studies in summary["diet_studies"].items():
        for study in studies:
            per_study[study]["diet"].add(value)
    rows = [{"study_accession": study,
             "substances": "; ".join(sorted(v["substances"])),
             "diet_values": "; ".join(sorted(v["diet"]))}
            for study, v in sorted(per_study.items())]
    if rows:
        write_csv("ena_exposure_studies.csv", rows)


def markdown(summary: dict, med: list[dict], diet: list[dict],
             check: dict, mentions: dict | None = None) -> None:
    wrap = lambda s: textwrap.fill(" ".join(s.split()), width=88)
    total = summary["total_samples"]
    m, d = summary["medication"], summary["diet"]
    m_any = sum(m.values())
    d_any = sum(d.values())
    subs = summary["substances"]
    named = summary["named_samples"]
    written = summary["written_samples"]
    vague = sum(1 for s in subs if s.startswith("unspecified"))
    mentions = mentions or {"drugs": [], "diets": []}

    def share(n: int) -> str:
        return f"{n / total:.2%}"

    absent = [k for k, found in summary["wanted"].items() if not found]
    present = [k for k, found in summary["wanted"].items() if found]

    top_diet = [(v, n) for v, n in summary["diet_values"].items()][:16]

    def mention_rows(rows: list[dict], limit: int = 24) -> str:
        lines = []
        for r in rows[:limit]:
            mention = r["mention"].replace("|", "/")
            if len(mention) > 90:
                mention = mention[:87] + "…"
            lines.append(
                f"| `{r['study']}` | {r['samples']:,} | {mention} | "
                f"{r['in_sample_fields']} |")
        return "\n".join(lines)

    paper_drugs = mention_rows(mentions["drugs"])
    paper_diets = mention_rows(mentions["diets"], limit=16)
    n_drug_papers = len(mentions["drugs"])
    n_diet_papers = len(mentions["diets"])
    n_silent = sum(1 for r in mentions["drugs"]
                   if r["in_sample_fields"] == "no")

    section = f"""{EXPOSURE_START}
## What the drug was, and what the diet was

{wrap(f"""The strata above count a sample as recording medication or diet when
its own record mentions either. That is the honest measure of coverage and it
is not the measure any reuse needs. A model that predicts fluoropyrimidine
toxicity has to know the patient was given a fluoropyrimidine, and a reference
cohort is a reference only for the diet it ate. This section reads the values
instead of counting the fields. Full listings are in
`data/ena_medication_values.csv` and `data/ena_diet_values.csv`, one row per
tag and distinct value. Drugs and diets named only in the papers are in
`data/ena_paper_mentions.csv`.""")}

### Most medication records are a "no"

{wrap(f"""Of {total:,} African samples, {m_any:,} ({share(m_any)}) carry a
field that looks like medication. Reading the values splits them
apart.""")}

| The sample's medication fields say | Samples | Share of all African samples |
| --- | --- | --- |
{chr(10).join(f"| {k} | {v:,} | {share(v)} |" for k, v in sorted(
    m.items(), key=lambda kv: -kv[1]))}

{wrap(f"""A denial is real metadata, which is why the coverage figure counts
it: "this child was not given an antimalarial" is a fact a reuser can act on.
It is not a drug exposure. Only {m.get('affirmed', 0):,} samples
({share(m.get('affirmed', 0))}) state that the participant was taking
anything, and the gap between that and the coverage number is almost entirely
one cohort, PRJEB24771, which asks fourteen medication questions of 2,313
children and gets "false" or "not provided" to nearly all of them. A thorough
questionnaire answered in the negative is a well-documented absence of
pharmacology, not pharmacology.""")}

{wrap(f"""A further {m.get('not an answer', 0):,} samples are counted as
medication records by the field-name patterns and answer a different question
entirely. The tag `treatment` matches on its name and carries the values
"neonatal" and "infant", which are age groups; `treatment_where` carries clinic
names and `treatment_by` carries "nurse". These are separated here rather than
dropped, because the earlier medication coverage figure includes them and is
that much too high.""")}

### Medications named in sample fields

{wrap(f"""A substance can be identified for {named:,} samples
({share(named)}), counting both places a name can appear. The distinction
between the two places is the whole finding. In
`medication_child_metronidazole=true` the drug is in the *tag*, so the
vocabulary was fixed in advance by whoever designed the questionnaire and the
participant's answer is a tick. In `art_drugs_current=TDF/3TC/EFV` the drug is
in the *value*, because somebody wrote down what the patient was actually
given. Only {written:,} samples ({share(written)}) are of the second kind.
Ninety-three of them are one Ghanaian HIV cohort recording
`art_drugs_current`: TDF/3TC/EFV in 55 samples, spelled two different ways,
AZT/3TC/EFV in 22, and AZT/3TC/NVP and TDF/3TC/NVP in 8 each. The
ninety-fourth is a single sample whose `drug_usage` field reads "yes;
amoxicillin". That is the entire free-text pharmacology of African gut
microbiome data in this archive.""")}

| Substance or class | Samples | Studies |
| --- | --- | --- |
{chr(10).join(f"| {sub} | {n:,} | {len(summary['substance_studies'][sub])} |"
              for sub, n in subs.items())}

{wrap(f"""In total {len(subs)} substances or classes appear in the whole
African record, and the list is almost entirely anti-infective:
antiretrovirals, antibiotics, antimalarials, anthelmintics, plus an analgesic
checkbox, zinc, oral rehydration salts and two samples recording herbal
preparations. {vague} of the {len(subs)} cannot be resolved to a molecule at
all, because the tag asks about "antibiotics" or "antimalarials" without asking
which.""")}

{wrap(f"""Against the drug classes the clinical argument in this paper turns
on, the record is empty. Absent entirely: {', '.join(absent)}.
{"Present: " + ", ".join(present) + "." if present else ""} No African gut
sample in this archive records a fluoropyrimidine, and 5-FU toxicity in
colorectal cancer is the failure this paper opens with. None records digoxin, a
statin, a proton pump inhibitor or metformin, which are the drugs the
microbiome literature most often ties to altered exposure. The pharmacogenomic
question cannot be asked of these data at all, and not because the answer is
unknown: because the exposure was never written down.""")}

### Medications mentioned in the papers

{wrap(f"""The reading pass identified {check.get('studies', 0)} studies whose
text relates a drug to an outcome. Of those, exactly {check.get('any', 0)}
record anything resembling medication in their sample fields
({n_silent} leave the drug only in the paper). The table lists what the
papers name. Sample counts are the size of the cohort in the archive, not the
number of participants known to have received the drug: arm assignment is
almost never in a sample field.""")}

| Study | Samples in archive | Drug or therapy named in the paper | Named in sample fields? |
| --- | ---: | --- | --- |
{paper_drugs}

### Diets named in sample fields

{wrap(f"""Diet is the strongest environmental determinant of gut microbiome
composition and the usual explanation for why an African reference is needed
at all. {d_any:,} samples ({share(d_any)}) carry a diet field, and
{d.get('affirmed', 0):,} carry a value that says what the diet was.""")}

| Diet value | Samples |
| --- | --- |
{chr(10).join(f"| {v} | {n:,} |" for v, n in top_diet)}

{wrap(f"""Three things stand out. The first is that the dietary contrasts
which make African cohorts scientifically valuable are recorded for a few dozen
samples each, and by two studies: `host_diet` separates hunter-gatherer, farmer
and fisher subsistence in PRJEB27005, and high-fibre and fermented food from
processed food in PRJNA400332, 107 samples between them. PRJNA1139951 records
its trial arms, cowpea, common bean and corn-soy blend control, for 47
samples. PRJEB2079 describes a sorghum, millet and black-eyed pea diet for 14.
Breastfeeding is "breast milk" for 85 samples of PRJEB15633.""")}

{wrap(f"""The second is that the largest dietary intervention in the African
record does not record its intervention. PRJEB24771 is a randomised trial of
common beans and cowpeas in 2,313 samples, and its only diet field is
`supplementaryfeedingprogram_is_childon`, false for 2,300 of them. Which arm a
child was in exists in the paper and not in the archive, so the trial is
unusable as a trial by anyone who did not run it.""")}

{wrap(f"""The third is that most diet *tags* come from sixteen American Gut
samples that happen to be African, which contribute fifteen
`specialized_diet_*` questions on kosher, halaal, paleo, FODMAP and raw food
observance, answered "no" or "false" nearly throughout. The archive's diet
vocabulary is therefore shaped by the dietary preoccupations of a questionnaire
designed elsewhere, while the diets actually eaten by the populations under
study are recorded in free text, in whatever words the submitter chose, for a
few hundred specimens.""")}

### Diets mentioned in the papers

{wrap(f"""{n_diet_papers} studies describe a dietary intervention or contrast
in their text without treating it as a drug exposure. The largest of them is
the bean and cowpea trial above. As with drugs, the paper names the contrast
and the sample record usually does not.""" if n_diet_papers else
"""No dietary interventions were flagged separately from drug exposures in
the reading pass.""")}

| Study | Samples in archive | Diet named in the paper | Named in sample fields? |
| --- | ---: | --- | --- |
{paper_diets if paper_diets else "| — | — | — | — |"}

### Findings on medication and diet

{wrap(f"""1. **Coverage is not exposure.** {m_any:,} samples ({share(m_any)})
carry a medication-looking field, but {m.get('denied', 0):,} of them deny
taking anything and {m.get('not an answer', 0):,} answer a different question.
True affirmed exposure is {m.get('affirmed', 0):,} samples
({share(m.get('affirmed', 0))}).""")}

{wrap(f"""2. **A named drug is rare; a written drug is almost absent.** A
substance can be identified for {named:,} samples, almost always because the
*tag* named it in advance. Only {written:,} samples ({share(written)}) have a
drug written into a value, and 93 of those 94 are one Ghanaian HIV cohort's ART
regimens. The free-text pharmacology of the African gut metagenome record is
essentially one cohort.""")}

{wrap(f"""3. **The drug classes this paper needs are not in the archive.**
Absent: {', '.join(absent)}. The {n_drug_papers} studies whose abstracts relate
a drug to an outcome leave the exposure in the paper: only
{check.get('any', 0)} of them record medication in a sample field.""")}

{wrap(f"""4. **Diet is recorded for the wrong reasons.** {d.get('affirmed', 0):,}
samples state what was eaten. The contrasts that make African cohorts
scientifically valuable (hunter-gatherer / farmer / fisher; high-fibre and
fermented food; legume trial arms) are a few dozen samples each. The largest
African diet trial (PRJEB24771, 2,313 samples) does not record which arm a
child was in. Most diet *tags* are American Gut specialised-diet checkboxes on
sixteen African samples, answered mostly "no".""")}

{wrap("""5. **The conclusion for reuse is the same for both.** Cohorts with
drug or diet contrast exist in the literature. The arm, the molecule and the
meal are usually not in the sample record, so a reuser who did not run the
study cannot recover them from the archive.""")}
{EXPOSURE_END}
"""

    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        path.write_text(section)
        return
    path.write_text(splice(path.read_text(), section.strip(),
                           EXPOSURE_START, EXPOSURE_END))


def write_latex(summary: dict, check: dict) -> None:
    total = summary["total_samples"]
    m, d = summary["medication"], summary["diet"]

    def num(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    def pct(x: int, dp: int = 2) -> str:
        return f"{x / total * 100:.{dp}f}\\%"

    macros = {
        "enaMedFields": num(sum(m.values())),
        "enaMedFieldsPct": pct(sum(m.values())),
        "enaMedAffirmed": num(m.get("affirmed", 0)),
        "enaMedAffirmedPct": pct(m.get("affirmed", 0)),
        "enaMedDenied": num(m.get("denied", 0)),
        "enaMedNotAnAnswer": num(m.get("not an answer", 0)),
        "enaDrugNamed": num(summary["named_samples"]),
        "enaDrugNamedPct": pct(summary["named_samples"]),
        "enaDrugWritten": num(summary["written_samples"]),
        "enaDrugWrittenPct": pct(summary["written_samples"]),
        "enaDrugSpecific": num(summary["specific_samples"]),
        "enaDrugSpecificPct": pct(summary["specific_samples"]),
        "enaDrugDistinct": str(len(summary["substances"])),
        "enaDietFields": num(sum(d.values())),
        "enaDietValued": num(d.get("affirmed", 0)),
        "enaDietValuedPct": pct(d.get("affirmed", 0)),
        "enaDrugStudies": str(check.get("studies", 0)),
        "enaDrugStudiesWithField": str(check.get("any", 0)),
        "enaDrugStudiesNamed": str(check.get("named", 0)),
    }
    lines = ["% Generated by scripts/ena_exposures.py. Do not edit by hand.",
             "% What the drug and the diet actually were, per sample.",
             ""]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (REPO / "ena_exposures.tex").write_text("\n".join(lines) + "\n")


def reconcile(summary: dict) -> str:
    """Check this pass against the boolean it is refining.

    Every sample ena_metadata.py counts as recording medication should appear
    here under some verdict other than absent, because both read the same
    cache with the same null rules. A drift means one of the two has changed
    its mind about what counts, and the coverage figures in this document
    would then disagree with each other.
    """
    path = DATA / "ena_africa_strata.json"
    if not path.exists():
        return ""
    expected = json.loads(path.read_text()).get("medication_samples")
    if expected is None:
        return ""
    got = sum(n for state, n in summary["medication"].items()
              if state != "absent")
    if got == expected:
        return f"  reconciles with ena_metadata.py: {got:,} samples"
    return (f"  WARNING: {got:,} samples with a medication verdict, but "
            f"ena_metadata.py reports {expected:,}")


def stage_share(stratum: str, stage: str) -> str | None:
    path = DATA / "ena_method_stages.csv"
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["stratum"] == stratum and row["stage"] == stage:
                return f"{float(row['share']):.1%}"
    return None


def write_conclusions(summary: dict, check: dict) -> None:
    """Pull the secondary analyses into one conclusions section.

    Medication, diet, labelling effort and the reading pass each own a
    section above. A reader who stops after the summary never sees them, and a
    reader who reads every section still has to synthesise. This block does
    that synthesis and is regenerated with the exposures pass so the numbers
    cannot drift from the tables they summarise.
    """
    wrap = lambda s: textwrap.fill(" ".join(s.split()), width=88,
                                   break_on_hyphens=False)
    total = summary["total_samples"]
    m, d = summary["medication"], summary["diet"]
    m_any = sum(m.values())
    named, written = summary["named_samples"], summary["written_samples"]
    share = lambda n: f"{n / total:.2%}"
    absent = [k for k, found in summary["wanted"].items() if not found]

    sex_xml = stage_share("sex", "XML only")
    sex_titles = stage_share("sex", "+ titles")
    sex_abs = stage_share("sex", "+ descriptions and abstracts")
    sex_read = stage_share("sex", "+ reading the paper")
    dis_xml = stage_share("disease", "XML only")
    dis_titles = stage_share("disease", "+ titles")
    dis_abs = stage_share("disease", "+ descriptions and abstracts")
    dis_read = stage_share("disease", "+ reading the paper")

    stages = ""
    if sex_xml and dis_xml:
        stages = wrap(f"""**Labelling effort is stratum-dependent.** Sex is
almost entirely a structured field: XML alone reaches {sex_xml}, titles take
it to {sex_titles}, abstracts to {sex_abs}, and reading the paper only to
{sex_read}. Disease is the opposite: XML {dis_xml}, titles {dis_titles},
abstracts {dis_abs}, reading {dis_read}. A methods claim that "we recovered
metadata from abstracts" is true for disease and almost empty for sex; the
effort tables under each stratum are where that difference is measured.""")

    agreement = ""
    path = DATA / "ena_label_agreement.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        sex_v = Counter(r["sex_verdict"] for r in rows)
        dis_v = Counter(r["disease_verdict"] for r in rows)
        agreement = wrap(f"""**The two labelling methods are complementary, not
ranked.** For sex, patterns-only ({sex_v.get('patterns only', 0)} studies)
outnumber reading-only ({sex_v.get('reading only', 0)}), because sex lives in
a sample field that abstracts omit. For disease, reading recovers most of what
patterns miss ({dis_v.get('reading only', 0)} reading-only against
{dis_v.get('patterns only', 0)} patterns-only), and both agree that no African
study is an IBD cohort and that the same six studies are cancer.""")

    parts = [
        CONCLUSIONS_START,
        "## Conclusions from the secondary analyses",
        wrap("""The counts at the top of this document say how much African gut
metagenome data exists. The sections that follow ask whether it is usable for
the clinical questions this paper turns on. The conclusions below survive every
route, every method and every check."""),
        wrap(f"""**1. Medication coverage overstates pharmacology.**
{m_any:,} samples ({share(m_any)}) carry a medication-looking field.
{m.get('denied', 0):,} of them deny taking anything, and
{m.get('not an answer', 0):,} answer a different question (age group, clinic
name, nurse). Affirmed exposure is {m.get('affirmed', 0):,} samples
({share(m.get('affirmed', 0))}). A denial is useful metadata; it is not a drug
exposure, and reporting the coverage figure as if it were overstates the
pharmacology fourfold."""),
        wrap(f"""**2. The molecule is almost never written down.** A substance
can be identified for {named:,} samples, usually because a questionnaire tag
named it in advance (`medication_child_metronidazole=true`). Only {written:,}
samples ({share(written)}) have a drug written into a value rather than
ticked, and 93 of those 94 are one Ghanaian HIV cohort's ART regimens
(TDF/3TC/EFV and close variants). Against the classes this paper's argument
needs, the record is empty: {', '.join(absent)}."""),
        wrap(f"""**3. Drug-outcome cohorts exist in the literature and vanish in
the archive.** Reading the abstracts finds {check.get('studies', 0)} African
studies that relate a drug to an outcome (vaccines, ART, mass drug
administration, a metformin subgroup, an azathioprine dose). Only
{check.get('any', 0)} of those {check.get('studies', 0)} record any medication
in a sample field. The arm assignment lives in the paper; a reuser who queries
the archive cannot recover it."""),
        wrap(f"""**4. Diet is the same story with a different vocabulary.**
{d.get('affirmed', 0):,} samples state what was eaten. The contrasts that make
African cohorts scientifically valuable — hunter-gatherer / farmer / fisher
subsistence, high-fibre and fermented food, cowpea and common-bean trial arms —
are a few dozen samples each. The largest African diet trial in the record
(PRJEB24771, 2,313 samples) does not record which arm a child was in. Most diet
*tags* are specialised-diet checkboxes from sixteen American Gut samples that
happen to be African, answered mostly "no". The diets people actually ate are
in free text; the archive's diet schema was designed elsewhere."""),
    ]
    if stages:
        parts.append("**5. " + stages[2:])  # stages already starts with **
    if agreement:
        # agreement already bold-leads; number it as 6
        parts.append("**6. " + agreement[2:])
    parts.append(wrap("""**Bottom line for the paper.** Africa's public gut
metagenome record is large enough to describe composition and too thin to
support the clinical AI claims that need a drug, a diet arm, a graded toxicity
outcome, or an adult treated for IBD or cancer. The missing information is often
written in a paper and not in a field. That is a curation problem and a
data-generation problem at once, and neither is solved by counting how many
African samples exist."""))
    parts.append(CONCLUSIONS_END)

    block = "\n\n".join(parts)
    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        raise SystemExit("ENA_FINDINGS.md missing. Run scripts/ena_survey.py.")
    from ena_survey import PROVENANCE_START
    document = path.read_text()
    # Drop any previous conclusions block so a misplaced first insert (after
    # provenance) can be relocated without leaving a duplicate.
    if CONCLUSIONS_START in document and CONCLUSIONS_END in document:
        document = (document[:document.index(CONCLUSIONS_START)].rstrip()
                    + "\n\n"
                    + document[document.index(CONCLUSIONS_END)
                               + len(CONCLUSIONS_END):].lstrip())
    if PROVENANCE_START in document:
        i = document.index(PROVENANCE_START)
        document = (document[:i].rstrip() + "\n\n" + block + "\n\n"
                    + document[i:])
    else:
        document = document.rstrip() + "\n\n" + block + "\n"
    path.write_text(document)


def report(summary: dict, check: dict) -> None:
    total = summary["total_samples"]
    print("=" * 70)
    print(f"MEDICATION AND DIET VALUES, {total:,} AFRICAN SAMPLES")
    print("=" * 70)
    for concept in ("medication", "diet"):
        print(f"  {concept}:")
        for state, n in sorted(summary[concept].items(),
                               key=lambda kv: -kv[1]):
            print(f"      {state:<16}{n:>7,}  {n / total:>7.2%}")
    line = reconcile(summary)
    if line:
        print(f"\n{line}")
    print(f"\n  substance identifiable: {summary['named_samples']:,} "
          f"({summary['named_samples'] / total:.2%})")
    print(f"  drug written as a value: {summary['written_samples']:,} "
          f"({summary['written_samples'] / total:.2%})")
    print(f"  distinct substances: {len(summary['substances'])}")
    for sub, n in summary["substances"].items():
        print(f"      {sub:<32}{n:>6,}")
    print("\n  classes the paper needs:")
    for label, found in summary["wanted"].items():
        print(f"      {'present' if found else 'ABSENT ':<9}{label}")
    if check:
        print(f"\n  studies whose text relates a drug to an outcome: "
              f"{check['studies']}")
        print(f"      with any medication field:  {check['any']}")
        print(f"      naming the drug in a field: {check['named']}")
    print("\nwrote the exposures section of ENA_FINDINGS.md, ena_exposures.tex,")
    print("      the conclusions section, data/ena_medication_values.csv,")
    print("      data/ena_diet_values.csv, data/ena_exposure_studies.csv,")
    print("      data/ena_paper_mentions.csv, data/ena_exposures.json\n")


def main() -> None:
    rows, per_sample = read()
    # Denominator is every African sample, not the ones carrying an exposure
    # field. The share of the archive that records a drug is the point.
    path = DATA / "ena_summary.json"
    total = (json.loads(path.read_text())["africa_samples"] if path.exists()
             else len(per_sample))
    med, diet = aggregate(rows["medication"]), aggregate(rows["diet"])
    summary = summarise(per_sample, total)
    check = cross_check(per_sample)
    mentions = paper_mentions(per_sample)
    write_csv("ena_medication_values.csv", med)
    write_csv("ena_diet_values.csv", diet)
    write_study_csv(summary)
    if mentions["drugs"] or mentions["diets"]:
        write_csv("ena_paper_mentions.csv", [
            {"kind": "drug", **{k: r[k] for k in
                                ("study", "samples", "mention",
                                 "in_sample_fields")}}
            for r in mentions["drugs"]
        ] + [
            {"kind": "diet", **{k: r[k] for k in
                                ("study", "samples", "mention",
                                 "in_sample_fields")}}
            for r in mentions["diets"]
        ])
    # The executive summary at the top of ENA_FINDINGS.md is written by
    # ena_metadata.py, which runs before this and cannot recompute any of it.
    # Publishing the numbers lets that summary quote them when they exist and
    # stay quiet when they do not, so the scripts remain order-independent.
    (DATA / "ena_exposures.json").write_text(
        json.dumps({**summary, "drug_studies": check,
                    "paper_mentions": {
                        "drugs": mentions["drugs"],
                        "diets": mentions["diets"],
                    }}, indent=1))
    markdown(summary, med, diet, check, mentions)
    write_conclusions(summary, check)
    write_latex(summary, check)
    refresh_summary()
    report(summary, check)


if __name__ == "__main__":
    main()
