#!/usr/bin/env python3
"""Set the reading pass against the pattern-matching pass.

    python scripts/compare_labels.py

Two independent passes have now labelled the same 133 African studies. One is
``ena_metadata.py``: regular expressions over submitter attributes, sample
titles and study text, with a cohort-context guard. The other is
``data/ena_agent_labels.json``: an agent reading ``ena_study_dossier.md`` study
by study and judging what each cohort is.

Neither is ground truth, so this does not score one against the other. It
separates the four ways they can relate, because each means something
different for anyone reusing the archive:

  agree              both reached the same label
  differ             both committed, and they disagree; one is wrong
  reading only       the text supports a label the patterns did not reach
  patterns only      the patterns asserted a label the text does not support

"reading only" measures what is legible to a careful reader but not to a
scraper: the ceiling on curation by machine over this archive. "differ" and
"patterns only" measure where a scraper would mislead a model trained on it.

Outputs:

  data/ena_label_agreement.csv   every study, both label sets, and the verdict
  the agreement section of ENA_FINDINGS.md
  ena_agent.tex                  macros for the numbers

Only the Python standard library is required.
"""

from __future__ import annotations

import csv
import json
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_metadata import refresh_summary, splice
from ena_survey import DATA, REPO

AGREEMENT_START = "<!-- begin: agent agreement (scripts/compare_labels.py) -->"
AGREEMENT_END = "<!-- end: agent agreement -->"

# The value each pass uses for "nothing to say". Comparing labels without
# separating these from real labels would count two silences as agreement.
BLANK = {
    "disease": {"unrecorded", "unknown", "none reported", ""},
    "age": {"unknown", ""},
    "sex": {"unknown", ""},
    "setting": {"unrecorded", "unknown", ""},
}

CONCEPTS = ("disease", "age", "sex", "setting")

# The heuristic reports "healthy or control" for a cohort it believes has no
# condition, which is a claim, not a silence. Kept as a label on both sides.
EQUIVALENT = {
    ("peri-urban", "urban"),
    ("traditional", "rural"),
}


def same(concept: str, a: str, b: str) -> bool:
    if a == b:
        return True
    return concept == "setting" and ((a, b) in EQUIVALENT or (b, a) in EQUIVALENT)


def load() -> tuple[list[dict], dict[str, dict]]:
    path = DATA / "ena_agent_labels.json"
    if not path.exists():
        raise SystemExit(f"{path} missing.")
    agent = {r["study"]: r for r in json.loads(path.read_text())["labels"]}

    path = DATA / "ena_africa_study_profile.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_metadata.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        heuristic = list(csv.DictReader(handle))

    missing = {r["study_accession"] for r in heuristic} - set(agent)
    if missing:
        print(f"warning: {len(missing)} studies unlabelled by the reading pass")
    return heuristic, agent


def abstracts() -> dict[str, dict[str, str]]:
    path = DATA / "ena_study_abstracts.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {r["study_accession"]: r for r in csv.DictReader(handle)}


def verdict(concept: str, mine: str, theirs: str) -> str:
    blank = BLANK[concept]
    mine_blank, theirs_blank = mine in blank, theirs in blank
    if mine_blank and theirs_blank:
        return "neither"
    if theirs_blank:
        return "reading only"
    if mine_blank:
        return "patterns only"
    return "agree" if same(concept, mine, theirs) else "differ"


def compare(heuristic: list[dict], agent: dict[str, dict]) -> dict:
    counts = {c: Counter() for c in CONCEPTS}
    weighted = {c: Counter() for c in CONCEPTS}
    rows: list[dict] = []
    drug = Counter()
    drug_studies: list[tuple[str, int, str]] = []
    confusion: dict[str, Counter] = defaultdict(Counter)

    for row in heuristic:
        acc = row["study_accession"]
        mine = agent.get(acc)
        if not mine:
            continue
        samples = int(row["samples"] or 0)
        out = {"study_accession": acc, "samples": samples,
               "title": row["title"][:90]}
        for concept in CONCEPTS:
            theirs, ours = row[concept], mine[concept]
            call = verdict(concept, ours, theirs)
            counts[concept][call] += 1
            weighted[concept][call] += samples
            if call == "differ":
                confusion[concept][f"{theirs} -> {ours}"] += 1
            out[f"{concept}_patterns"] = theirs
            out[f"{concept}_reading"] = ours
            out[f"{concept}_verdict"] = call

        theirs = row["drug_outcome_mentioned"] == "yes"
        ours = mine["treatment"] == "yes"
        drug["both" if theirs and ours else
              "reading only" if ours else
              "patterns only" if theirs else "neither"] += 1
        if ours and not theirs:
            drug_studies.append((acc, samples, mine["treatment_detail"]))
        out["treatment_patterns"] = "yes" if theirs else "no"
        out["treatment_reading"] = "yes" if ours else "no"
        out["flags"] = mine["flags"]
        out["paper_matches_cohort"] = mine["paper_matches_cohort"]
        out["confidence"] = mine["confidence"]
        rows.append(out)

    return {"counts": counts, "weighted": weighted, "rows": rows,
            "drug": drug, "drug_studies": drug_studies,
            "direction": direction(rows),
            "confusion": {k: dict(v.most_common()) for k, v in confusion.items()}}


def direction(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Split the disease disagreements by which way they run.

    A disagreement is not one kind of error. Reading a condition into a cohort
    the patterns called healthy, and reading health into one the patterns
    called diseased, fail differently: the first hides patients among
    controls, the second manufactures patients out of a background mention.
    Both corrupt a case-control split, and only the first inflates an
    apparent healthy baseline.
    """
    differ = [r for r in rows if r["disease_verdict"] == "differ"]
    groups = {
        "healthy to disease": [r for r in differ
                               if r["disease_patterns"] == "healthy or control"],
        "disease to healthy": [r for r in differ
                               if r["disease_reading"] == "healthy or control"
                               and r["disease_patterns"] != "healthy or control"],
    }
    groups["disease to another disease"] = [
        r for r in differ
        if r not in groups["healthy to disease"]
        and r not in groups["disease to healthy"]]
    return {k: {"studies": len(v),
                "samples": sum(r["samples"] for r in v),
                "accessions": ", ".join(r["study_accession"] for r in v)}
            for k, v in groups.items()}


def provenance(agent: dict[str, dict], meta: dict[str, dict]) -> dict:
    routes = Counter(r["abstract_source"] for r in meta.values())
    with_text = sum(1 for r in meta.values() if r["abstract"])
    match = Counter(r["paper_matches_cohort"] for r in agent.values())
    basis = Counter(r["basis"] for r in agent.values())
    confidence = Counter(r["confidence"] for r in agent.values())
    flags = Counter(f for r in agent.values() for f in
                    (r["flags"].split(", ") if r["flags"] else []))
    # A wrong cohort is only importable when there is an abstract to import.
    linked = [r for r in agent.values()
              if r["paper_matches_cohort"] in {"yes", "partly", "no"}]
    wrong = [r for r in linked if r["paper_matches_cohort"] == "no"]
    return {"routes": dict(routes.most_common()), "with_text": with_text,
            "total": len(meta), "match": dict(match.most_common()),
            "basis": dict(basis.most_common()),
            "confidence": dict(confidence.most_common()),
            "flags": dict(flags.most_common()),
            "linked": len(linked), "wrong_cohort": len(wrong),
            "wrong_share": len(wrong) / len(linked) if linked else 0.0}


def write_csv(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: -r["samples"])
    with open(DATA / "ena_label_agreement.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(counts: dict[str, Counter], total: int) -> str:
    order = ("agree", "differ", "reading only", "patterns only", "neither")
    lines = [
        "| Field | Agree | Differ | Reading only | Patterns only | Neither |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for concept in CONCEPTS:
        c = counts[concept]
        lines.append("| " + " | ".join(
            [concept, *(str(c[k]) for k in order)]) + " |")
    return "\n".join(lines)


def markdown(result: dict, prov: dict, agent: dict[str, dict]) -> None:
    wrap = lambda s: textwrap.fill(" ".join(s.split()), width=88)
    total = len(result["rows"])
    counts, drug, way = result["counts"], result["drug"], result["direction"]

    gaps = [r for r in agent.values() if "taxonomy gap" in r["flags"]]
    drug_rows = sorted(result["drug_studies"], key=lambda t: -t[1])
    drug_samples = sum(n for _, n, _ in drug_rows)

    disease, age = counts["disease"], counts["age"]
    setting, sex = counts["setting"], counts["sex"]
    covered = lambda c: (total - c["neither"] - c["patterns only"]) / total
    asserted = lambda c: (c["agree"] + c["differ"] + c["patterns only"]) / total

    section = f"""{AGREEMENT_START}
## The second labelling method: reading the papers

{wrap(f"""Everything above comes from patterns: regular expressions over
submitter attributes, sample titles and study text. This section is a second,
independent pass over the same {total} studies in which an agent read each one
and judged what the cohort is. The evidence it read is in
`data/ena_study_dossier.md`, its labels are in `data/ena_agent_labels.json`,
and the study-by-study comparison is in `data/ena_label_agreement.csv`.
Neither pass is ground truth, so nothing here scores one against the other.
The point is what the two passes disagree about, because that is where anyone
reusing this archive by machine is being misled.""")}

### Finding the papers at all

{wrap(f"""Reading requires text, and the title matching used earlier found a
publication for only 44 of {prov['total']} studies. Europe PMC indexes the
accessions a paper cites, so the question can be inverted: rather than
guessing which paper has a similar title, ask which paper names PRJNA986115.
The answer is authoritative, because the paper itself declares the dataset,
and it raises coverage to {prov['with_text']} of {prov['total']} studies
({prov['with_text'] / prov['total']:.0%}). Every remaining study still carries
a submitter description, so none was judged on nothing at all.""")}

{chr(10).join(f"- {route}: {n}" for route, n in prov['routes'].items())}

{wrap(f"""Citation is not authorship, and that is the trap in this route. Of
the {prov['linked']} studies with a linked paper, {prov['wrong_cohort']}
({prov['wrong_share']:.0%}) had a top hit describing a different cohort from
the one the accession holds, because the citing paper had reused the data.
PRJEB24771 is a randomised trial of beans and cowpeas in rural Malawian
children, and the paper citing it formulates a bacterial growth medium.
PRJNA1139951 is about undernutrition in sub-Saharan toddlers, and the paper
matched to it is about mosquito viromes. Ranking candidates by word overlap
with the submitter's own
description recovers the study of record in most cases, but a pipeline that
takes the first hit and trusts it will import the wrong participants, the
wrong country and the wrong disease roughly one time in ten.""")}

### Where the two passes agree and diverge

{table(counts, total)}

{wrap(f"""Silence on one side dominates, as expected: the patterns leave
disease unrecorded for {disease['reading only']} studies whose text states the
condition plainly, age unknown for {age['reading only']}, and setting
unrecorded for {setting['reading only']}. Reading lifts disease coverage from
{asserted(disease):.0%} to {covered(disease):.0%} of studies and age from
{asserted(age):.0%} to {covered(age):.0%}. None of that information was
missing from the archive. It was merely not in a field.""")}

{wrap(f"""Two results cut against the assumption that reading is simply
better. The first is sex, where the patterns win {sex['patterns only']} to
{sex['reading only']}: sex is recorded per sample as a structured attribute
and almost never stated in an abstract, so the channel that carries it is the
one prose cannot see. The two routes are complementary rather than ranked, and
even together they leave {sex['neither']} of {total} studies with no sex
information at all. The second is that {sum(counts[c]['differ'] for c in CONCEPTS)}
study-fields are ones where both passes committed and they contradict each
other, which is a different and worse problem than a blank field.""")}

### The disease disagreements run both ways

{wrap(f"""Disease is where the two passes collide: {disease['differ']} studies
of {total}. Splitting them by direction shows three distinct failures rather
than one noisy boundary.""")}

| Direction | Studies | Samples | Accessions |
| --- | --- | --- | --- |
{chr(10).join(f"| {name} | {d['studies']} | {d['samples']:,} | {d['accessions']} |"
              for name, d in way.items())}

{wrap(f"""The first row is the dangerous one. In {way['healthy to disease']['studies']}
studies holding {way['healthy to disease']['samples']:,} samples, the patterns
report a healthy or control cohort where the text describes patients: a
randomised trial in stunted Malawian children (PRJEB24771), a
balanced-energy-protein supplementation trial in Burkina Faso
(PRJNA1113165), three helminth-infection cohorts, an atopic dermatitis
metagenome (PRJEB101120), an autism spectrum disorder multi-omics study
(PRJNA746094) and a lupus cohort on azathioprine and cyclophosphamide
(PRJNA1038719). A blank disease field is merely unusable; a wrong one that
says healthy will be pooled into a reference baseline, and
{way['healthy to disease']['samples']:,} samples is large enough to move
whatever that baseline is used to calibrate.""")}

{wrap(f"""The second row is the mirror image and the reason the cohort-context
guard exists at all. In {way['disease to healthy']['studies']} studies the
patterns manufacture a condition out of a passing mention: PRJNA1029329
documents the microbiome of the Namibian Juhoansi and is tagged tuberculosis;
PRJNA681600 studies Blastocystis carriage and is tagged diabetes; PRJEB2079 is
the Burkina Faso and Italy diet comparison and is tagged malnutrition. The
third row, {way['disease to another disease']['studies']} studies, is mostly
the archive's own coarseness: "other infection" standing in for a named
enteric pathogen, or a helminth cohort read as generic infection.""")}

{wrap(f"""Setting fails in a fourth way. All {setting['differ']} disagreements
are a multi-site study collapsed to one site, because the first matching
attribute wins: PRJEB40733 profiles a rural and an urban South African
community, PRJNA899851 spans Dakar and rural Senegal, and both are recorded as
a single setting. The rural-urban contrast is precisely the covariate those
studies were built to measure, and the extraction step deletes it.""")}

### The drug-exposed cohorts the patterns do not see

{wrap(f"""The largest single divergence is drug exposure, and it runs one way.
The patterns flag {drug['patterns only'] + drug['both']} studies as relating a
treatment to an outcome. Reading finds {drug['both'] + drug['reading only']},
of which {drug['reading only']} are invisible to the patterns, together
holding {drug_samples:,} samples. The vocabulary is the reason: it was built
from oncology language, chemotherapy, toxicity and dose reduction, and these
cohorts are described in the language of vaccine trials, antiretroviral
therapy and mass drug administration instead.""")}

| Study | Samples | What the drug exposure is |
| --- | --- | --- |
{chr(10).join(f"| {acc} | {n:,} | {detail} |" for acc, n, detail in drug_rows)}

{wrap(f"""This qualifies the claim the earlier sections support. Africa is not
short of cohorts in which a drug and the microbiome are observed together: a
three-arm anthelmintic trial comparing albendazole, ivermectin-albendazole and
moxidectin-albendazole (PRJNA1249224), 48 weeks of azithromycin against
placebo with effects persisting six months (PRJNA1222290), azithromycin in
labour with follow-up to age three (PRJNA1129542), a four-arm drug trial in
complicated malnutrition (PRJEB94105), metformin and glimepiride subgroups
(PRJNA588353), and one study whose stated purpose is pharmacomicrobiomics,
measuring microbial azoreductase activity per participant as a proxy for
prodrug activation (PRJNA702535). What is missing is not the design. It is
scale, breadth of drug class and discoverability: PRJNA702535 has 16 samples,
the therapeutic areas are almost entirely anti-infective, and none of these
cohorts can be found by querying the archive, only by reading it.""")}

### Conditions the vocabulary cannot express

{wrap(f"""Reading found {len(gaps)} studies whose condition has no slot in the
disease vocabulary used throughout this document, which was itself derived
from the categories the archive suggests. They are not edge cases: konzo, an
upper motor neuron disease of cyanogenic cassava diet (PRJNA752006, 180
samples); atopic dermatitis in adults and in toddlers (PRJEB101120,
PRJNA356629); autism spectrum disorder (PRJNA746094); systemic lupus
erythematosus, with azathioprine, cyclophosphamide and prednisolone dose each
associated with distinct taxa (PRJNA1038719); hypertension (PRJEB98463); and
infant neurodevelopment measured by visual evoked potential (PRJNA1128723).
Any fixed category list applied to this archive discards them silently, and a
model trained on those categories treats the patients as unlabelled rather
than as different.""")}

### What reading gets wrong, and where both passes fail

{wrap("""The reading pass has its own failure modes, and three cases are worth
recording because no amount of text mining resolves them.""")}

- {wrap("""PRJNA986175 is the one study the patterns flag for treatment
  outcome and reading does not. Its description contains the word
  chemotherapy, but as an inclusion criterion, FOLFOX chemotherapy-naive,
  which is the opposite of a treatment outcome. The patterns are wrong; so
  would any reader be who matched on the word alone.""").strip()}
- {wrap("""PRJEB5482 is titled for malnourished Bangladeshi children and its
  abstract describes an urban slum in Dhaka, yet its 47 samples are
  country-tagged Malawi. The structured field and the prose contradict each
  other and neither pass can adjudicate.""").strip()}
- {wrap("""Four studies are not what the query asked for at all: PRJNA413356
  is Mycobacterium tuberculosis isolate genome sequencing rather than a gut
  microbiome, PRJEB81733 and PRJNA1422631 are mouse experiments with a human
  sampling arm, and PRJNA1480049 is a rat and human feeding trial. They pass
  every filter in the survey above because their sample metadata says human
  gut metagenome.""").strip()}

{wrap(f"""The reading pass also declares its own uncertainty rather than
hiding it. It based {prov['basis'].get('abstract', 0)} labels on a linked
abstract, {prov['basis'].get('description', 0)} on the submitter description
alone and {prov['basis'].get('title', 0)} on a title, and rates
{prov['confidence'].get('high', 0)} of {total} labels high confidence,
{prov['confidence'].get('medium', 0)} medium and
{prov['confidence'].get('low', 0)} low. The low-confidence cases are studies
whose entire description is a fragment: PRJEB98463 reads "Congo
hypertension", PRJNA1111117 reads "diffrentiate between natural and
artificial fed probiotic". That is the floor of the method, and it is the same
floor a curator would hit, because there is nothing else written down.""")}
{AGREEMENT_END}
"""

    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        path.write_text(section)
        return
    path.write_text(splice(path.read_text(), section.strip(),
                           AGREEMENT_START, AGREEMENT_END))


def write_latex(result: dict, prov: dict, agent: dict[str, dict]) -> None:
    total = len(result["rows"])
    counts, drug, way = result["counts"], result["drug"], result["direction"]
    disease = counts["disease"]

    def pct(x: float) -> str:
        return f"{x * 100:.0f}\\%"

    def num(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    macros = {
        "enaAgentStudies": str(total),
        "enaAgentWithText": str(prov["with_text"]),
        "enaAgentTextShare": pct(prov["with_text"] / prov["total"]),
        "enaAgentCited": str(prov["routes"].get("accession cited", 0)),
        "enaAgentWrongCohort": str(prov["wrong_cohort"]),
        "enaAgentWrongShare": pct(prov["wrong_share"]),
        "enaAgentDiffer": str(sum(counts[c]["differ"] for c in CONCEPTS)),
        "enaAgentFields": str(4 * total),
        "enaAgentDiseaseDiffer": str(disease["differ"]),
        "enaAgentDiseaseGained": str(disease["reading only"]),
        "enaAgentSettingGained": str(counts["setting"]["reading only"]),
        "enaAgentAgeGained": str(counts["age"]["reading only"]),
        "enaAgentSexPatterns": str(counts["sex"]["patterns only"]),
        "enaAgentSexReading": str(counts["sex"]["reading only"]),
        "enaAgentSexNeither": str(counts["sex"]["neither"]),
        "enaAgentDiseaseBefore":
            pct((disease["agree"] + disease["differ"]
                 + disease["patterns only"]) / total),
        "enaAgentDiseaseAfter":
            pct((total - disease["neither"] - disease["patterns only"]) / total),
        "enaAgentFalseHealthy": str(way["healthy to disease"]["studies"]),
        "enaAgentFalseHealthySamples": num(way["healthy to disease"]["samples"]),
        "enaAgentFalseDisease": str(way["disease to healthy"]["studies"]),
        "enaAgentDrugPatterns": str(drug["patterns only"] + drug["both"]),
        "enaAgentDrugReading": str(drug["both"] + drug["reading only"]),
        "enaAgentDrugGained": str(drug["reading only"]),
        "enaAgentDrugGainedSamples": num(
            sum(n for _, n, _ in result["drug_studies"])),
        "enaAgentTaxonomyGaps": str(sum(
            1 for r in agent.values() if "taxonomy gap" in r["flags"])),
        "enaAgentHighConfidence": str(prov["confidence"].get("high", 0)),
    }
    lines = ["% Generated by scripts/compare_labels.py. Do not edit by hand.",
             "% The reading pass over study abstracts, against the pattern pass.",
             ""]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (REPO / "ena_agent.tex").write_text("\n".join(lines) + "\n")


def report(result: dict, prov: dict) -> None:
    total = len(result["rows"])
    print("=" * 70)
    print(f"READING PASS AGAINST PATTERN PASS, {total} STUDIES")
    print("=" * 70)
    print(f"  text found for {prov['with_text']}/{prov['total']} studies "
          f"({prov['with_text'] / prov['total']:.0%})")
    print(f"  linked paper describes another cohort: {prov['wrong_cohort']}"
          f"/{prov['linked']} ({prov['wrong_share']:.0%})\n")
    header = f"  {'field':<9}" + "".join(
        f"{k:>15}" for k in ("agree", "differ", "reading only",
                             "patterns only", "neither"))
    print(header)
    for concept in CONCEPTS:
        c = result["counts"][concept]
        print(f"  {concept:<9}" + "".join(
            f"{c[k]:>15}" for k in ("agree", "differ", "reading only",
                                    "patterns only", "neither")))
    print(f"\n  drug exposure: {result['drug']}")
    for concept, pairs in result["confusion"].items():
        if pairs:
            print(f"\n  {concept} disagreements (patterns -> reading):")
            for pair, n in pairs.items():
                print(f"      {pair}  x{n}")
    print("\nwrote the agreement section of ENA_FINDINGS.md, ena_agent.tex,")
    print("      data/ena_label_agreement.csv\n")


def main() -> None:
    heuristic, agent = load()
    meta = abstracts()
    result = compare(heuristic, agent)
    prov = provenance(agent, meta)
    write_csv(result["rows"])
    markdown(result, prov, agent)
    write_latex(result, prov, agent)
    # The summary at the top of the briefing speaks for both labelling
    # methods, so it has to be rebuilt once this one has had its say.
    refresh_summary()
    report(result, prov)


if __name__ == "__main__":
    main()
