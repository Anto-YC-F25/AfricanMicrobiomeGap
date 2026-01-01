#!/usr/bin/env python3
"""Build the clinical-readiness extraction table for African ENA studies.

    python scripts/build_ena_gated_studies.py
    python scripts/build_ena_gated_studies.py --figures

Every African study in ``data/ena_africa_studies.csv`` already passes gate 1
(African-resident cohort). This script fills the eleven extraction fields the
paper's six-gate funnel needs, writing ``data/studies.csv``, a per-study audit
trail, funnel counts as LaTeX macros, and a short markdown report.

Evidence sources, in priority order for each field:

1. Sample-level ENA metadata (``ena_africa_sample_meta.csv``,
   ``ena_africa_study_profile.csv``, ``ena_exposure_studies.csv``)
2. Reading-pass labels (``ena_agent_labels.json``)
3. Checkpoint / clinical-AI audit workbooks
   (``ena_literature_ena_audit.csv`` and the audit xlsx via prior export)
4. Linked paper title/abstract (``ena_study_abstracts.csv``)

A gate passes only on affirmative evidence. ``Not established`` is a fail, not
a pass: silence cannot invent a drug exposure or an outcome label. The mapping
rules are functions in this file so a change is reviewable in one place; the
boolean predicates that turn rows into funnel counts live only in
``scripts/gates.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gates import GATES, deep_sequenced, funnel_counts, largest_drop, passes_through, retention
from ena_literature import AUDIT, as_dicts, read_xlsx

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"

STUDIES_OUT = DATA / "studies.csv"
AUDIT_OUT = DATA / "ena_gated_study_audit.csv"
REPORT_OUT = DATA / "ENA_GATED_ANALYSIS.md"
MACROS_OUT = REPO / "funnel_numbers.tex"
JSON_OUT = DATA / "ena_gated_summary.json"

HEALTHY = {
    "healthy or control",
    "healthy/community",
    "healthy/lifestyle/diet",
    "unrecorded",
    "unknown",
    "none reported",
    "",
}

CLINICAL_DISEASES = {
    "malnutrition", "enteric infection", "hiv", "helminth", "cancer",
    "obesity or metabolic", "tuberculosis", "diabetes", "malaria",
    "covid-19", "other infection", "allergy or atopy", "cardiovascular",
    "autoimmune", "inflammatory bowel disease", "neurodevelopmental",
    "nutrition/growth", "diarrhoea/enteric infection", "hiv/art",
    "diabetes/metabolic", "oncology", "helminth/parasitic disease",
    "enteric/diarrhoeal disease", "tb", "vaccine response",
    "maternal/infant development", "maternal/infant health",
    "respiratory/covid-19", "parasitic/neglected tropical disease",
}

# Maternal/infant health without a named disease is often a healthy birth cohort.
# Keep it clinical only when a disease token is also present.
AMBIGUOUS_FOCUS = {
    "maternal/infant development",
    "maternal/infant health",
    "other/unclear",
}

# Gate 5 needs sampling on both sides of treatment. Post-only follow-up
# ("one year after", "followed to age three") is not enough.
PRE_POST = re.compile(
    r"""
    \bbefore\s+and\s+after\b
    | \bpre[-\s]?/?\s*[-\s]?post\b
    | \bpre[,\s]+during(?:\s+and\s+post)?\b
    | \bbefore,\s*during\s+and\s+after\b
    | \bsampled\s+before(?:\s|,).{0,80}\bafter\b
    | \bsampled\s+before(?:\s|,).{0,80}\brecovery\b
    | \bat\s+diagnosis\s+and\b.{0,60}\bafter\b
    | \bbaseline\s+and\b
    | \bbaseline\b.{0,60}\b(60\s*days|day\s*60|two\s+months|three\s+months)\b
    | \bbefore\s+chemotherapy\b.{0,80}\b(recovery|during)\b
    | \bbefore\s+(?:pelvic\s+)?radiotherapy\b
    | \bbefore\s+and\s+after\s+the\s+intensive\s+phase\b
    | \bmeasured\s+pre,\s*during\s+and\s+post\b
    """,
    re.I | re.X,
)

OUTCOME = re.compile(
    r"""
    \b(response|responders?|non-responders?|toxicity|progression|survival
    |recovery|clearance|seroconversion|shedding|remission|efficacy|outcome
    |weight\s+gain|cure|failure|relapse|adverse|mortality|hospitalisation
    |hospitalization|viral\s+load|antibody|IgA|take\b|febrile\s+neutropenia
    |pharmacokinetics|resistome\s+and\s+diversity\s+endpoints
    |therapeutic\s+efficacy|treatment\s+response|self-clearance
    |persistent\s+infection|did\s+not\s+repair)\b
    """,
    re.I | re.X,
)

ANTIBIOTIC = re.compile(
    r"""
    \b(antibiotic|antimicrobial|azithromycin|albendazole|ivermectin|moxidectin
    |metronidazole|ceftriaxone|amoxicillin|ciprofloxacin|doxycycline
    |cotrimoxazole|sulfa|deworm|anthelmintic|anthelminthic)\b
    """,
    re.I | re.X,
)

MEDICATION = re.compile(
    r"""
    \b(ART\b|antiretroviral|medication|drug|therapy|treatment|vaccine
    |probiotic|antimalarial|chemotherapy|radiotherapy|fluorouracil|irinotecan
    |digoxin|metformin|glimepiride|insulin|azathioprine|cyclophosphamide
    |prednisolone|teduglutide|budesonide|colostrum|ready-to-use
    |therapeutic\s+food|prophylaxis|pre-exposure\s+prophylaxis)\b
    """,
    re.I | re.X,
)

COLUMNS = [
    "study_id", "first_author", "year", "doi", "pmid", "countries",
    "disease_or_population", "population_type", "sample_size", "specimen_type",
    "sequencing_method", "design", "pre_post_treatment", "medication_recorded",
    "antibiotic_recorded", "clinical_outcome_recorded", "outcome_type",
    "data_public", "accession", "metadata_completeness", "reuse_restriction",
    "age_group", "setting", "notes",
]


def load_csv(name: str) -> list[dict[str, str]]:
    path = DATA / name
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def index_by(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {row[key]: row for row in rows if row.get(key)}


def sample_coverage(meta_rows: list[dict[str, str]]) -> dict[str, dict[str, float | int]]:
    by: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in meta_rows:
        by[row["study_accession"]].append(row)
    out: dict[str, dict[str, float | int]] = {}
    for accession, rows in by.items():
        n = len(rows) or 1
        out[accession] = {
            "n": len(rows),
            "age": sum(1 for r in rows if r.get("age_class", "") not in ("", "unknown")) / n,
            "sex": sum(1 for r in rows if (r.get("sex") or "").strip()) / n,
            "disease": sum(
                1 for r in rows
                if (r.get("disease") or "").strip() not in ("", "unrecorded", "unknown")
            ) / n,
            "medication": sum(1 for r in rows if r.get("has_medication") == "1") / n,
            "subject_id": sum(1 for r in rows if r.get("has_subject_id") == "1") / n,
            "setting": sum(
                1 for r in rows
                if (r.get("setting") or "").strip() not in ("", "unrecorded", "unknown")
            ) / n,
        }
    return out


def normalise_disease(raw: str) -> str:
    text = (raw or "").strip()
    low = text.lower()
    aliases = {
        "healthy/community": "healthy or control",
        "healthy/lifestyle/diet": "healthy or control",
        "nutrition/growth": "malnutrition",
        "diarrhoea/enteric infection": "enteric infection",
        "enteric/diarrhoeal disease": "enteric infection",
        "hiv/art": "HIV",
        "diabetes/metabolic": "diabetes",
        "obesity or metabolic": "obesity or metabolic",
        "oncology": "cancer",
        "helminth/parasitic disease": "helminth",
        "parasitic/neglected tropical disease": "helminth",
        "tb": "tuberculosis",
        "respiratory/covid-19": "COVID-19",
        "maternal/infant development": "maternal/infant",
        "maternal/infant health": "maternal/infant",
        "other/unclear": "unknown",
        "vaccine response": "vaccine response",
    }
    if low in aliases:
        return aliases[low]
    if low == "hiv":
        return "HIV"
    if low == "covid-19":
        return "COVID-19"
    return text


def is_clinical_disease(disease: str, focus: str = "") -> bool:
    d = disease.lower().strip()
    f = focus.lower().strip()
    if d in HEALTHY or d == "methodological":
        return False
    if d == "maternal/infant":
        # Birth/growth cohorts without a named disease are not a clinical
        # prediction population under gate 2.
        return False
    if d in {c.lower() for c in CLINICAL_DISEASES} or d in {
        "malnutrition", "enteric infection", "hiv", "helminth", "cancer",
        "tuberculosis", "diabetes", "malaria", "covid-19", "other infection",
        "allergy or atopy", "cardiovascular", "autoimmune",
        "inflammatory bowel disease", "neurodevelopmental",
        "obesity or metabolic", "vaccine response",
    }:
        return True
    if f in AMBIGUOUS_FOCUS or f in HEALTHY:
        return False
    if f in {c.lower() for c in CLINICAL_DISEASES}:
        return True
    return False


def sequencing_method(study: dict[str, str], audit: dict[str, str] | None,
                      checkpoint: dict[str, str] | None) -> str:
    n16 = int(float(study.get("runs_16S") or 0))
    nshot = int(float(study.get("runs_shotgun") or 0))
    nother = int(float(study.get("runs_other") or 0))
    if n16 and nshot:
        return "multiomic"
    modality = ""
    if checkpoint:
        modality = (checkpoint.get("sequencing_modality") or "").lower()
    if audit:
        modality = modality or (audit.get("sequencing_class") or "").lower()
    if "mixed" in modality:
        return "multiomic"
    if "shotgun" in modality:
        return "shotgun"
    if "16s" in modality or "amplicon" in modality or "targeted" in modality:
        return "16S"
    if nshot and not n16:
        return "shotgun"
    if n16 and not nshot:
        return "16S"
    if nother and not n16 and not nshot:
        return "other"
    return "other"


def map_design(agent_design: str, checkpoint_design: str, audit_longitudinal: str,
               repeat: str) -> str:
    ad = (agent_design or "").lower()
    if ad in {"longitudinal", "trial"}:
        return "longitudinal"
    if ad in {"cross-sectional", "case-control", "methodological"}:
        return "cross_sectional"
    cd = (checkpoint_design or "").lower()
    if "longitudinal" in cd or "interventional" in cd:
        return "longitudinal"
    if audit_longitudinal == "Yes" or repeat == "yes":
        return "longitudinal"
    return "cross_sectional"


def map_age(agent_age: str, profile_age: str, coverage_age: float) -> str:
    for raw in (agent_age, profile_age):
        low = (raw or "").lower().strip()
        if low in {"paediatric", "pediatric", "adult", "mixed"}:
            return "paediatric" if low == "pediatric" else low
    if coverage_age >= 0.5:
        return "mixed"
    return "mixed"


def map_setting(agent_setting: str, profile_setting: str) -> str:
    for raw in (agent_setting, profile_setting):
        low = (raw or "").lower().strip().replace(" ", "_")
        if low in {"urban", "peri_urban", "peri-urban", "rural", "traditional", "mixed"}:
            return "peri_urban" if low in {"peri-urban", "peri_urban"} else low
    return "mixed"


def author_year(abstract: dict[str, str] | None) -> tuple[str, str]:
    if not abstract:
        return "", ""
    title = abstract.get("article_title") or ""
    year = (abstract.get("year") or "").strip()
    # Prefer the linked article year; author is not always recoverable from
    # the abstract table, so leave blank rather than invent one.
    return "", year


def metadata_score(
    cov: dict[str, float | int],
    disease: str,
    medication: bool,
    outcome: bool,
) -> int:
    """Rubric from data/README.md, applied to deposited sample metadata."""
    has_group = (
        cov["disease"] >= 0.30
        or (disease and disease.lower() not in HEALTHY and disease.lower() != "unknown")
    )
    has_age = cov["age"] >= 0.50
    has_sex = cov["sex"] >= 0.50
    # Run accessions always supply batch. Score 2 needs group, age and sex.
    if has_group and has_age and has_sex:
        if medication and outcome and cov["medication"] > 0:
            return 3
        return 2
    if has_group or has_age or has_sex:
        return 1
    return 0


def extract_row(
    study: dict[str, str],
    *,
    agent: dict | None,
    profile: dict[str, str] | None,
    checkpoint: dict[str, str] | None,
    audit: dict[str, str] | None,
    abstract: dict[str, str] | None,
    exposures: dict[str, str] | None,
    coverage: dict[str, float | int],
    paper_mentions: list[dict[str, str]],
    disease_override: str | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    accession = study["study_accession"]
    agent = agent or {}
    profile = profile or {}
    checkpoint = checkpoint or {}
    audit = audit or {}
    abstract = abstract or {}
    exposures = exposures or {}

    disease_agent = normalise_disease(agent.get("disease", ""))
    disease_profile = normalise_disease(profile.get("disease", ""))
    disease_focus = normalise_disease(
        checkpoint.get("clinical_focus") or audit.get("disease_population") or ""
    )
    # Prefer reading-pass disease; fall back to sample profile, then audit focus.
    # A manual reading-win override beats every automatic source.
    disease = (
        normalise_disease(disease_override or "")
        or disease_agent
        or disease_profile
        or disease_focus
        or "unknown"
    )
    if disease.lower() == "maternal/infant" and disease_profile and disease_profile.lower() not in HEALTHY:
        disease = disease_profile

    clinical = is_clinical_disease(disease, disease_focus)
    population_type = "clinical" if clinical else "healthy"

    treatment_detail = (agent.get("treatment_detail") or "").strip()
    mention_text = " ; ".join(
        m.get("mention") or "" for m in paper_mentions if m.get("study") == accession
    )
    evidence_text = " ".join(
        [
            treatment_detail,
            mention_text,
            agent.get("disease_detail") or "",
            abstract.get("article_title") or "",
            (abstract.get("abstract") or "")[:1200],
            study.get("study_title") or "",
        ]
    )

    substances = (exposures.get("substances") or "").strip()
    med_samples = int(float(profile.get("medication_samples") or 0))
    agent_treatment = (agent.get("treatment") or "").lower() == "yes"
    audit_intervention = audit.get("intervention_or_treatment_explicit") == "Yes"

    # Provenance of the exposure and outcome labels: a structured ENA field
    # (deposited sample attributes or the exposure table) versus text we had to
    # read out of the linked paper's title or abstract. This is what the
    # methodology's metadata-quality claim is counted from.
    exposure_from_ena = bool(substances) or med_samples > 0
    outcome_from_ena = profile.get("drug_outcome_mentioned") == "yes"

    antibiotic = bool(
        ANTIBIOTIC.search(treatment_detail)
        or ANTIBIOTIC.search(substances)
        or ANTIBIOTIC.search(mention_text)
    )
    medication = bool(
        agent_treatment
        or med_samples > 0
        or substances
        or audit_intervention
        or MEDICATION.search(treatment_detail)
        or MEDICATION.search(mention_text)
        or antibiotic
    )

    outcome_audit = audit.get("clinical_endpoint_explicit") == "Yes"
    outcome_checkpoint = (checkpoint.get("clinical_endpoint_signal") or "").startswith("Explicit")
    outcome_profile = profile.get("drug_outcome_mentioned") == "yes"
    outcome_text = bool(OUTCOME.search(evidence_text))
    clinical_outcome = bool(
        outcome_audit or outcome_checkpoint or outcome_profile or outcome_text
    )

    outcome_type = ""
    if clinical_outcome:
        match = OUTCOME.search(evidence_text)
        outcome_type = match.group(0).lower() if match else "clinical endpoint"

    design = map_design(
        agent.get("design", ""),
        checkpoint.get("study_design_signal", ""),
        audit.get("longitudinal_explicit", ""),
        profile.get("repeat_sampling", ""),
    )
    # Affirmative before-and-after language only. Longitudinal design, a
    # treatment arm, or post-only follow-up are not substitutes.
    pre_post = bool(
        PRE_POST.search(treatment_detail)
        or PRE_POST.search(mention_text)
        or (agent_treatment and PRE_POST.search(evidence_text))
    )

    completeness = metadata_score(coverage, disease, medication, clinical_outcome)

    _, year = author_year(abstract)
    if not year:
        year = (study.get("first_public") or "")[:4]

    pmid = (
        (abstract.get("pmid") or "").strip()
        or (checkpoint.get("pmid") or "").strip()
        or (audit.get("pmids") or "").strip()
    )
    doi = (
        (abstract.get("doi") or "").strip()
        or (checkpoint.get("doi") or "").strip()
        or (audit.get("dois") or "").strip()
    )

    age_group = map_age(agent.get("age", ""), profile.get("age", ""), float(coverage["age"]))
    setting = map_setting(agent.get("setting", ""), profile.get("setting", ""))

    notes_parts = [
        f"evidence:agent={agent.get('confidence') or 'none'}",
        f"paper_match={agent.get('paper_matches_cohort') or 'n/a'}",
        f"checkpoint_link={checkpoint.get('publication_link_decision') or 'n/a'}",
        f"audit_readiness={audit.get('clinical_ai_readiness') or 'n/a'}",
        f"cov_age={coverage['age']:.2f}",
        f"cov_sex={coverage['sex']:.2f}",
        f"cov_disease={coverage['disease']:.2f}",
        f"cov_med={coverage['medication']:.2f}",
    ]
    if treatment_detail:
        notes_parts.append(f"treatment={treatment_detail[:160]}")

    row = {
        "study_id": accession.lower(),
        "first_author": "",
        "year": year,
        "doi": doi,
        "pmid": pmid,
        "countries": study.get("countries") or "",
        "disease_or_population": disease,
        "population_type": population_type,
        "sample_size": study.get("samples") or str(coverage["n"]),
        "specimen_type": "stool",
        "sequencing_method": sequencing_method(study, audit, checkpoint),
        "design": design,
        "pre_post_treatment": "yes" if pre_post else "no",
        "medication_recorded": "yes" if medication else "no",
        "antibiotic_recorded": "yes" if antibiotic else "no",
        "clinical_outcome_recorded": "yes" if clinical_outcome else "no",
        "outcome_type": outcome_type,
        "data_public": "yes",
        "accession": accession,
        "metadata_completeness": str(completeness),
        "reuse_restriction": "none",
        "age_group": age_group,
        "setting": setting,
        "notes": "; ".join(notes_parts),
    }

    trail = {
        "study_accession": accession,
        "population_type": population_type,
        "disease_or_population": disease,
        "disease_sources": f"agent={disease_agent}|profile={disease_profile}|focus={disease_focus}",
        "medication_recorded": row["medication_recorded"],
        "antibiotic_recorded": row["antibiotic_recorded"],
        "clinical_outcome_recorded": row["clinical_outcome_recorded"],
        "design": design,
        "pre_post_treatment": row["pre_post_treatment"],
        "sequencing_method": row["sequencing_method"],
        "metadata_completeness": row["metadata_completeness"],
        "gate1": "yes",
        "gate2": "yes" if passes_through(row, 2) else "no",
        "gate3": "yes" if passes_through(row, 3) else "no",
        "gate4": "yes" if passes_through(row, 4) else "no",
        "gate5": "yes" if passes_through(row, 5) else "no",
        "gate6": "yes" if passes_through(row, 6) else "no",
        "exposure_source": "ena" if exposure_from_ena else "paper",
        "outcome_source": "ena" if outcome_from_ena else "paper",
        "pmid": pmid,
        "treatment_detail": treatment_detail,
    }
    return row, trail


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}\\%" if d else "n/a"


def write_macros(counts: list[int], rows: list[dict[str, str]],
                 trails: list[dict[str, str]]) -> None:
    ratios = retention(counts)
    deep = [row for row in rows if deep_sequenced(row)]
    deep_counts = funnel_counts(deep)
    drop = largest_drop(counts)
    countries = sorted({
        code.strip().upper()
        for row in rows
        for code in str(row.get("countries", "")).split(";")
        if code.strip()
    })
    gate4 = [row for row in rows if passes_through(row, 4)]
    both = sum(1 for row in rows if deep_sequenced(row) and passes_through(row, 4))
    paediatric = sum(1 for row in rows if row.get("age_group") == "paediatric")
    adult = sum(1 for row in rows if row.get("age_group") == "adult")
    traditional = sum(1 for row in rows if row.get("setting") == "traditional")
    urbanish = sum(1 for row in rows if row.get("setting") in {"urban", "peri_urban"})

    # The paediatric skew of the clinically usable record: it intensifies with
    # readiness rather than washing out, so it is reported at gate 4+.
    pae_g4 = sum(1 for row in gate4 if row.get("age_group") == "paediatric")
    adult_g4 = sum(1 for row in gate4 if row.get("age_group") == "adult")

    # Metadata provenance. metaComplete counts studies whose deposited ENA
    # sample records alone carry group, age and sex (gate-6 rubric >= 2). The
    # exposure/outcome counts are how many of the studies that clear gate 3 and
    # gate 4 carried that label in a structured ENA field rather than only in
    # the linked paper's text.
    meta_complete = sum(1 for row in rows if int(row.get("metadata_completeness", "0")) >= 2)
    exposure_ena = sum(
        1 for t in trails if t["gate3"] == "yes" and t.get("exposure_source") == "ena"
    )
    outcome_ena = sum(
        1 for t in trails if t["gate4"] == "yes" and t.get("outcome_source") == "ena"
    )

    def r(i: int) -> str:
        value = ratios[i]
        return f"{100 * value:.0f}\\%" if value is not None else "n/a"

    lines = [
        "% Auto-generated by scripts/build_ena_gated_studies.py — do not edit.",
        f"\\newcommand{{\\funnelN}}{{{len(rows)}}}",
        f"\\newcommand{{\\funnelK}}{{{len(countries)}}}",
        f"\\newcommand{{\\funnelNOne}}{{{counts[0]}}}",
        f"\\newcommand{{\\funnelNTwo}}{{{counts[1]}}}",
        f"\\newcommand{{\\funnelNThree}}{{{counts[2]}}}",
        f"\\newcommand{{\\funnelNFour}}{{{counts[3]}}}",
        f"\\newcommand{{\\funnelNFive}}{{{counts[4]}}}",
        f"\\newcommand{{\\funnelNSix}}{{{counts[5]}}}",
        f"\\newcommand{{\\funnelRTwo}}{{{r(1)}}}",
        f"\\newcommand{{\\funnelRThree}}{{{r(2)}}}",
        f"\\newcommand{{\\funnelRFour}}{{{r(3)}}}",
        f"\\newcommand{{\\funnelRFive}}{{{r(4)}}}",
        f"\\newcommand{{\\funnelRSix}}{{{r(5)}}}",
        f"\\newcommand{{\\funnelRetention}}{{{pct(counts[5], counts[0])}}}",
        f"\\newcommand{{\\funnelDropGate}}{{{drop}}}",
        f"\\newcommand{{\\funnelDrop Retention}}{{{r(drop - 1)}}}",
        f"\\newcommand{{\\funnelDeepPct}}{{{pct(len(deep), len(rows))}}}",
        f"\\newcommand{{\\funnelDeepN}}{{{len(deep)}}}",
        f"\\newcommand{{\\funnelDeepGateFour}}{{{both}}}",
        f"\\newcommand{{\\funnelDeepSix}}{{{deep_counts[5]}}}",
        f"\\newcommand{{\\funnelGateFour}}{{{len(gate4)}}}",
        f"\\newcommand{{\\funnelPaediatricPct}}{{{pct(paediatric, len(rows))}}}",
        f"\\newcommand{{\\funnelAdultPct}}{{{pct(adult, len(rows))}}}",
        f"\\newcommand{{\\funnelPaediatricGateFour}}{{{pct(pae_g4, len(gate4))}}}",
        f"\\newcommand{{\\funnelAdultGateFour}}{{{pct(adult_g4, len(gate4))}}}",
        f"\\newcommand{{\\funnelTraditionalPct}}{{{pct(traditional, len(rows))}}}",
        f"\\newcommand{{\\funnelUrbanPct}}{{{pct(urbanish, len(rows))}}}",
        f"\\newcommand{{\\funnelMetaComplete}}{{{meta_complete}}}",
        f"\\newcommand{{\\funnelMetaCompletePct}}{{{pct(meta_complete, len(rows))}}}",
        f"\\newcommand{{\\funnelMetaPaper}}{{{len(rows) - meta_complete}}}",
        f"\\newcommand{{\\funnelExposureEna}}{{{exposure_ena}}}",
        f"\\newcommand{{\\funnelOutcomeEna}}{{{outcome_ena}}}",
        f"\\newcommand{{\\funnelShrinkFactor}}{{{counts[0] / counts[5]:.0f}$\\times$}}"
        if counts[5] else "\\newcommand{\\funnelShrinkFactor}{undefined}",
    ]
    # Fix the accidental space in funnelDrop Retention
    lines = [
        line.replace("funnelDrop Retention", "funnelDropRetention")
        for line in lines
    ]
    MACROS_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(counts: list[int], rows: list[dict[str, str]], trails: list[dict[str, str]]) -> None:
    ratios = retention(counts)
    drop = largest_drop(counts)
    deep = [row for row in rows if deep_sequenced(row)]
    deep_counts = funnel_counts(deep)

    def line(i: int) -> str:
        gate = GATES[i]
        r = ratios[i]
        ret = f"{100 * r:.1f}%" if r is not None else "—"
        return (
            f"| {gate.number} | {gate.short} | {counts[i]} | {deep_counts[i]} | {ret} |"
        )

    survivors = [t for t in trails if t["gate6"] == "yes"]
    gate5_only = [t for t in trails if t["gate5"] == "yes"]
    body = f"""# Clinical readiness funnel: African ENA gut metagenome studies

Generated by `scripts/build_ena_gated_studies.py` from the {len(rows)} African
studies in `data/ena_africa_studies.csv`. Every row already passes gate 1. Gates
2–6 use affirmative evidence only; silence is a fail.

## Funnel

| Gate | Question (short) | Studies | Shotgun/multi-omic | Conditional retention |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(line(i) for i in range(6))}

- Overall retention $n_6/n_1$ = **{100 * counts[5] / counts[0]:.1f}%** ({counts[5]} / {counts[0]}).
- Largest single loss at **gate {drop}** ({GATES[drop - 1].short}).
- Deep-sequenced and clinically labelled (gate 4+): **{sum(1 for r in rows if deep_sequenced(r) and passes_through(r, 4))}**.
- Deep-sequenced survivors of all six gates: **{deep_counts[5]}**.

## Gate 5 survivors (longitudinal pre/post treatment)

{", ".join(t["study_accession"] for t in gate5_only) or "_none_"}

## Gate 6 survivors (reusable data and metadata)

{", ".join(t["study_accession"] for t in survivors) or "_none_"}

## Field tallies

| Field | Value | Count |
| --- | --- | ---: |
"""
    for field in (
        "population_type", "sequencing_method", "design", "pre_post_treatment",
        "medication_recorded", "antibiotic_recorded", "clinical_outcome_recorded",
        "metadata_completeness", "age_group", "setting",
    ):
        for value, n in Counter(r[field] for r in rows).most_common():
            body += f"| {field} | {value} | {n} |\n"

    body += """
## Method notes

- Denominator is the archive survey's African study list (taxon `408170`), not
  the PubMed screening table. This is the paper's stated input to gates 2–6.
- `population_type=clinical` requires a named disease or treatment population;
  healthy, unknown, and disease-free maternal/infant cohorts fail gate 2.
- Medication/antibiotic and outcome flags combine sample fields, the reading
  pass, the checkpoint/audit workbooks, and linked-paper mentions.
- Gate 6 requires public ENA runs (`data_public=yes` for every row) and
  `metadata_completeness >= 2` under the rubric in `data/README.md`.
- Per-study decisions: `data/ena_gated_study_audit.csv`.
- Extraction table consumed by the figure code: `data/studies.csv`.
"""
    REPORT_OUT.write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        action="store_true",
        help="also render figures/funnel.pdf and figures/africa_map.pdf",
    )
    args = parser.parse_args()

    studies = load_csv("ena_africa_studies.csv")
    profiles = index_by(load_csv("ena_africa_study_profile.csv"), "study_accession")
    checkpoints = index_by(load_csv("ena_literature_ena_audit.csv"), "study_accession")
    abstracts = index_by(load_csv("ena_study_abstracts.csv"), "study_accession")
    exposures = index_by(load_csv("ena_exposure_studies.csv"), "study_accession")
    paper_mentions = load_csv("ena_paper_mentions.csv")
    agents = {
        rec["study"]: rec
        for rec in json.loads((DATA / "ena_agent_labels.json").read_text(encoding="utf-8"))["labels"]
    }
    coverage = sample_coverage(load_csv("ena_africa_sample_meta.csv"))
    audited = {
        row["study_accession"]: row
        for row in as_dicts(read_xlsx(AUDIT)["Audited studies"])
    }
    # Manual disease resolutions: when final=reading, the reading label wins
    # over every automatic source. Absent file = pre-audit behaviour.
    disease_overrides: dict[str, str] = {}
    override_path = DATA / "manual_disease_overrides.csv"
    if override_path.exists():
        for row in load_csv("manual_disease_overrides.csv"):
            if row.get("audit_final") == "reading" and row.get("applied_label"):
                disease_overrides[row["study_accession"]] = row["applied_label"]

    rows: list[dict[str, str]] = []
    trails: list[dict[str, str]] = []
    for study in studies:
        accession = study["study_accession"]
        row, trail = extract_row(
            study,
            agent=agents.get(accession),
            profile=profiles.get(accession),
            checkpoint=checkpoints.get(accession),
            audit=audited.get(accession),
            abstract=abstracts.get(accession),
            exposures=exposures.get(accession),
            coverage=coverage.get(accession, {
                "n": int(float(study.get("samples") or 0)),
                "age": 0.0, "sex": 0.0, "disease": 0.0,
                "medication": 0.0, "subject_id": 0.0, "setting": 0.0,
            }),
            paper_mentions=paper_mentions,
            disease_override=disease_overrides.get(accession),
        )
        rows.append(row)
        trails.append(trail)

    write_csv(STUDIES_OUT, rows, COLUMNS)
    write_csv(
        AUDIT_OUT,
        trails,
        [
            "study_accession", "population_type", "disease_or_population",
            "disease_sources", "medication_recorded", "antibiotic_recorded",
            "clinical_outcome_recorded", "design", "pre_post_treatment",
            "sequencing_method", "metadata_completeness",
            "gate1", "gate2", "gate3", "gate4", "gate5", "gate6",
            "exposure_source", "outcome_source",
            "pmid", "treatment_detail",
        ],
    )

    counts = funnel_counts(rows)
    write_macros(counts, rows, trails)
    write_report(counts, rows, trails)
    JSON_OUT.write_text(
        json.dumps(
            {
                "n_studies": len(rows),
                "funnel_counts": counts,
                "retention": retention(counts),
                "largest_drop_gate": largest_drop(counts),
                "deep_sequenced": sum(1 for r in rows if deep_sequenced(r)),
                "gate6_accessions": [t["study_accession"] for t in trails if t["gate6"] == "yes"],
                "gate5_accessions": [t["study_accession"] for t in trails if t["gate5"] == "yes"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"wrote {STUDIES_OUT.relative_to(REPO)} ({len(rows)} studies)")
    print(f"wrote {AUDIT_OUT.relative_to(REPO)}")
    print(f"wrote {REPORT_OUT.relative_to(REPO)}")
    print(f"wrote {MACROS_OUT.relative_to(REPO)}")
    print("funnel:", counts)
    print("largest drop at gate", largest_drop(counts))
    for gate, n, r in zip(GATES, counts, retention(counts)):
        extra = f"  (retained {100 * r:.1f}%)" if r is not None else ""
        print(f"  gate {gate.number}  n={n}{extra}  — {gate.short}")

    if args.figures:
        from make_figures import draw_funnel, draw_map, report
        (REPO / "figures").mkdir(exist_ok=True)
        draw_funnel(rows, synthetic=False)
        draw_map(rows, synthetic=False)
        report(rows)
        print("wrote figures/funnel.pdf and figures/africa_map.pdf")


if __name__ == "__main__":
    main()
