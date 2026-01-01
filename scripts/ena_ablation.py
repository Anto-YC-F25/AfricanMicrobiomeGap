#!/usr/bin/env python3
"""Every labelling route, measured on its own.

The strata pass reports which route *won* for each sample. That is the right
number for a reuser, who only gets the winner, but it is the wrong number for a
methods section: a route that fires late in the cascade looks weak when in
truth the routes above it got there first. This script runs each route
independently over the same 30,414 samples and reports three different things
for each one.

    alone       what the route labels with no help from any other
    marginal    what it adds when the routes above it in the cascade have run
    conflicts   where it fires and disagrees with the label actually used

The distinction matters because the answer to "how much does reading the
abstracts add?" is 61 percentage points of disease coverage measured alone and
much less measured marginally, and only the second is honest about what the
archive already gave us for free.

Two routes are reported but deliberately excluded from the cascade, marked
`diagnostic` in the output. They exist to show the cost of a rule that was
weakened on purpose: matching an abstract without requiring it to name its own
cohort recovers more labels and some of them are wrong, which is how the
phantom IBD cohorts appeared in an earlier version of this analysis.

Reads the same caches as ena_metadata.py and adds nothing to them, so it needs
no network. Writes data/ena_method_ablation.csv, the methods section of
ENA_FINDINGS.md, and ena_ablation.tex.
"""

from __future__ import annotations

import csv
import json
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ena_metadata import (NON_COHORT_TITLE, age_class, classify,
                          classify_disease, classify_disease_in_prose,
                          classify_setting, classify_study_age,
                          classify_study_sex, first_disease, join_words,
                          load_attributes, load_context, parse_age, parse_sex,
                          refresh_summary, splice, study_titles)
from ena_survey import ABLATION_END, ABLATION_START, DATA, REPO

STRATA = ("age", "sex", "disease", "setting")

# The label each stratum uses for "this route had nothing to say". A route that
# returns one of these has not labelled the sample and must not be counted as
# coverage, which is the mistake that makes every ablation look flattering.
EMPTY = {"", "unknown", "unrecorded", None}


def text_sources() -> dict[str, dict[str, str]]:
    """Study accession -> the four texts, kept apart rather than concatenated.

    ena_metadata.py merges ENA and PubMed text into title and prose because
    the production classifier only needs to know how much to trust a match.
    Here the provenance of each match is the whole point: an ENA description
    is written by the submitter, an abstract by the authors, and they fail
    differently.
    """
    path = DATA / "ena_africa_study_context.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_context.py first.")
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[row["study_accession"]] = {
                **blank_text(),
                "ena title": row["ena_title"],
                "ena description": row["ena_description"],
                "pubmed title": row["pubmed_title"],
                "pubmed abstract": row["abstract"],
            }
    return out


def blank_text() -> dict[str, str]:
    """Every text key a route might read, so a missing source is a silence."""
    return {k: "" for k in ("ena title", "ena description", "pubmed title",
                            "pubmed abstract", "production title",
                            "production prose", "production all")}


def agent_labels() -> dict[str, dict]:
    path = DATA / "ena_agent_labels.json"
    if not path.exists():
        return {}
    return {r["study"]: r for r in json.loads(path.read_text())["labels"]}


def guarded_title(text: str) -> str | None:
    """The title rule as production applies it, refusal included."""
    if not text or NON_COHORT_TITLE.search(text.lower()):
        return None
    return classify_disease(text)


def guarded_prose(texts: dict[str, str]) -> str | None:
    """The prose rule as production applies it.

    Production refuses a study whose title says it is not a cohort study
    before it ever looks at the prose, so the prose route inherits that
    refusal. Measuring the prose rule without it would overstate published
    coverage, and the difference is reported as its own row below.
    """
    if NON_COHORT_TITLE.search(texts["production title"].lower()):
        return None
    return classify_disease_in_prose(texts["production prose"])


def definite_age(text: str) -> str | None:
    """Paediatric or adult only.

    ``classify_study_age`` also returns "mixed" for a cohort whose text names
    both, and production discards that rather than assigning an age to every
    sample in it. A route that kept it would report coverage the pipeline does
    not have.
    """
    label = classify_study_age(text)
    return label if label in ("paediatric", "adult") else None


def definite_sex(text: str) -> str | None:
    """Male or female only, for the same reason as ``definite_age``."""
    label = classify_study_sex(text)
    return label if label in ("male", "female") else None


def routes(stratum: str) -> list[dict]:
    """Every way this stratum can be labelled.

    ``role`` decides how a route is counted, and getting it wrong is how an
    ablation ends up describing a pipeline nobody runs:

        production  a route the published cascade actually uses, in its order
        split       the same evidence divided by where it came from, which the
                    production cascade reads as one blob
        diagnostic  a rule that was considered and rejected
        reading     the second labelling method, which is study-scoped

    Only ``production`` rows accumulate into the figure that must reconcile
    with the strata pass. The rest are measured against that union, so their
    marginal column answers "what would this add to what we publish?".

    ``scope`` records what the route reads. A sample-scoped route speaks about
    one participant; a study-scoped route attributes one label to everybody in
    the cohort, which is an inference, not a record.
    """
    sample = lambda fn: {"scope": "sample", "fn": fn}
    study = lambda fn: {"scope": "study", "fn": fn}
    split = {"family": "keywords", "role": "split"}
    diag = {"family": "keywords", "role": "diagnostic"}
    out: list[dict] = []

    if stratum == "age":
        out = [
            {"name": "XML named field", "family": "XML", "role": "production",
             **sample(lambda r, _: age_of(r))},
            {"name": "study text keywords, as published", "family": "keywords",
             "role": "production",
             **study(lambda t: definite_age(t["production all"]))},
            {"name": "ENA title keywords", **split,
             **study(lambda t: definite_age(t["ena title"]))},
            {"name": "ENA description keywords", **split,
             **study(lambda t: definite_age(t["ena description"]))},
            {"name": "PubMed title keywords", **split,
             **study(lambda t: definite_age(t["pubmed title"]))},
            {"name": "PubMed abstract keywords", **split,
             **study(lambda t: definite_age(t["pubmed abstract"]))},
            {"name": "sample title keywords", **split,
             **sample(lambda r, _: definite_age(r["title"]))},
        ]
    elif stratum == "sex":
        out = [
            {"name": "XML named field", "family": "XML", "role": "production",
             **sample(lambda r, _: parse_sex(
                 r["values"].get("sex", ("", ""))[0]))},
            {"name": "study text keywords, as published", "family": "keywords",
             "role": "production",
             **study(lambda t: definite_sex(t["production all"]))},
            {"name": "ENA title keywords", **split,
             **study(lambda t: definite_sex(t["ena title"]))},
            {"name": "ENA description keywords", **split,
             **study(lambda t: definite_sex(t["ena description"]))},
            {"name": "PubMed title keywords", **split,
             **study(lambda t: definite_sex(t["pubmed title"]))},
            {"name": "PubMed abstract keywords", **split,
             **study(lambda t: definite_sex(t["pubmed abstract"]))},
            {"name": "sample title keywords", **split,
             **sample(lambda r, _: definite_sex(r["title"]))},
        ]
    elif stratum == "disease":
        out = [
            {"name": "XML condition tag, affirmed", "family": "XML",
             "role": "production",
             **sample(lambda r, _: first_disease(r["affirmed"]))},
            {"name": "XML named field", "family": "XML", "role": "production",
             **sample(lambda r, _: classify_disease(
                 r["values"].get("disease", ("", ""))[0]))},
            {"name": "XML condition tag, denied", "family": "XML",
             "role": "production",
             **sample(lambda r, _: "none reported" if r["denied"] else None)},
            {"name": "sample title keywords", "family": "keywords",
             "role": "production",
             **sample(lambda r, _: classify_disease(r["title"]))},
            {"name": "study title keywords, as published",
             "family": "keywords", "role": "production",
             **study(lambda t: guarded_title(t["production title"]))},
            {"name": "study prose keywords, cohort-guarded, as published",
             "family": "keywords", "role": "production",
             **study(guarded_prose)},
            {"name": "study prose keywords, ignoring the non-cohort title",
             **split, **study(lambda t: classify_disease_in_prose(
                 t["production prose"]))},
            {"name": "ENA title keywords", **split,
             **study(lambda t: guarded_title(t["ena title"]))},
            {"name": "PubMed title keywords", **split,
             **study(lambda t: guarded_title(t["pubmed title"]))},
            {"name": "ENA description keywords, cohort-guarded", **split,
             **study(lambda t: classify_disease_in_prose(
                 t["ena description"]))},
            {"name": "PubMed abstract keywords, cohort-guarded", **split,
             **study(lambda t: classify_disease_in_prose(
                 t["pubmed abstract"]))},
            {"name": "PubMed abstract keywords, unguarded", **diag,
             **study(lambda t: classify_disease(t["pubmed abstract"]))},
            {"name": "study title keywords, no non-cohort guard", **diag,
             **study(lambda t: classify_disease(t["production title"]))},
            {"name": "whole sample record keywords", **diag,
             **sample(lambda r, _: classify_disease(r["text"]))},
        ]
    else:
        out = [
            {"name": "sample record keywords", "family": "keywords",
             "role": "production",
             **sample(lambda r, _: classify_setting(r["text"]))},
            {"name": "study text keywords, as published", "family": "keywords",
             "role": "production",
             **study(lambda t: classify_setting(t["production all"]))},
            {"name": "ENA title keywords", **split,
             **study(lambda t: classify_setting(t["ena title"]))},
            {"name": "ENA description keywords", **split,
             **study(lambda t: classify_setting(t["ena description"]))},
            {"name": "PubMed title keywords", **split,
             **study(lambda t: classify_setting(t["pubmed title"]))},
            {"name": "PubMed abstract keywords", **split,
             **study(lambda t: classify_setting(t["pubmed abstract"]))},
            {"name": "sample title keywords", **diag,
             **sample(lambda r, _: classify_setting(r["title"]))},
        ]

    # Held to the rule the pattern routes are held to: a cohort described as
    # containing both children and adults has not told us the age of any one
    # participant, so "mixed" is not coverage. Counting it would have credited
    # the reading pass with 25 studies of age and 15 of sex it cannot support,
    # and would have manufactured a disagreement with every sample record.
    out.append({"name": "reading the paper", "family": "reading",
                "role": "reading", "scope": "study",
                "fn": lambda t, stratum=stratum: definite(
                    t.get("read " + stratum))})
    if stratum != "disease":
        out.append({"name": "reading the paper, counting mixed cohorts",
                    "family": "reading", "role": "diagnostic",
                    "scope": "study",
                    "fn": lambda t, stratum=stratum: t.get("read " + stratum)})
    return out


def definite(label: str | None) -> str | None:
    return None if label == "mixed" else label


def age_of(rec: dict) -> str | None:
    value, units = rec["values"].get("age", ("", ""))
    years = parse_age(value, units or rec["age_units"])
    return None if years is None else age_class(years)


def apply_route(route: dict, samples: dict[str, dict],
                texts: dict[str, dict[str, str]]) -> dict[str, str]:
    """Sample -> label, for this route alone.

    A study-scoped route is expanded to its samples so that every route is
    measured in the same unit. Doing the comparison in studies instead would
    let a 12-sample cohort outweigh a 2,901-sample one.
    """
    out: dict[str, str] = {}
    for acc, rec in samples.items():
        if route["scope"] == "sample":
            label = route["fn"](rec, texts)
        else:
            source = texts.get(rec["study"])
            label = route["fn"](source) if source else None
        if label not in EMPTY:
            out[acc] = label
    return out


TOTALS = {
    "production": "PUBLISHED CASCADE, all production routes",
    "split": "with every text source read separately",
    "reading": "with the reading pass as well",
}

# Progressive effort, not cascade priority. Each stage is the union of every
# route named for it and the stages above, so the table answers "what do I get
# if I stop after XML?", "... after titles?", "... after abstracts?", which is
# the question a methods section actually asks. Route names must match
# ``routes()`` exactly.
STAGES = {
    "age": (
        ("XML only", ("XML named field",)),
        ("+ titles", ("sample title keywords", "ENA title keywords",
                      "PubMed title keywords")),
        ("+ descriptions and abstracts",
         ("ENA description keywords", "PubMed abstract keywords")),
        ("+ reading the paper", ("reading the paper",)),
    ),
    "sex": (
        ("XML only", ("XML named field",)),
        ("+ titles", ("sample title keywords", "ENA title keywords",
                      "PubMed title keywords")),
        ("+ descriptions and abstracts",
         ("ENA description keywords", "PubMed abstract keywords")),
        ("+ reading the paper", ("reading the paper",)),
    ),
    "disease": (
        ("XML only", ("XML condition tag, affirmed", "XML named field",
                      "XML condition tag, denied")),
        ("+ titles", ("sample title keywords", "ENA title keywords",
                      "PubMed title keywords")),
        ("+ descriptions and abstracts",
         ("ENA description keywords, cohort-guarded",
          "PubMed abstract keywords, cohort-guarded")),
        ("+ reading the paper", ("reading the paper",)),
    ),
    "setting": (
        ("sample record as text", ("sample record keywords",)),
        ("+ titles", ("ENA title keywords", "PubMed title keywords")),
        ("+ descriptions and abstracts",
         ("ENA description keywords", "PubMed abstract keywords")),
        ("+ reading the paper", ("reading the paper",)),
    ),
}

STAGE_MARKERS = {
    s: (f"<!-- begin: stages {s} -->", f"<!-- end: stages {s} -->")
    for s in STRATA
}

# What an unlabelled sample is called in the composition table. Sex and age
# use "unknown"; setting and disease use "unrecorded", matching the published
# strata vocabulary so the progressive and production tables stay comparable.
MISSING = {
    "age": "unknown",
    "sex": "unknown",
    "setting": "unrecorded",
    "disease": "unrecorded",
}

# Short column headers for the wide composition table.
STAGE_SHORT = {
    "XML only": "XML only",
    "sample record as text": "sample record",
    "+ titles": "+ titles",
    "+ descriptions and abstracts": "+ abstracts",
    "+ reading the paper": "+ reading",
}


def measure(samples: dict[str, dict], texts: dict[str, dict[str, str]],
            production: dict[str, dict[str, str]]) -> list[dict]:
    """One row per stratum and route, with alone, marginal and conflict counts.

    The marginal column means two different things by design. For a production
    route it is the gain over the production routes above it, which is what the
    cascade order buys. For every other route it is the gain over the whole
    production union, which is what adopting that route would buy. Mixing the
    two into one running total is the mistake that makes an ablation
    unfalsifiable.
    """
    total = len(samples)
    rows: list[dict] = []

    for stratum in STRATA:
        used = production[stratum]
        published: set[str] = set()
        cascade_labels: dict[str, str] = {}
        by_role = defaultdict(set)

        def row(name: str, family: str, scope: str, role: str,
                labels: dict[str, str], marginal: int,
                cumulative: set[str] | None) -> None:
            rows.append({
                "stratum": stratum,
                "route": name,
                "family": family,
                "scope": scope,
                "role": role,
                "alone_samples": len(labels),
                "alone_share": round(len(labels) / total, 4),
                "alone_studies": len({samples[a]["study"] for a in labels}),
                "marginal_samples": marginal,
                "cumulative_samples": len(cumulative) if cumulative else "",
                "cumulative_share": (round(len(cumulative) / total, 4)
                                     if cumulative else ""),
                # A conflict is only a conflict where both spoke. Counting
                # silence as disagreement would make the sparsest route look
                # the most reliable.
                "overlap_with_published": sum(1 for a in labels if a in used),
                "conflicts_with_published": sum(
                    1 for acc, label in labels.items()
                    if acc in used and used[acc] != label),
            })

        all_labels: dict[str, dict[str, str]] = {}
        for route in routes(stratum):
            labels = all_labels[route["name"]] = apply_route(route, samples,
                                                             texts)
            role = route["role"]
            if role == "production":
                marginal = len(set(labels) - published)
                published |= set(labels)
                for acc, label in labels.items():
                    cascade_labels.setdefault(acc, label)
                row(route["name"], route["family"], route["scope"], role,
                    labels, marginal, published)
            else:
                by_role[role] |= set(labels)
                row(route["name"], route["family"], route["scope"], role,
                    labels, len(set(labels) - published), None)

        # Cumulative unions, each strictly containing the one above it.
        union = set(published)
        for role, name in TOTALS.items():
            if role != "production":
                union = union | by_role[role]
            marginal = len(union) - (len(published) if role == "production"
                                     else 0)
            rows.append({
                "stratum": stratum, "route": name, "family": "combined",
                "scope": "sample", "role": "total",
                "alone_samples": len(union),
                "alone_share": round(len(union) / total, 4),
                "alone_studies": len({samples[a]["study"] for a in union}),
                "marginal_samples": len(union) - len(published),
                "cumulative_samples": len(union),
                "cumulative_share": round(len(union) / total, 4),
                "overlap_with_published": len(union & set(used)),
                "conflicts_with_published": sum(
                    1 for acc, label in cascade_labels.items()
                    if acc in used and used[acc] != label)
                if role == "production" else "",
            })
    return rows


def production_labels(samples: dict[str, dict]) -> dict[str, dict[str, str]]:
    """The labels the pipeline actually publishes, for use as the reference.

    Not ground truth, and not treated as such: it is the cascade's own answer,
    so a route that disagrees with it is being compared against the published
    number rather than against the truth.
    """
    out: dict[str, dict[str, str]] = {s: {} for s in STRATA}
    for acc, rec in samples.items():
        if rec["age_class"] not in EMPTY:
            out["age"][acc] = rec["age_class"]
        if rec["sex"] not in EMPTY:
            out["sex"][acc] = rec["sex"]
        if rec["disease"] not in EMPTY:
            out["disease"][acc] = rec["disease"]
        if rec["setting"] not in EMPTY:
            out["setting"][acc] = rec["setting"]
    return out


def reconcile(rows: list[dict], samples: dict[str, dict]) -> dict[str, dict]:
    """Check the cascade here reproduces the coverage the strata pass reports.

    Two independent implementations of the same cascade agreeing to the sample
    is the only evidence that this table describes the pipeline rather than a
    parallel universe. Any gap is printed rather than hidden.
    """
    path = DATA / "ena_africa_strata.json"
    if not path.exists():
        return {}
    strata = json.loads(path.read_text())
    out: dict[str, dict] = {}
    for stratum in STRATA:
        published = (strata["recorded"].get(stratum, 0)
                     + strata["inferred"].get(stratum, 0))
        here = next(r["cumulative_share"] for r in rows
                    if r["stratum"] == stratum
                    and r["route"] == TOTALS["production"])
        # The published share is stored rounded, so a delta of -0.0 is float
        # noise rather than a discrepancy and is reported as the zero it is.
        delta = round(here - published, 4)
        out[stratum] = {"published": round(published, 4), "ablation": here,
                        "delta": delta if delta else 0.0}
    return out


def write_csv(rows: list[dict]) -> None:
    path = DATA / "ena_method_ablation.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure_stages(samples: dict[str, dict],
                   texts: dict[str, dict[str, str]]
                   ) -> tuple[list[dict], list[dict]]:
    """Cumulative coverage and composition as labelling effort increases.

    Distinct from the per-route ablation: that table asks what each route
    achieves alone. This one asks what a reuser gets if they stop after the
    structured fields, after titles, after abstracts, or after reading the
    paper. The routes inside a stage are unioned, not ranked.

    Composition uses first-wins across stages (earlier effort preferred) and
    across routes inside a stage (order in ``STAGES``), so a sample labelled
    female on the XML field stays female when a study title later says the
    cohort is "women". That is the only rule that lets the progressive table
    be compared cell by cell with the XML-only composition above it.
    """
    total = len(samples)
    # Precompute every route once; stages are combinations of those sets.
    by_route: dict[str, dict[str, dict[str, str]]] = {s: {} for s in STRATA}
    for stratum in STRATA:
        for route in routes(stratum):
            by_route[stratum][route["name"]] = apply_route(route, samples,
                                                           texts)

    rows: list[dict] = []
    compositions: list[dict] = []
    for stratum, stages in STAGES.items():
        covered: set[str] = set()
        labels: dict[str, str] = {}
        previous = 0
        for name, members in stages:
            missing = [m for m in members if m not in by_route[stratum]]
            if missing:
                raise SystemExit(f"stage {name!r} of {stratum} names unknown "
                                 f"routes: {missing}")
            added = set()
            for member in members:
                for acc, lab in by_route[stratum][member].items():
                    added.add(acc)
                    labels.setdefault(acc, lab)
            covered |= added
            rows.append({
                "stratum": stratum,
                "stage": name,
                "routes": "; ".join(members),
                "samples": len(covered),
                "share": round(len(covered) / total, 4),
                "studies": len({samples[a]["study"] for a in covered}),
                "added_samples": len(covered) - previous,
                "added_share": round((len(covered) - previous) / total, 4),
                "still_unknown": total - len(covered),
                "unknown_share": round((total - len(covered)) / total, 4),
            })
            previous = len(covered)
            counts = Counter(labels.values())
            blank = MISSING[stratum]
            counts[blank] = total - len(labels)
            for value, n in counts.items():
                compositions.append({
                    "stratum": stratum,
                    "stage": name,
                    "value": value,
                    "samples": n,
                    "share": round(n / total, 4),
                })
    return rows, compositions


def write_stages_csv(rows: list[dict],
                     compositions: list[dict] | None = None) -> None:
    path = DATA / "ena_method_stages.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "ena_method_stages.json").write_text(
        json.dumps({"coverage": rows, "composition": compositions or []},
                   indent=1) + "\n")
    if compositions:
        path = DATA / "ena_method_stage_composition.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(compositions[0]))
            writer.writeheader()
            writer.writerows(compositions)


def composition_table(compositions: list[dict], stratum: str,
                      stage_rows: list[dict]) -> str:
    """Wide table: value distribution at each cumulative labelling stage."""
    stages = [r["stage"] for r in stage_rows if r["stratum"] == stratum]
    if not stages:
        return ""
    by = {(r["stage"], r["value"]): r
          for r in compositions if r["stratum"] == stratum}
    # Prefer values that dominate the final stage; keep the missing bucket last.
    blank = MISSING[stratum]
    final = stages[-1]
    values = sorted(
        {v for (s, v) in by if s == final},
        key=lambda v: (v == blank, -by[(final, v)]["samples"]))
    headers = [STAGE_SHORT.get(s, s) for s in stages]
    first = next(r for r in stage_rows if r["stratum"] == stratum)
    total = first["samples"] + first["still_unknown"]
    out = [
        "Composition of the archive at each cumulative effort. Earlier labels "
        "stick when a later source also speaks. Cells are sample counts with "
        f"share of all {total:,} African samples.",
        "",
        f"| {stratum.capitalize()} | " + " | ".join(headers) + " |",
        "| --- | " + " | ".join("---:" for _ in headers) + " |",
    ]
    for value in values:
        cells = []
        for stage in stages:
            row = by.get((stage, value))
            if row is None:
                cells.append("—")
            else:
                cells.append(f"{row['samples']:,} ({row['share']:.1%})")
        out.append(f"| {value} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def stage_table(rows: list[dict], stratum: str,
                compositions: list[dict] | None = None) -> str:
    """The progressive tables spliced under each stratum in the strata section."""
    stages = [r for r in rows if r["stratum"] == stratum]
    if not stages:
        return ""
    parts: list[str] = []
    if compositions:
        parts.append(composition_table(compositions, stratum, stages))
        parts.append("")
    parts.extend([
        "How far labelling effort reaches (cumulative; each row includes "
        "everything above it). The interesting column is **Δ share**: how many "
        "percentage points of the archive that step newly labels.",
        "",
        "| Effort | Samples labelled | Share of archive | Δ share | Still unknown |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for r in stages:
        parts.append(
            f"| {r['stage']} | {r['samples']:,} | {r['share']:.1%} | "
            f"+{r['added_share']:.1%} | {r['still_unknown']:,} "
            f"({r['unknown_share']:.1%}) |")
    return "\n".join(parts)


def stages_overview(rows: list[dict]) -> str:
    """One table, all strata: how the labelled share changes with effort."""
    # Canonical stage labels for the columns, in order. Setting's first stage
    # is named differently because there is no XML sex/age-style field for it.
    columns = (
        ("XML / sample record", ("XML only", "sample record as text")),
        ("+ titles", ("+ titles",)),
        ("+ abstracts", ("+ descriptions and abstracts",)),
        ("+ reading", ("+ reading the paper",)),
    )
    by = {(r["stratum"], r["stage"]): r for r in rows}
    out = [
        "### How the labelled share changes with effort",
        "",
        "Each cell is the cumulative share of African samples that carry *any* "
        "label once that effort has been applied. Reading across a row shows "
        "what titles, abstracts and reading the paper buy on top of the "
        "structured record. Under each stratum below, a second table shows how "
        "the *composition* of those labels changes at the same steps. Numbers "
        "are in `data/ena_method_stages.csv` and "
        "`data/ena_method_stage_composition.csv`.",
        "",
        "| Stratum | XML / sample record | + titles | Δ | + abstracts | Δ | "
        "+ reading | Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stratum in STRATA:
        cells = [stratum.capitalize()]
        prev = 0.0
        for _, names in columns:
            row = next((by[(stratum, n)] for n in names if (stratum, n) in by),
                       None)
            if row is None:
                cells += ["—", ""]
                continue
            share = row["share"]
            delta = share - prev
            cells.append(f"{share:.1%}")
            cells.append(f"+{delta:.1%}")
            prev = share
        # cells is [name, s1, d1, s2, d2, s3, d3, s4, d4] but first delta after
        # XML is from 0, which we want; the header has Δ only after titles etc.
        # Rebuild to match header: name | s1 | s2 | d2 | s3 | d3 | s4 | d4
        name = cells[0]
        s1, _d1, s2, d2, s3, d3, s4, d4 = cells[1:]
        out.append(f"| {name} | {s1} | {s2} | {d2} | {s3} | {d3} | {s4} | {d4} |")
    return "\n".join(out)


def splice_stage_tables(rows: list[dict],
                        compositions: list[dict] | None = None) -> None:
    """Fill the progressive tables nested inside the strata section."""
    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        return
    document = path.read_text()
    start, end = ("<!-- begin: stages overview -->",
                  "<!-- end: stages overview -->")
    overview = f"{start}\n\n{stages_overview(rows)}\n\n{end}"
    if start in document and end in document:
        document = splice(document, overview, start, end)
    else:
        # Drop the overview just after the coverage comparison, before Age.
        anchor = "### Age: the record is paediatric"
        if anchor in document:
            i = document.index(anchor)
            document = (document[:i].rstrip() + "\n\n" + overview + "\n\n"
                        + document[i:])
        else:
            document = document.rstrip() + "\n\n" + overview + "\n"
    for stratum in STRATA:
        s, e = STAGE_MARKERS[stratum]
        block = (f"{s}\n\n"
                 f"{stage_table(rows, stratum, compositions)}\n\n{e}")
        document = splice(document, block, s, e)
    path.write_text(document)


ROLE_LABEL = {"production": "published", "split": "one source only",
              "diagnostic": "rejected", "reading": "second method",
              "total": ""}


def table(rows: list[dict], stratum: str) -> str:
    out = ["| Route | Role | Reads | Alone | Adds | Running total | Disagrees |",
           "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in (r for r in rows if r["stratum"] == stratum):
        total = r["role"] == "total"
        name = f"**{r['route']}**" if total else r["route"]
        running = (f"{r['cumulative_share']:.1%}"
                   if r["cumulative_share"] != "" else "")
        clash = (f"{r['conflicts_with_published']:,} of "
                 f"{r['overlap_with_published']:,}"
                 if r["overlap_with_published"]
                 and r["conflicts_with_published"] != "" else "")
        out.append(f"| {name} | {ROLE_LABEL[r['role']]} | {r['scope']} | "
                   f"{r['alone_samples']:,} ({r['alone_share']:.1%}) | "
                   f"{r['marginal_samples']:,} | {running} | {clash} |")
    return "\n".join(out)


def markdown(rows: list[dict], check: dict[str, dict],
             samples: dict[str, dict],
             stages: list[dict] | None = None,
             compositions: list[dict] | None = None) -> None:
    w = lambda s: textwrap.fill(" ".join(s.split()), width=88,
                                break_on_hyphens=False)
    total = len(samples)
    get = lambda s, r, k: next(
        (row[k] for row in rows if row["stratum"] == s and row["route"] == r), 0)

    xml = {s: len({r["route"] for r in rows if r["stratum"] == s})
           and sum(r["alone_samples"] for r in rows if r["stratum"] == s
                   and r["family"] == "XML" and r["role"] == "production")
           for s in STRATA}
    unguarded = get("disease", "PubMed abstract keywords, unguarded",
                    "alone_samples")
    guarded = get("disease", "PubMed abstract keywords, cohort-guarded",
                  "alone_samples")

    parts = [ABLATION_START, "## Each labelling route, measured on its own", w(
        "The sections above report which route won for each sample, which is "
        "what a reuser gets. This section reports what each route achieves "
        "alone, which is what a methods section owes a reader. Every route "
        f"below was run independently over the same {total:,} samples with the "
        "others switched off. Full table in "
        "`data/ena_method_ablation.csv`, produced by "
        "`scripts/ena_ablation.py`. A shorter progressive view — XML, then "
        "titles, then abstracts, then reading — is also spliced under each "
        "stratum in the section above, with both coverage and composition "
        "tables, stored in `data/ena_method_stages.csv` and "
        "`data/ena_method_stage_composition.csv`."), w(
        "**Reading the columns.** *Alone* is what the route labels with no "
        "help from any other. *Adds* is a gain over a baseline that depends on "
        "the route's role, and the two baselines must not be confused. For a "
        "route marked `published` it is the gain over the published routes "
        "above it, so it measures what the cascade order buys. For every other "
        "route it is the gain over the entire published cascade, so it measures "
        "what adopting that route would buy. *Running total* accumulates only "
        "the published routes, which is why it is blank elsewhere. *Disagrees* "
        "counts samples where the route fires and contradicts the label the "
        "pipeline published, out of those where both spoke."), w(
        "**Reading the roles.** `published` is a route the pipeline uses. "
        "`one source only` is the same evidence split by where it came from, "
        "which the published cascade reads as one blob: an ENA description is "
        "written by the submitter and an abstract by the authors, and they fail "
        "differently, so each is measured separately here. `rejected` is a rule "
        "that was considered and dropped, reported so the cost of dropping it "
        "is on the record. `second method` is the reading pass."), w(
        "**Two warnings.** The routes are not independent tests of the same "
        "fact, because a sample title and a study title usually say the same "
        "thing, so the alone figures must not be added. And a study-scoped "
        "route attributes one label to every sample in the cohort, which is an "
        "inference and not a record, which is what the `Reads` column is "
        "there to expose.")]

    if stages:
        parts.append(stages_overview(stages))
        parts.append(w(
            "The per-route tables below decompose those shares into individual "
            "sources. The overview is also under Coverage in the strata "
            "section, so the share changes are visible without reading this "
            "far."))

    for stratum in STRATA:
        pub = get(stratum, TOTALS["production"], "cumulative_share")
        everything = get(stratum, TOTALS["reading"], "alone_share")
        reading = get(stratum, "reading the paper", "alone_share")
        # Setting has no named attribute anywhere in the archive, so reporting
        # it as "XML labels 0 samples" would read as a failure of the archive
        # rather than the absence of a field to fail at.
        opening = (f"XML fields alone label {xml[stratum]:,} samples "
                   f"({xml[stratum] / total:.1%})." if xml[stratum] else
                   "No named XML attribute carries this stratum at all, so "
                   "there is no structured route to measure; the sample-scoped "
                   "route reads the whole record as text.")
        parts.append(f"### {stratum.capitalize()}")
        parts.append(w(
            f"{opening} The published cascade reaches "
            f"{pub:.1%}. Reading the papers alone reaches {reading:.1%}, and "
            f"every route together would reach {everything:.1%}."))
        parts.append(table(rows, stratum))

    parts.append("### What the table says")
    parts.append(w(
        "**Structured fields carry sex and age; text carries disease and "
        f"setting.** The XML named field labels {xml['sex']:,} samples for sex "
        f"and {xml['age']:,} for age. Disease inverts it: the named `disease` "
        f"field labels only "
        f"{get('disease', 'XML named field', 'alone_samples'):,} samples while "
        "the study text labels an order of magnitude more. No single route is "
        "the strong one; which route dominates is a property of the stratum."))
    loose = "reading the paper, counting mixed cohorts"
    parts.append(w(
        "**A study-level label covers little, but where it commits it is "
        "right.** Reading the paper labels only "
        f"{get('sex', 'reading the paper', 'alone_samples'):,} samples for sex "
        f"against {xml['sex']:,} from the XML field, and where both speak they "
        "never disagree: "
        f"{get('sex', 'reading the paper', 'conflicts_with_published'):,} "
        f"conflicts in "
        f"{get('sex', 'reading the paper', 'overlap_with_published'):,} "
        "overlapping samples. The limitation is coverage, not accuracy, and it "
        "is structural: an abstract gives a cohort's distribution, and a "
        "distribution is not a participant's sex. The cost of forgetting that "
        "is measurable. Counting the cohorts the reading pass calls mixed as "
        "though they were labelled raises its sex coverage to "
        f"{get('sex', loose, 'alone_samples'):,} samples and contradicts the "
        f"sample record on {get('sex', loose, 'conflicts_with_published'):,} "
        f"of {get('sex', loose, 'overlap_with_published'):,} of them. Both "
        "methods are therefore held to the strict rule, and the permissive one "
        "is kept in the table as the diagnostic that condemns it."))
    parts.append(w(
        "**The cohort guard costs coverage and buys correctness.** Matching a "
        "PubMed abstract without requiring it to name its own cohort labels "
        f"{unguarded:,} samples against {guarded:,} for the guarded rule, so "
        f"the guard gives up {abs(unguarded - guarded):,} samples. It is still "
        "the right rule: the labels it refuses come from sentences in an "
        "introduction, and they are what produced inflammatory bowel disease "
        "cohorts in an earlier version of this analysis where the archive has "
        "none. The `rejected` rows are kept in the table so that this "
        "trade-off is a measurement rather than a claim."))
    gain = {s: get(s, TOTALS["split"], "alone_samples")
               - get(s, TOTALS["production"], "alone_samples") for s in STRATA}
    helped = [s for s in STRATA if gain[s]]
    parts.append(w(
        "**Concatenating the text sources loses coverage, and only for the "
        "strata that can be self-contradictory.** The published cascade matches "
        "keywords against submitter text and author text joined into one "
        "string. Reading each source separately and taking the union recovers "
        + join_words([f"{gain[s]:,} more samples for {s}" for s in helped])
        + ", and nothing at all for "
        + join_words([s for s in STRATA if not gain[s]]) + ". The mechanism is "
        "specific: the age and sex classifiers return `mixed` when a text names "
        "both children and adults, and production discards `mixed` rather than "
        "stamping an age on everybody. Joining an ENA description that says "
        "`children` to an abstract that mentions `adults` manufactures exactly "
        "that contradiction, where either source alone would have been "
        "decisive. Disease and setting cannot contradict themselves this way, "
        "because their classifiers return the first match instead of "
        "abstaining, so joining costs them nothing."))
    prose_gate = get("disease", "study prose keywords, ignoring the "
                     "non-cohort title", "marginal_samples")
    parts.append(w(
        "**Refusing a study by its title turns out to be cheap.** A title "
        "announcing a resequencing effort or a methods comparison blocks that "
        "study's prose from being read for disease at all, which sounds "
        f"expensive and costs {prose_gate:,} samples, "
        f"{prose_gate / total:.1%} of the record. It is worth knowing that the "
        "rule is nearly free, because the argument for keeping it is a "
        "judgement about what a title implies, and a judgement that cost ten "
        "percent of the coverage would deserve more scrutiny than one that "
        "costs half a percent."))
    parts.append(w(
        "**Disagreement between routes is not a ranking.** Where a "
        "study-scoped route contradicts a sample-scoped one the sample wins in "
        "the cascade, and the disagreement is logged in "
        "`data/ena_label_conflicts.csv` rather than resolved silently. A route "
        "with a high disagreement count is not thereby the wrong one: it is "
        "the one being outvoted by priority order."))

    if check:
        worst = max(abs(v["delta"]) for v in check.values())
        agree = ("exactly" if worst == 0
                 else f"to within {worst:.1%} of samples")
        parts.append(w(
            "**This table reproduces the published coverage, which is the "
            "check that makes it worth reading.** The cascade is implemented "
            "twice, once in `ena_metadata.py` for production and once here "
            "from the route definitions above, and the two agree "
            f"{agree}: " + "; ".join(
                f"{s} {v['ablation']:.1%} here against {v['published']:.1%} "
                f"published" for s, v in check.items()) + ". Any drift between "
            "the pipeline and its own description shows up here as a non-zero "
            "delta."))

    parts.append(ABLATION_END)
    block = "\n\n".join(parts)

    path = REPO / "ENA_FINDINGS.md"
    if not path.exists():
        raise SystemExit("ENA_FINDINGS.md missing. Run scripts/ena_survey.py.")
    path.write_text(splice(path.read_text(), block, ABLATION_START,
                           ABLATION_END))


def write_latex(rows: list[dict], samples: dict[str, dict],
                stages: list[dict] | None = None) -> None:
    get = lambda s, r, k: next(
        (row[k] for row in rows if row["stratum"] == s and row["route"] == r), 0)
    num = lambda x: f"{x:,}".replace(",", "{,}")
    pct = lambda x: f"{x * 100:.1f}\\%"
    total = len(samples)
    xml = lambda s: sum(r["alone_samples"] for r in rows if r["stratum"] == s
                        and r["family"] == "XML" and r["role"] == "production")

    lines = ["% Generated by scripts/ena_ablation.py. Do not edit."]
    for stratum in STRATA:
        cap = stratum.capitalize()
        lines += [
            f"\\newcommand{{\\enaXml{cap}}}{{{num(xml(stratum))}}}",
            f"\\newcommand{{\\enaXml{cap}Share}}{{{pct(xml(stratum) / total)}}}",
            f"\\newcommand{{\\enaCascade{cap}}}"
            f"{{{pct(get(stratum, TOTALS['production'], 'cumulative_share'))}}}",
            f"\\newcommand{{\\enaAllRoutes{cap}}}"
            f"{{{pct(get(stratum, TOTALS['reading'], 'alone_share'))}}}",
            f"\\newcommand{{\\enaReading{cap}}}"
            f"{{{pct(get(stratum, 'reading the paper', 'alone_share'))}}}",
        ]
    lines += [
        "\\newcommand{\\enaUnguardedAbstract}"
        f"{{{num(get('disease', 'PubMed abstract keywords, unguarded', 'alone_samples'))}}}",
        "\\newcommand{\\enaGuardedAbstract}"
        f"{{{num(get('disease', 'PubMed abstract keywords, cohort-guarded', 'alone_samples'))}}}",
    ]
    if stages:
        # Progressive stages use short keys: Xml, Titles, Abstracts, Reading.
        key = {"XML only": "Xml", "sample record as text": "Xml",
               "+ titles": "Titles",
               "+ descriptions and abstracts": "Abstracts",
               "+ reading the paper": "Reading"}
        for r in stages:
            suffix = key.get(r["stage"])
            if not suffix:
                continue
            cap = r["stratum"].capitalize()
            lines.append(
                f"\\newcommand{{\\enaStage{cap}{suffix}}}{{{pct(r['share'])}}}")
            lines.append(
                f"\\newcommand{{\\enaStage{cap}{suffix}N}}"
                f"{{{num(r['samples'])}}}")
    (REPO / "ena_ablation.tex").write_text("\n".join(lines) + "\n")


def report(rows: list[dict], check: dict[str, dict],
           stages: list[dict] | None = None) -> None:
    print("\n" + "=" * 70)
    print("ROUTES, MEASURED ALONE")
    print("=" * 70)
    for stratum in STRATA:
        print(f"\n  {stratum}")
        for r in (r for r in rows if r["stratum"] == stratum):
            print(f"    {r['route']:<50}{r['alone_samples']:>7,} alone"
                  f"{r['marginal_samples']:>8,} added   {r['role']}")
    if stages:
        print("\n  progressive effort")
        for stratum in STRATA:
            print(f"    {stratum}")
            for r in (r for r in stages if r["stratum"] == stratum):
                print(f"      {r['stage']:<36}{r['samples']:>7,}  "
                      f"{r['share']:.1%}  (+{r['added_samples']:,})")
    if check:
        print("\n  reconciliation with the strata pass")
        for stratum, v in check.items():
            print(f"    {stratum:<12}{v['ablation']:>8.1%} here "
                  f"{v['published']:>8.1%} published  "
                  f"delta {v['delta']:+.2%}")
    print("\nwrote the methods section of ENA_FINDINGS.md, ena_ablation.tex,")
    print("      data/ena_method_ablation.csv, data/ena_method_stages.csv,")
    print("      data/ena_method_stage_composition.csv\n")


def main() -> None:
    samples, _ = load_attributes()
    if not samples:
        raise SystemExit("no attribute cache. Run scripts/ena_metadata.py.")
    print(f"{len(samples):,} samples in the attribute cache")
    context = load_context()
    classify(samples, study_titles(), context)

    texts = text_sources()
    # The production routes read exactly what the pipeline reads, taken from
    # the same loader, so that a reconciliation failure means a real drift and
    # not two slightly different ideas of what "the study text" is.
    for study, parts in context.items():
        texts.setdefault(study, blank_text())
        texts[study].update({"production title": parts["title"],
                             "production prose": parts["prose"],
                             "production all": parts["all"]})
    agent = agent_labels()
    for study, label in agent.items():
        texts.setdefault(study, blank_text())
        texts[study].update({
            "read disease": label["disease"],
            "read age": label["age"],
            "read sex": label["sex"],
            "read setting": label["setting"],
        })
    print(f"{len(agent)} studies carry a reading-pass label")

    rows = measure(samples, texts, production_labels(samples))
    stages, compositions = measure_stages(samples, texts)
    check = reconcile(rows, samples)
    write_csv(rows)
    write_stages_csv(stages, compositions)
    markdown(rows, check, samples, stages, compositions)
    splice_stage_tables(stages, compositions)
    write_latex(rows, samples, stages)
    refresh_summary()
    report(rows, check, stages)


if __name__ == "__main__":
    main()
