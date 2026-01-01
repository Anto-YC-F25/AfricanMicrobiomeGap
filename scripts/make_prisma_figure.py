#!/usr/bin/env python3
"""Render the single-panel selection flow for the African gut microbiome survey.

    python scripts/search_studies.py      # data/candidates.csv, search_summary.json
    python scripts/prescreen.py           # data/candidates_screened.csv
    python scripts/make_prisma_figure.py

One vertical PRISMA-style flow. PubMed identification, deduplication, and the
automated title-and-abstract exclusion end at the post-screen literature set.
That set meets the archive on PMID: how many African-resident ENA cohorts carry
a linked PubMed ID, and how many of those IDs sit in the screened literature.
The archive survey alone feeds the clinical readiness funnel. Every count is
read from the screening and gated-study tables rather than typed.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle
from figstyle import INK, LABEL, TITLE, WIDTH_IN

figstyle.apply()

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGURES = REPO / "figures"

# PubMed arm = blue; ENA arm = green. Exclusions stay red so removals read
# as removals rather than as a third source colour.
PUBMED = "#e7f0fa"
PUBMED_EDGE = "#1f4e79"
PUBMED_STRONG = "#d4e4f5"
EXCL = "#fbeeec"
EXCL_EDGE = "#c0392b"
ENA = "#e8f0e9"
ENA_EDGE = "#2d6a4f"
ENA_SIDE = "#f2f7f3"
NEUTRAL = "#8e99a4"


def group_reason(reason: str) -> str:
    r = reason.lower()
    if "secondary publication" in r:
        return "Secondary publication"
    if "ancestry" in r or "outside africa" in r:
        return "African-ancestry, outside Africa"
    if "no african" in r:
        return "No African country or region"
    if "protocol" in r:
        return "Trial protocol, no results"
    if "non-human host" in r:
        return "Non-human host"
    if "environmental" in r or "food matrix" in r:
        return "Environmental or food matrix"
    if "non-gut" in r or "specimen" in r:
        return "Non-gut specimen"
    return "Other out-of-scope"


def pubmed_counts() -> dict:
    summary_path = DATA / "search_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        identified = int(summary["identified"])
    else:
        identified = None

    rows = list(csv.DictReader((DATA / "candidates_screened.csv").open()))
    unique = len(rows)
    if identified is None:
        identified = unique
    excluded = [r for r in rows if r["screen_decision"] == "exclude"]
    remaining = [r for r in rows if not r["screen_decision"]]
    reasons = Counter(group_reason(r["screen_reason"]) for r in excluded)
    return {
        "identified": identified,
        "unique": unique,
        "duplicates": identified - unique,
        "n_excluded": len(excluded),
        "n_remaining": len(remaining),
        "remaining_pmids": {r["pmid"].strip() for r in remaining if r.get("pmid", "").strip()},
        "reasons": reasons,
    }


def ena_pmid_bridge(remaining_pmids: set[str]) -> dict:
    """Join African ENA cohorts to the screened literature by gated PMID."""
    gated = list(csv.DictReader((DATA / "ena_gated_study_audit.csv").open()))

    def gate_n(g: int) -> int:
        return sum(1 for r in gated if r.get(f"gate{g}", "").lower() == "yes")

    with_pmid = [r for r in gated if (r.get("pmid") or "").strip()]
    in_lit = [r for r in with_pmid if r["pmid"].strip() in remaining_pmids]
    return {
        "africa": len(gated),
        "with_pmid": len(with_pmid),
        "pmid_in_lit": len(in_lit),
        "gate6": gate_n(6),
    }


def main() -> int:
    lit = pubmed_counts()
    ena = ena_pmid_bridge(lit["remaining_pmids"])

    # Drawn at print size, so a point here is a point on the page. The canvas is
    # cropped to the flow and the columns are sized to the longest line, which
    # buys the room to set every label a step up the house scale.
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 0.79))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.99)
    ax.set_xlim(0, 100)
    ax.set_ylim(19, 96)
    ax.axis("off")

    # FancyBboxPatch draws PAD outside the rectangle it is given, so an arrow
    # aimed at the nominal rectangle either stops short of the border or runs
    # under it. Every connector is therefore derived from the padded edge.
    PAD = 0.5

    def box(x, y, w, h, text, fill=PUBMED, edge=PUBMED_EDGE, size=TITLE,
            weight="normal", va="center") -> tuple[float, float, float, float]:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad={PAD},rounding_size=1.3",
                facecolor=fill,
                edgecolor=edge,
                linewidth=0.7,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va=va,
            fontsize=size,
            color=INK,
            zorder=3,
            linespacing=1.3,
            fontweight=weight,
        )
        return (x, y, w, h)

    def arrow(x1, y1, x2, y2, style="-|>", color=NEUTRAL, lw=0.8):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle=style,
                mutation_scale=7,
                linewidth=lw,
                color=color,
                zorder=1,
            )
        )

    def down(upper, lower, color=NEUTRAL, lw=0.8):
        """Connect the bottom border of one box to the top border of the next."""
        x, y, w, h = upper
        arrow(x + w / 2, y - PAD, x + w / 2, lower[1] + lower[3] + PAD,
              color=color, lw=lw)

    def across(left, right, y, color=NEUTRAL, lw=0.8):
        """Connect the right border of one box to the left border of another."""
        arrow(left[0] + left[2] + PAD, y, right[0] - PAD, y, color=color, lw=lw)

    MX, MW = 5, 49
    SX, SW = 58, 38
    cx = MX + MW / 2

    stage_label = lambda y, t, color=INK: ax.text(  # noqa: E731
        1.6, y, t, ha="center", va="center", fontsize=TITLE, color=color,
        rotation=90, fontweight="bold",
    )

    # --- Identification (PubMed / blue) ---
    stage_label(89.5, "Identification", PUBMED_EDGE)
    # Main-column boxes are bold; side panels (exclusions, PMID join) are not.
    identified = box(MX, 85, MW, 9,
                     f"Records identified in PubMed\n$n$ = {lit['identified']:,}",
                     weight="bold")
    duplicates = box(SX, 85, SW, 9,
                     f"Duplicates removed\n$n$ = {lit['duplicates']}",
                     fill=EXCL, edge=EXCL_EDGE)
    across(identified, duplicates, 89.5, color=PUBMED_EDGE)

    # --- Title/abstract screening (PubMed / blue) ---
    stage_label(73.5, "Screening", PUBMED_EDGE)
    screened = box(MX, 69, MW, 9, f"Unique records screened\n$n$ = {lit['unique']:,}",
                   weight="bold")
    down(identified, screened, color=PUBMED_EDGE)

    reasons = lit["reasons"]
    top = reasons.most_common(4)
    tail = sum(v for _, v in reasons.most_common()[4:])
    listed = list(top) + ([("Other out-of-scope", tail)] if tail else [])
    lines = "\n".join(f"{k}  {v}" for k, v in listed)
    excluded = box(SX, 56, SW, 19, "", fill=EXCL, edge=EXCL_EDGE)
    ax.text(SX + SW / 2, 73.8,
            f"Auto-excluded at title/abstract\n$n$ = {lit['n_excluded']}",
            ha="center", va="top", fontsize=TITLE, color=INK, zorder=3, linespacing=1.3)
    ax.text(SX + SW / 2, 68.4, lines, ha="center", va="top", fontsize=LABEL,
            color=INK, zorder=3, linespacing=1.45)
    across(screened, excluded, 73.5, color=PUBMED_EDGE)

    # --- Post-screen literature set (PubMed / blue) ---
    stage_label(57.5, "Literature", PUBMED_EDGE)
    remaining = box(MX, 53, MW, 9,
                    f"Remaining after title/abstract screen\n$n$ = {lit['n_remaining']:,}",
                    fill=PUBMED_STRONG, edge=PUBMED_EDGE, weight="bold")
    down(screened, remaining, color=PUBMED_EDGE)

    # --- Archive (ENA / green) ---
    stage_label(33.5, "Archive", ENA_EDGE)
    cohorts = box(MX, 37, MW, 9,
                  f"African-resident cohorts in ENA\n$n$ = {ena['africa']}",
                  fill=ENA, edge=ENA_EDGE, weight="bold")
    down(remaining, cohorts, color=ENA_EDGE, lw=1.0)

    linked = box(SX, 35, SW, 13, "", fill=ENA_SIDE, edge=ENA_EDGE)
    ax.text(
        SX + SW / 2, 46.5,
        f"ENA cohorts with a linked PMID\n$n$ = {ena['with_pmid']}\n"
        f"in PubMed set\n$n$ = {ena['pmid_in_lit']}",
        ha="center", va="top", fontsize=TITLE, color=INK, zorder=3, linespacing=1.35,
    )
    across(cohorts, linked, 41.5, color=ENA_EDGE)

    # --- Funnel entry (ENA / green) ---
    funnel = box(MX, 21, MW, 9,
                 f"Enter clinical readiness funnel\ngate 1 = {ena['africa']}, gate 6 = {ena['gate6']}",
                 fill=ENA, edge=ENA_EDGE, weight="bold")
    down(cohorts, funnel, color=ENA_EDGE, lw=1.0)

    FIGURES.mkdir(exist_ok=True)
    figstyle.save(fig, FIGURES / "prisma")

    macros = {
        "litIdentified": f"{lit['identified']:,}".replace(",", "{,}"),
        "litUnique": f"{lit['unique']:,}".replace(",", "{,}"),
        "litDuplicates": str(lit["duplicates"]),
        "litAutoExcluded": str(lit["n_excluded"]),
        "litRemaining": f"{lit['n_remaining']:,}".replace(",", "{,}"),
        "litSecondary": str(reasons.get("Secondary publication", 0)),
        "litDiaspora": str(reasons.get("African-ancestry, outside Africa", 0)),
        "litNonHuman": str(reasons.get("Non-human host", 0)),
        "litEnaAfrica": str(ena["africa"]),
        "litEnaWithPmid": str(ena["with_pmid"]),
        "litEnaPmidInLit": str(ena["pmid_in_lit"]),
        "litEnaGateSix": str(ena["gate6"]),
    }
    # Keep retired full-text macros defined so stale drafts do not break the build.
    retired = {
        "litFullText": macros["litRemaining"],
        "litFtRead": "0",
        "litFtExcluded": "0",
        "litFtPending": "0",
        "litRetained": "0",
        "litRetainedAccession": "0",
        "litEnaCited": "0",
    }
    macros.update(retired)

    tex = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
    (REPO / "lit_numbers.tex").write_text(
        "% Generated by scripts/make_prisma_figure.py. Do not edit by hand.\n" + tex + "\n"
    )

    bridge = {
        "identified": lit["identified"],
        "unique": lit["unique"],
        "duplicates": lit["duplicates"],
        "auto_excluded": lit["n_excluded"],
        "remaining": lit["n_remaining"],
        "ena_africa": ena["africa"],
        "ena_with_pmid": ena["with_pmid"],
        "ena_pmid_in_screened_lit": ena["pmid_in_lit"],
        "gate6": ena["gate6"],
        "pmid_definition": "ena_gated_study_audit.pmid",
    }
    (DATA / "prisma_bridge_summary.json").write_text(
        json.dumps(bridge, indent=2) + "\n", encoding="utf-8"
    )

    print(f"wrote {FIGURES / 'prisma.pdf'} and lit_numbers.tex")
    print(
        f"pubmed identified={lit['identified']} unique={lit['unique']} "
        f"excluded={lit['n_excluded']} remaining={lit['n_remaining']}"
    )
    print(
        f"ena africa={ena['africa']} with_pmid={ena['with_pmid']} "
        f"pmid_in_lit={ena['pmid_in_lit']} gate6={ena['gate6']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
