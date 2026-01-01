#!/usr/bin/env python3
"""Render the HIV transfer figure from the deep evaluation.

    python experiments/hiv_abundance/scripts/phase3_transfer_deep_eval.py
    python scripts/make_hiv_transfer_figure.py   # -> figures/hiv_transfer_matrix.pdf

Reads ``deep_transfer.json`` so the figure and the macros in ``hiv_numbers.tex``
come from the same computation.

Three panels answer three different questions:

  A  Does an HIV signature learned in one cohort work in another?
  B  Is the answer an artefact of one model class?
  C  Is the answer an artefact of our bioinformatic pipeline?

Panel C exists to close the obvious objection. Boston, Botswana, and Uganda
arrive as published genus tables while Aurora, San Diego, and Amsterdam pass
through our own pipeline, so a sceptic will read every failure as a batch
effect. The panel shows that transfer across pipelines succeeds and transfer
within a pipeline fails, which is the opposite of what a batch effect predicts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle
from figstyle import ACCENT, INK, LABEL, SMALL, TICK, TITLE, WIDTH_IN

figstyle.apply()

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "experiments" / "hiv_abundance" / "results" / "ml_deep_transfer" / "deep_transfer.json"
FIGURES = REPO / "figures"

COHORTS = ["aurora", "san_diego", "boston", "amsterdam", "botswana", "uganda"]
LABELS = ["Aurora\nUSA", "San Diego\nUSA", "Boston\nUSA", "Amsterdam\nNLD", "Botswana\nBWA", "Uganda\nUGA"]
US = {"aurora", "san_diego", "boston"}
AFRICA = {"botswana", "uganda"}
MODELS = ["rf", "l1", "hgb", "svm"]
MODEL_LABELS = {"rf": "Random\nforest", "l1": "L1 logistic", "hgb": "Gradient\nboosting", "svm": "RBF SVM"}
PRIMARY = "rf"

GOOD = "#1f4e79"


def cell_table(contrasts: list[dict], model: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for c in contrasts:
        if c.get("family") != "matrix" or c.get("model") != model or c.get("skipped"):
            continue
        stem = c["name"][len("matrix_") :].rsplit(f"_{model}", 1)[0]
        tr, te = stem.split("_to_")
        a = c.get("auroc")
        if isinstance(a, float) and a == a:
            out[(tr, te)] = a
    return out


def block_means(cells: dict[tuple[str, str], float]) -> dict[str, float]:
    def mean(pairs):
        v = [cells[p] for p in pairs if p in cells]
        return float(np.mean(v)) if v else float("nan")

    diag = mean([(c, c) for c in COHORTS])
    within_us = mean([(a, b) for a in US for b in US if a != b])
    within_af = mean([(a, b) for a in AFRICA for b in AFRICA if a != b])
    cross = mean(
        [
            (a, b)
            for a in COHORTS
            for b in COHORTS
            if a != b
            and not (a in US and b in US)
            and not (a in AFRICA and b in AFRICA)
        ]
    )
    return {"diag": diag, "within_us": within_us, "within_af": within_af, "cross": cross}


def main() -> int:
    d = json.loads(SRC.read_text())
    contrasts = d["contrasts"]
    by_name = {c["name"]: c for c in contrasts if not c.get("skipped")}
    cells = cell_table(contrasts, PRIMARY)

    fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * 1.01))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.26, 1.0], height_ratios=[1.0, 0.72],
        wspace=0.60, hspace=0.68, left=0.135, right=0.985, top=0.90, bottom=0.13,
    )

    # ---- Panel A: transfer matrix -------------------------------------------------
    ax = fig.add_subplot(gs[:, 0])
    M = np.full((len(COHORTS), len(COHORTS)), np.nan)
    for i, tr in enumerate(COHORTS):
        for j, te in enumerate(COHORTS):
            if (tr, te) in cells:
                M[i, j] = cells[(tr, te)]

    norm = TwoSlopeNorm(vmin=0.25, vcenter=0.5, vmax=0.86)
    im = ax.imshow(M, cmap="RdBu", norm=norm, aspect="auto")

    for i in range(len(COHORTS)):
        for j in range(len(COHORTS)):
            if np.isnan(M[i, j]):
                continue
            v = M[i, j]
            strong = abs(v - 0.5) > 0.19
            ax.text(
                j, i, f"{v:.2f}",
                ha="center", va="center", fontsize=TICK,
                color="white" if strong else INK,
                fontweight="bold" if i == j else "normal",
            )
    # Ring the diagonal: these are the numbers a paper reports, and they are the
    # only ones that look good.
    for i in range(len(COHORTS)):
        ax.add_patch(
            plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.35, zorder=5)
        )

    ax.set_xticks(range(len(COHORTS)))
    ax.set_xticklabels(LABELS, fontsize=TICK, rotation=45, ha="right")
    ax.set_yticks(range(len(COHORTS)))
    ax.set_yticklabels(LABELS, fontsize=TICK)
    ax.set_xlabel("Tested on", fontsize=LABEL, color=INK, labelpad=1)
    ax.set_ylabel("Trained on", fontsize=LABEL, color=INK)
    ax.set_title("A  Transfer AUROC, random forest", fontsize=TITLE, color=INK, loc="left", pad=6)
    ax.tick_params(length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.20, orientation="horizontal", location="bottom")
    cb.set_ticks([0.25, 0.5, 0.86])
    cb.set_ticklabels(["0.25 inverted", "0.50 chance", "0.86"], fontsize=SMALL)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=1.5)

    # ---- Panel B: does every model agree? -----------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    groups = ["diag", "within_us", "cross"]
    gl = ["Within\ncohort", "Within\nUS", "Across\ncontinent"]
    width = 0.2
    xs = np.arange(len(groups))
    hatches = ["", "///", "...", "xxx"]
    for k, m in enumerate(MODELS):
        bm = block_means(cell_table(contrasts, m))
        vals = [bm[g] for g in groups]
        ax.bar(
            xs + (k - 1.5) * width, vals, width * 0.92,
            color=[GOOD if v >= 0.5 else ACCENT for v in vals],
            alpha=0.72, hatch=hatches[k],
            edgecolor="white", linewidth=0.35,
        )
    ax.axhline(0.5, color=INK, lw=0.8, ls="--")
    ax.text(2.46, 0.515, "chance", fontsize=SMALL, color=INK, ha="right")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#8a9bad", alpha=0.72, hatch=hatches[k],
                      edgecolor="white", linewidth=0.35)
        for k in range(len(MODELS))
    ]
    ax.legend(
        handles, [MODEL_LABELS[m].replace("\n", " ") for m in MODELS],
        fontsize=SMALL * 0.9, ncol=2, frameon=False, loc="upper right",
        bbox_to_anchor=(1.02, 1.26), handlelength=1.1, handleheight=0.9,
        columnspacing=0.7, handletextpad=0.35, labelspacing=0.25,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(gl, fontsize=TICK)
    ax.set_ylim(0.2, 0.9)
    ax.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax.tick_params(labelsize=TICK, length=2)
    ax.set_ylabel("AUROC", fontsize=LABEL)
    ax.set_title("B  All four models agree", fontsize=TITLE, color=INK, loc="left", pad=5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # ---- Panel C: the pipeline control --------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ctrl = [
        ("US$\\rightarrow$Boston", "us_batch_to_boston_rf", "across"),
        ("US$\\rightarrow$Amsterdam", "us_batch_to_amsterdam_rf", "same"),
        ("Boston$\\rightarrow$Uganda", "boston_to_uganda_rf", "same"),
    ]
    vals = [by_name[k].get("auroc", np.nan) for _, k, _ in ctrl]
    ys = np.arange(len(ctrl))[::-1]
    ax.barh(
        ys, vals, 0.6,
        color=[GOOD if v >= 0.5 else ACCENT for v in vals],
        edgecolor=INK, linewidth=0.3, alpha=0.75,
    )
    # Values sit inside the bar. Outside, the 0.48 label would straddle the
    # dashed chance line it is there to be compared against.
    for y, v, (lab, _, pipe) in zip(ys, vals, ctrl):
        ax.text(v - 0.015, y, f"{v:.2f}", va="center", ha="right",
                fontsize=TICK, color="white")
        ax.text(0.018, y + 0.34, f"{'different' if pipe == 'across' else 'same'} pipeline",
                fontsize=SMALL * 0.9, color=INK, alpha=0.75, va="center")
    ax.axvline(0.5, color=INK, lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for lab, _, _ in ctrl], fontsize=TICK)
    ax.set_xlim(0, 0.85)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.tick_params(labelsize=TICK, length=2)
    ax.set_xlabel("AUROC", fontsize=LABEL)
    ax.set_title("C  Pipeline is not the cause", fontsize=TITLE, color=INK, loc="left", pad=5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    FIGURES.mkdir(exist_ok=True)
    figstyle.save(fig, FIGURES / "hiv_transfer_matrix")
    print(f"wrote {FIGURES / 'hiv_transfer_matrix.pdf'}")

    for m in MODELS:
        print(m, {k: round(v, 3) for k, v in block_means(cell_table(contrasts, m)).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
