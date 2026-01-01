#!/usr/bin/env python3
"""Render the growth-over-time figure from the ENA survey.

    python scripts/ena_survey.py          # produces data/ena_by_year.csv
    python scripts/make_growth_figure.py  # renders figures/ena_growth.pdf

Three panels, chosen to answer the question honestly rather than flatteringly:

  A  Is African output growing, and is it growing fast enough to catch up?
  B  Is the new data deep enough to be clinically useful?
  C  Is the growth broad, or is it one large cohort at a time?

Panel A is drawn on a log axis on purpose. On a linear axis the African series
is a flat line against the rest of the world and says only "Africa is small",
which is already known. On a log axis a constant vertical distance means a
constant ratio, so the reader can see directly that both series climb at
similar rates and the gap is not closing.

Panel C is the one that matters most and is the least obvious. African output
per year is dominated by whichever large cohort happened to be released, which
is why the share series is too noisy to trend. The falling largest-study share
is the robust signal that capacity is broadening.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle
from figstyle import (ACCENT, AFRICA_FILL, INK, LABEL, OTHER_EDGE, OTHER_FILL,
                      SMALL, TICK, TITLE, WIDTH_IN)

figstyle.apply()

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGURES = REPO / "figures"

SHOTGUN_FILL = "#1f4e79"
AMPLICON_FILL = "#9dbad6"

# Years before this carry a handful of samples in total and stretch the axis
# for no information. The series proper starts when African data does.
FIRST_YEAR = 2014


def load() -> list[dict]:
    path = DATA / "ena_by_year.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_survey.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if int(r["year"]) >= FIRST_YEAR]
    for r in rows:
        for key in ("year", "africa_samples", "africa_shotgun",
                    "africa_studies_releasing", "geotagged_samples",
                    "world_samples"):
            r[key] = int(r[key])
        for key in ("largest_study_share", "africa_share"):
            r[key] = float(r[key])
    return rows


def thousands(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(OTHER_EDGE)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(labelsize=TICK, length=2, width=0.6, colors=INK)
    ax.grid(axis="y", color=OTHER_FILL, linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)


def panel_volume(ax, rows: list[dict], partial: int) -> None:
    years = [r["year"] for r in rows]
    africa = [r["africa_samples"] for r in rows]
    rest = [r["world_samples"] - r["africa_samples"] for r in rows]

    ax.plot(years, rest, color=OTHER_EDGE, linewidth=1.2, marker="o",
            markersize=2.2, label="Rest of world")
    ax.plot(years, africa, color=AFRICA_FILL, linewidth=1.4, marker="o",
            markersize=2.2, label="Africa")
    ax.set_yscale("log")
    thousands(ax)
    style(ax)
    ax.set_ylabel("Samples released (log)", fontsize=LABEL, color=INK)
    ax.set_title("A   Volume", fontsize=TITLE, color=INK, loc="left",
                 fontweight="bold")
    ax.legend(fontsize=SMALL, frameon=False, loc="lower right",
              handlelength=1.4, borderpad=0.2)
    mark_partial(ax, partial)


def panel_depth(ax, rows: list[dict], partial: int) -> None:
    years = [r["year"] for r in rows]
    shotgun = [r["africa_shotgun"] for r in rows]
    amplicon = [r["africa_samples"] - r["africa_shotgun"] for r in rows]

    ax.bar(years, amplicon, color=AMPLICON_FILL, edgecolor="white",
           linewidth=0.3, label="16S")
    ax.bar(years, shotgun, bottom=amplicon, color=SHOTGUN_FILL,
           edgecolor="white", linewidth=0.3, label="Shotgun")
    thousands(ax)
    style(ax)
    ax.set_ylabel("African samples released", fontsize=LABEL, color=INK)
    ax.set_title("B   Depth", fontsize=TITLE, color=INK, loc="left",
                 fontweight="bold")
    ax.legend(fontsize=SMALL, frameon=False, loc="upper left",
              handlelength=1.2, borderpad=0.2)
    mark_partial(ax, partial)


def panel_concentration(ax, rows: list[dict], partial: int) -> None:
    years = [r["year"] for r in rows]
    largest = [r["largest_study_share"] * 100 for r in rows]
    studies = [r["africa_studies_releasing"] for r in rows]

    ax.bar(years, studies, color=OTHER_FILL, edgecolor=OTHER_EDGE,
           linewidth=0.4)
    style(ax)
    ax.set_ylabel("Studies releasing", fontsize=LABEL, color=INK)
    ax.set_title("C   Concentration", fontsize=TITLE, color=INK, loc="left",
                 fontweight="bold")

    twin = ax.twinx()
    twin.plot(years, largest, color=ACCENT, linewidth=1.3, marker="o",
              markersize=2.2)
    twin.set_ylim(0, 100)
    twin.set_ylabel("Largest study (% of year)", fontsize=LABEL, color=ACCENT)
    twin.tick_params(labelsize=TICK, length=2, width=0.6, colors=ACCENT)
    for side in ("top", "left"):
        twin.spines[side].set_visible(False)
    twin.spines["right"].set_color(ACCENT)
    twin.spines["right"].set_linewidth(0.6)
    twin.spines["bottom"].set_color(OTHER_EDGE)
    mark_partial(ax, partial)


def mark_partial(ax, partial: int) -> None:
    """Shade the incomplete year, so its dip is not read as a decline."""
    ax.axvspan(partial - 0.5, partial + 0.5, color=OTHER_FILL, alpha=0.45,
               linewidth=0)


def main() -> None:
    rows = load()
    partial = max(r["year"] for r in rows)
    years = [r["year"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, WIDTH_IN * 0.34))
    panel_volume(axes[0], rows, partial)
    panel_depth(axes[1], rows, partial)
    panel_concentration(axes[2], rows, partial)

    # Every third year, plus the final one only when it will not collide with
    # the tick before it.
    ticks = [y for y in years if (y - years[0]) % 3 == 0]
    if years[-1] - ticks[-1] >= 2:
        ticks.append(years[-1])
    for ax in axes:
        ax.set_xlim(years[0] - 0.7, years[-1] + 0.7)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=TICK)

    fig.text(0.5, -0.02,
             f"{partial} is a partial year (shaded). Dates are ENA "
             "first-public dates, not collection dates.",
             ha="center", fontsize=SMALL, color=OTHER_EDGE)

    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout(pad=0.5, w_pad=1.6)
    figstyle.save(fig, FIGURES / "ena_growth")
    plt.close(fig)
    print("wrote figures/ena_growth.pdf and figures/ena_growth.png")


if __name__ == "__main__":
    main()
