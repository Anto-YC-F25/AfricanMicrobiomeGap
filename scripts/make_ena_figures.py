#!/usr/bin/env python3
"""Render the archive figure from the ENA survey.

    python scripts/ena_survey.py        # produces the inputs
    python scripts/make_ena_figures.py  # renders figures/ena_archive.pdf

Reads ``data/ena_country_counts.csv`` and ``data/ena_summary.json``, so the
figure and the numbers in the paper come from the same computation. Unlike
``make_figures.py`` this needs no synthetic-data stamp: every value here is a
real count pulled from the public archive.

Three panels answer three different questions:

  A  Where in Africa does the data come from, and where is there none at all?
  B  How does the continent compare with the countries that dominate the record?
  C  Is African data shallower than average, or just scarcer?

Panel C exists to prevent an easy misreading. The intuition is that African
cohorts are mostly 16S and therefore too shallow to resolve drug-metabolising
genes. The archive says the depth mix is close to the global one, and that the
real deficit is volume. The figure should make the reader believe the true
finding, not the expected one.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle
# Palette, point sizes, page width, and the paper's typeface all come from the
# shared style module, so every figure in the paper is set the same way.
from figstyle import (ACCENT, AFRICA_FILL, BORDER, INK, LABEL, OTHER_EDGE,
                      OTHER_FILL, SMALL, TICK, TITLE, WIDTH_IN, ZERO_EDGE,
                      ZERO_FILL)
from search_studies import COUNTRIES

figstyle.apply()

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGURES = REPO / "figures"

UN_MEMBER_STATES = {k for k in COUNTRIES if k != "ESH"}

# Natural Earth 1:50m admin-0 boundaries, cached under data/geo/. The 1:110m
# tier is a tenth the size but drops the island states, and five of the
# countries with no data at all are islands, so the coarse tier would quietly
# improve the picture it is meant to document.
BOUNDARY_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_50m_admin_0_countries.geojson"
)
BOUNDARIES = DATA / "geo" / "ne_50m_admin_0_countries.geojson"

# Natural Earth codes that differ from the ISO3 codes used elsewhere here.
# Somaliland is not a UN member and is merged into Somalia; both hold no data,
# so the merge changes nothing but the number of outlines drawn.
NE_TO_ISO3 = {"SDS": "SSD", "SOL": "SOM"}

# Africa Albers Equal Area Conic. An equal-area projection matters for a
# choropleth: in plate carree, Chad and Niger inflate relative to Nigeria and
# the eye reads the empty Sahara as more of the continent than it is.
CRS_AFRICA = "ESRI:102022"

# Classed rather than continuous, because the counts span two orders of
# magnitude and a linear ramp would render everything below Malawi as one
# indistinguishable pale wash. Class breaks are round numbers, not quantiles,
# so a reader can map a colour back to a count.
SCALE = (
    (1, 250, "#d3dfec", "1\u2013249"),
    (250, 1000, "#9dbad6", "250\u2013999"),
    (1000, 2000, "#4f7ea9", "1,000\u20131,999"),
    (2000, float("inf"), AFRICA_FILL, "2,000+"),
)

# Below this projected area a country is a few pixels across at print size, so
# it also gets a marker. All five such countries are island states with no
# data, and dropping them would understate the emptiness the panel documents.
TINY_AREA_M2 = 8e9


def colour_for(samples: int) -> str:
    for low, high, colour, _ in SCALE:
        if low <= samples < high:
            return colour
    return ZERO_FILL


def load() -> tuple[list[dict], dict]:
    path = DATA / "ena_country_counts.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing. Run scripts/ena_survey.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((DATA / "ena_summary.json").read_text())
    return rows, summary


def african_by_iso(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Collapse country strings onto ISO3, since ENA spells some two ways."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        iso3 = row["iso3"].strip()
        if not iso3:
            continue
        acc = out.setdefault(iso3, {"runs": 0, "samples": 0, "studies": 0})
        acc["runs"] += int(row["runs"])
        acc["samples"] += int(row["samples"])
        acc["studies"] += int(row["studies"])
    return out


def boundaries() -> gpd.GeoDataFrame:
    """African country outlines, keyed by the ISO3 codes used in this repo."""
    if not BOUNDARIES.exists():
        BOUNDARIES.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {BOUNDARY_URL}")
        urllib.request.urlretrieve(BOUNDARY_URL, BOUNDARIES)

    world = gpd.read_file(BOUNDARIES)
    world["iso3"] = world["ADM0_A3"].replace(NE_TO_ISO3)
    # Selecting on ISO3 rather than on Natural Earth's CONTINENT field, which
    # files Mauritius and Seychelles under "Seven seas (open ocean)". Western
    # Sahara is drawn for cartographic completeness but is not a UN member and
    # is excluded from every count in the paper.
    africa = world[world["iso3"].isin(UN_MEMBER_STATES | {"SAH"})].copy()
    africa = africa.dissolve(by="iso3", as_index=False)
    return africa.to_crs(CRS_AFRICA)


def panel_map(ax, africa: dict[str, dict[str, int]]) -> None:
    # african_by_iso collapses the worldwide table, so the African members have
    # to be selected here. Without this the subtitle counts all 122 countries
    # with data against the 54 African ones and reports a negative absence.
    counts = {i: v["samples"] for i, v in africa.items()
              if i in UN_MEMBER_STATES and v["samples"] > 0}
    shapes = boundaries()
    shapes["samples"] = shapes["iso3"].map(counts).fillna(0).astype(int)

    shapes.plot(ax=ax, color=[colour_for(n) for n in shapes["samples"]],
                edgecolor=BORDER, linewidth=0.25)

    tiny = shapes[shapes.geometry.area < TINY_AREA_M2]
    for _, row in tiny.iterrows():
        point = row.geometry.representative_point()
        ax.plot(point.x, point.y, marker="o", markersize=2.2,
                markerfacecolor=colour_for(row["samples"]),
                markeredgecolor=ZERO_EDGE, markeredgewidth=0.35, zorder=4)

    ax.set_aspect("equal")
    ax.axis("off")
    # Title and subtitle are drawn as text rather than via set_title, whose
    # padding is measured from the axes box; with an equal-aspect map that box
    # is taller than the drawn continent and the title lands off the canvas.
    absent = len(UN_MEMBER_STATES) - len(counts)
    ax.text(0.0, 1.045, "A   Samples per country", transform=ax.transAxes,
            fontsize=TITLE, color=INK, va="bottom")
    ax.text(0.0, 1.005, f"{len(counts)} countries with data, {absent} with none",
            transform=ax.transAxes, fontsize=SMALL, color=INK, va="bottom")

    handles = [Patch(facecolor=c, edgecolor=BORDER, linewidth=0.25, label=lab)
               for _, _, c, lab in SCALE]
    handles.append(Patch(facecolor=ZERO_FILL, edgecolor=BORDER, linewidth=0.25,
                         label="none"))
    ax.legend(handles=handles, loc="lower left", fontsize=SMALL, frameon=False,
              handlelength=1.1, handleheight=0.9, handletextpad=0.4,
              labelspacing=0.35, borderpad=0.0,
              bbox_to_anchor=(-0.02, -0.02), title="samples",
              title_fontsize=SMALL, alignment="left")


def panel_global(ax, rows: list[dict], summary: dict) -> None:
    known = summary["known_country_runs"]
    top = sorted(((r["country"], int(r["runs"])) for r in rows
                  if r["african"] == "no"), key=lambda kv: -kv[1])[:7]
    bars = sorted(top + [("All Africa", summary["africa_runs"])],
                  key=lambda kv: kv[1])

    labels = [b[0] for b in bars]
    values = [b[1] for b in bars]
    is_africa = [lab == "All Africa" for lab in labels]

    ax.barh(range(len(bars)), values, height=0.7, linewidth=0.5,
            color=[AFRICA_FILL if a else OTHER_FILL for a in is_africa],
            edgecolor=["none" if a else OTHER_EDGE for a in is_africa])
    for i, v in enumerate(values):
        ax.text(v + known * 0.012, i, f"{v / known:.1%}", va="center",
                fontsize=SMALL, color=INK)

    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels(labels, fontsize=TICK)
    ax.get_yticklabels()[is_africa.index(True)].set_fontweight("bold")
    ax.set_xlabel("sequencing runs", fontsize=LABEL, labelpad=1)
    ax.tick_params(axis="x", labelsize=TICK, pad=1)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.set_xlim(0, max(values) * 1.22)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:,.0f}k"))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("B   Africa against single countries", fontsize=TITLE,
                 color=INK, loc="left", pad=3)


def panel_depth(ax, summary: dict) -> None:
    groups = [
        ("Africa", summary["africa_16S_runs"], summary["africa_shotgun_runs"]),
        ("Global", summary["global_16S_runs"], summary["global_shotgun_runs"]),
    ]
    width = 0.3
    for i, (_, n16, nwgs) in enumerate(groups):
        total = n16 + nwgs
        for offset, value, fill, edge in (
            (-width / 2, 100 * n16 / total, OTHER_FILL, OTHER_EDGE),
            (width / 2, 100 * nwgs / total, AFRICA_FILL, "none"),
        ):
            ax.bar(i + offset, value, width, color=fill, edgecolor=edge,
                   linewidth=0.5)
            ax.text(i + offset, value + 2.5, f"{value:.0f}%", ha="center",
                    fontsize=SMALL, color=INK)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups], fontsize=LABEL)
    ax.set_ylabel("share of runs", fontsize=LABEL, labelpad=1)
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.55, 1.75)
    ax.tick_params(axis="y", labelsize=TICK, pad=1)
    ax.tick_params(axis="x", length=0, pad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="s", linestyle="", color="none", markersize=4,
               markerfacecolor=OTHER_FILL, markeredgecolor=OTHER_EDGE,
               label="16S"),
        Line2D([], [], marker="s", linestyle="", color="none", markersize=4,
               markerfacecolor=AFRICA_FILL, label="shotgun"),
    ], loc="upper right", fontsize=SMALL, frameon=False, handletextpad=0.3,
        labelspacing=0.3, borderpad=0.0)
    ax.set_title("C   Depth mix, Africa and worldwide", fontsize=TITLE,
                 color=INK, loc="left", pad=3)

    awgs, gwgs = summary["africa_shotgun_runs"], summary["global_shotgun_runs"]
    ax.text(0.5, -0.36, f"Africa: {awgs:,} of {gwgs:,} shotgun runs worldwide "
            f"({awgs / gwgs:.1%})", transform=ax.transAxes, ha="center",
            fontsize=SMALL, color=ACCENT)


def main() -> None:
    rows, summary = load()
    fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * 0.60))
    grid = fig.add_gridspec(2, 2, width_ratios=[0.92, 1.0],
                            height_ratios=[1.0, 0.86],
                            wspace=0.06, hspace=0.85,
                            left=0.005, right=0.985, top=0.91, bottom=0.11)
    panel_map(fig.add_subplot(grid[:, 0]), african_by_iso(rows))
    panel_global(fig.add_subplot(grid[0, 1]), rows, summary)
    panel_depth(fig.add_subplot(grid[1, 1]), summary)

    FIGURES.mkdir(exist_ok=True)
    figstyle.save(fig, FIGURES / "ena_archive")
    plt.close(fig)
    print(f"wrote {FIGURES / 'ena_archive.pdf'}")


if __name__ == "__main__":
    main()
