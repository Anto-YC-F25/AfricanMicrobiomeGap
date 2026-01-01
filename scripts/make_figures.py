#!/usr/bin/env python3
"""Render the two paper figures from the extraction table.

    python scripts/make_figures.py --studies data/studies_seed.csv

Writes ``figures/funnel.pdf`` and ``figures/africa_map.pdf``, plus PNG copies
for quick viewing. Gate logic is imported from ``scripts/gates.py`` so the
figures and the numbers quoted in the paper cannot drift apart.

Any row whose ``study_id`` starts with ``SYNTH`` marks the whole run as
synthetic, and both figures are stamped with a warning. Real numbers must never
leave this pipeline wearing the same clothes as placeholder numbers.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle
from figstyle import (ACCENT, AFRICA_FILL, INK, LABEL, OTHER_EDGE, OTHER_FILL,
                      SMALL, TICK, TITLE, WIDTH_IN, ZERO_EDGE, ZERO_FILL)
from gates import GATES, deep_sequenced, funnel_counts, largest_drop, passes_through, retention

figstyle.apply()

REPO = Path(__file__).resolve().parent.parent
FIGURES = REPO / "figures"

# Local names for the two roles the funnel gives the shared palette.
ALL_FILL = OTHER_FILL
ALL_EDGE = OTHER_EDGE
DEEP_FILL = AFRICA_FILL
WARN = ACCENT

# Approximate country centroids (latitude, longitude). The map is a schematic
# bubble chart rather than a projection, so degree-level accuracy is enough and
# no shapefile dependency is needed.
CENTROIDS: dict[str, tuple[float, float]] = {
    "DZA": (28.0, 2.6), "AGO": (-12.3, 17.5), "BEN": (9.6, 2.3), "BWA": (-22.2, 23.8),
    "BFA": (12.3, -1.6), "BDI": (-3.4, 29.9), "CPV": (15.9, -23.9), "CMR": (5.7, 12.7),
    "CAF": (6.6, 20.9), "TCD": (15.4, 18.7), "COM": (-11.6, 43.3), "COG": (-0.8, 15.2),
    "COD": (-2.9, 23.6), "DJI": (11.8, 42.6), "EGY": (26.5, 29.9), "GNQ": (1.7, 10.5),
    "ERI": (15.4, 38.8), "SWZ": (-26.5, 31.5), "ETH": (8.6, 39.6), "GAB": (-0.6, 11.8),
    "GMB": (13.4, -15.4), "GHA": (7.9, -1.2), "GIN": (10.4, -10.9), "GNB": (12.0, -14.9),
    "CIV": (7.6, -5.6), "KEN": (0.6, 37.9), "LSO": (-29.6, 28.2), "LBR": (6.4, -9.3),
    "LBY": (27.0, 18.0), "MDG": (-19.4, 46.7), "MWI": (-13.2, 34.3), "MLI": (17.3, -3.5),
    "MRT": (20.3, -10.3), "MUS": (-20.3, 57.6), "MAR": (31.9, -6.9), "MOZ": (-17.3, 35.5),
    "NAM": (-22.1, 17.2), "NER": (17.4, 9.4), "NGA": (9.6, 8.1), "RWA": (-2.0, 29.9),
    "STP": (0.2, 6.6), "SEN": (14.4, -14.5), "SYC": (-4.7, 55.5), "SLE": (8.6, -11.8),
    "SOM": (5.2, 46.2), "ZAF": (-29.0, 25.1), "SSD": (7.3, 30.3), "SDN": (15.9, 29.9),
    "TZA": (-6.3, 34.9), "TGO": (8.6, 1.0), "TUN": (34.1, 9.6), "UGA": (1.3, 32.4),
    "ZMB": (-13.5, 27.8), "ZWE": (-19.0, 29.9), "ESH": (24.5, -13.0),
}

# Each stratum lists (stored value, label drawn on the bar). Stored values are
# compared lowercased, so they must be written lowercase here.
STRATA = (
    ("sequencing_method", "Sequencing depth",
     [("16s", "16S"), ("shotgun", "shotgun"), ("multiomic", "multi-omic"), ("other", "other")]),
    ("age_group", "Age group",
     [("paediatric", "paediatric"), ("adult", "adult"), ("mixed", "mixed")]),
    ("setting", "Setting",
     [("urban", "urban"), ("peri_urban", "peri-urban"), ("rural", "rural"),
      ("traditional", "traditional"), ("mixed", "mixed")]),
)
STRATUM_COLOURS = ["#1f4e79", "#4a86b8", "#9dc3e6", "#d6e4f0", "#efefef"]

# Small countries are nudged apart so their markers and labels stay legible.
# The map is schematic, and the caption says so.
DISPLACE: dict[str, tuple[float, float]] = {
    "GMB": (2.4, -0.4), "GNB": (-1.6, -1.6), "SLE": (-0.8, -1.6), "LBR": (-1.8, -0.8),
    "TGO": (-2.2, -0.4), "BEN": (2.4, 0.8), "STP": (-2.0, -2.0), "GNQ": (1.8, -1.4),
    "BDI": (-1.8, -1.2), "RWA": (0.8, -1.0), "SWZ": (0.4, 3.2), "LSO": (-2.0, 1.8),
    "COM": (0.0, 2.0), "DJI": (1.6, 2.2), "ERI": (1.2, 0.6), "CPV": (1.4, -1.6),
}


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if any(v.strip() for v in row.values())]
    if not rows:
        raise SystemExit(f"{path} contains no data rows.")
    return rows


def is_synthetic(rows: list[dict[str, str]]) -> bool:
    return any(row.get("study_id", "").upper().startswith("SYNTH") for row in rows)


def stamp_if_synthetic(fig, synthetic: bool) -> None:
    if not synthetic:
        return
    fig.text(
        0.5, 0.5, "SYNTHETIC PLACEHOLDER DATA",
        fontsize=TITLE * 2.4, color=WARN, alpha=0.16, ha="center", va="center",
        rotation=24, fontweight="bold", zorder=50,
    )


def _band_half(count: int, widest: int, floor: float = 0.028) -> float:
    """Half-width of a funnel band.

    Counts are proportional to the entry gate, but a non-zero band is never
    drawn thinner than ``floor`` so a final n=1 survivor remains visible.
    """
    if count <= 0:
        return 0.0
    return max(count / widest / 2, floor)


def draw_funnel(rows: list[dict[str, str]], synthetic: bool) -> None:
    """Nested funnel: all studies, with the deep-sequenced subset inside it."""
    deep_rows = [row for row in rows if deep_sequenced(row)]
    counts = funnel_counts(rows)
    deep_counts = funnel_counts(deep_rows)
    ratios = retention(counts)
    widest = max(counts) or 1

    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 0.56))
    band_h, gap = 0.62, 0.28
    halves = [_band_half(n, widest) for n in counts]
    deep_halves = [
        min(_band_half(n, widest, floor=0.016), halves[i] * 0.92) if n else 0.0
        for i, n in enumerate(deep_counts)
    ]

    for index, gate in enumerate(GATES):
        top = -index * (band_h + gap)
        bottom = top - band_h
        half = halves[index]
        deep_half = deep_halves[index]

        ax.add_patch(Rectangle((-half, bottom), 2 * half, band_h,
                               facecolor=ALL_FILL, edgecolor=ALL_EDGE, linewidth=1.1, zorder=2))
        if deep_counts[index]:
            ax.add_patch(Rectangle((-deep_half, bottom), 2 * deep_half, band_h,
                                   facecolor=DEEP_FILL, edgecolor="none", zorder=3))
        if counts[index] == 0:
            ax.plot([0], [bottom + band_h / 2], marker="x", color=WARN, markersize=4, zorder=4)

        # Taper connecting this band to the next.
        if index + 1 < len(GATES):
            next_half = halves[index + 1]
            next_top = bottom - gap
            ax.add_patch(Polygon(
                [(-half, bottom), (half, bottom), (next_half, next_top), (-next_half, next_top)],
                facecolor=ALL_FILL, edgecolor="none", alpha=0.45, zorder=1))

        ax.text(-0.60, bottom + band_h / 2,
                f"Gate {gate.number}  {gate.short}",
                ha="right", va="center", fontsize=LABEL, color=INK)

        label = f"$n$ = {counts[index]}"
        if ratios[index] is not None:
            label += f"   (retained {ratios[index] * 100:.0f}%)"
        label += f"\nshotgun $n$ = {deep_counts[index]}"
        ax.text(0.60, bottom + band_h / 2, label, ha="left", va="center",
                fontsize=SMALL, color=INK, linespacing=1.4)

    drop = largest_drop(counts)
    survive = "survives" if counts[-1] == 1 else "survive"
    ax.set_title(
        f"Clinical readiness of the African gut microbiome record\n"
        f"{counts[0]} studies enter, {counts[-1]} {survive} all six gates; "
        f"largest single loss at gate {drop}",
        fontsize=TITLE, color=INK, pad=6)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=ALL_FILL, edgecolor=ALL_EDGE, label="All studies"),
        Rectangle((0, 0), 1, 1, facecolor=DEEP_FILL, edgecolor="none",
                  label="Shotgun or multi-omic only"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06),
              ncol=2, frameon=False, fontsize=SMALL)

    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(-len(GATES) * (band_h + gap) - 0.05, 0.55)
    ax.axis("off")
    stamp_if_synthetic(fig, synthetic)
    fig.tight_layout()
    figstyle.save(fig, FIGURES / "funnel")
    plt.close(fig)


def country_counts(rows: list[dict[str, str]]) -> Counter:
    tally: Counter = Counter()
    for row in rows:
        for code in str(row.get("countries", "")).split(";"):
            code = code.strip().upper()
            if code:
                tally[code] += 1
    return tally


# Positions tried around a marker, in points, in order of preference. Below the
# marker reads best; the ring widens only when the near positions are taken.
LABEL_OFFSETS = (
    (0, -6.5), (0, 6.0), (11, -1.5), (-11, -1.5),
    (9, -6.0), (-9, -6.0), (9, 5.5), (-9, 5.5),
    (0, -12.5), (0, 12.0), (17, -1.5), (-17, -1.5),
)
# Half-width of the box a marker is allowed to reserve, in points. The largest
# marker is 45 square points, so a radius near four points covers every dot.
MARKER_PAD = 4.5


def place_labels(annotations, marker_xy, ax, renderer) -> None:
    """Nudge country labels until none overlaps another label or a marker.

    Hand-tuned offsets go stale the moment the counts change, so the position
    is searched instead, against the real text extents the renderer reports
    rather than an estimate of them. Each label takes the first offset in
    ``LABEL_OFFSETS`` that is clear. Labels in the densest neighbourhoods are
    placed first, because they have the fewest free positions to choose from.
    """
    from matplotlib.transforms import Bbox

    points = ax.transData.transform(marker_xy)
    reserved = [
        Bbox.from_extents(px - MARKER_PAD, py - MARKER_PAD,
                          px + MARKER_PAD, py + MARKER_PAD)
        for px, py in points
    ]

    def crowding(item) -> float:
        _, (px, py) = item
        return -sum(1 for qx, qy in points
                    if abs(qx - px) < 34 and abs(qy - py) < 26)

    placed: list = []
    for annotation, _ in sorted(zip(annotations, points), key=crowding):
        box = None
        for offset in LABEL_OFFSETS:
            annotation.set_position(offset)
            box = annotation.get_window_extent(renderer=renderer)
            if not any(box.overlaps(other) for other in placed + reserved):
                break
        placed.append(box)


def draw_map(rows: list[dict[str, str]], synthetic: bool) -> None:
    tally = country_counts(rows)
    unknown = sorted(set(tally) - set(CENTROIDS))
    if unknown:
        print(f"warning: no centroid for {', '.join(unknown)} -- omitted from the map",
              file=sys.stderr)

    fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * 0.62))
    grid = fig.add_gridspec(3, 2, width_ratios=[2.05, 1.0], hspace=0.95, wspace=0.30)
    ax_map = fig.add_subplot(grid[:, 0])

    positions = {
        code: (lon + DISPLACE.get(code, (0.0, 0.0))[1], lat + DISPLACE.get(code, (0.0, 0.0))[0])
        for code, (lat, lon) in CENTROIDS.items()
    }
    busiest = max(tally.values()) if tally else 1

    zero_x, zero_y, has_x, has_y, sizes, colours = [], [], [], [], [], []
    for code, (x, y) in positions.items():
        n = tally.get(code, 0)
        if n:
            has_x.append(x)
            has_y.append(y)
            sizes.append(9 + 36 * n / busiest)
            colours.append(n)
        else:
            zero_x.append(x)
            zero_y.append(y)

    ax_map.scatter(zero_x, zero_y, s=5.5, facecolor=ZERO_FILL, edgecolor=ZERO_EDGE,
                   linewidth=0.5, zorder=2)
    scatter = ax_map.scatter(has_x, has_y, s=sizes, c=colours, cmap="YlGnBu",
                             edgecolor=INK, linewidth=0.4, zorder=3)

    # At print width only the contributing countries can carry a legible label,
    # and only the code fits: the count is already in the colour and the marker
    # size, and repeating it doubles the label width and collides the West
    # African cluster. A country with no data stays as a grey marker, which is
    # what the panel is for; the absent countries are named in Appendix~C.
    labelled = [(code, positions[code]) for code in positions if tally.get(code, 0)]
    annotations = [
        ax_map.annotate(code, point, textcoords="offset points",
                        xytext=LABEL_OFFSETS[0], ha="center", va="center",
                        fontsize=TICK * 0.92, color=INK, zorder=4)
        for code, point in labelled
    ]

    if colours:
        bar = fig.colorbar(scatter, ax=ax_map, orientation="horizontal",
                           fraction=0.040, pad=0.03, aspect=34)
        bar.set_label("Included studies per country", fontsize=LABEL)
        bar.ax.tick_params(labelsize=TICK, width=0.5, length=2)
        bar.outline.set_linewidth(0.5)
    ax_map.set_title(
        f"Study output by country of participant residence\n"
        f"{sum(1 for c in CENTROIDS if tally.get(c, 0) == 0)} of {len(CENTROIDS)} "
        f"countries contribute no included study",
        fontsize=TITLE, color=INK, pad=4)
    ax_map.set_xlim(-35, 64)
    ax_map.set_ylim(-40, 42)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for spine in ax_map.spines.values():
        spine.set_visible(False)

    gate4 = [row for row in rows if passes_through(row, 4)]
    for position, (field, title, order) in enumerate(STRATA):
        ax = fig.add_subplot(grid[position, 1])
        present: list[int] = []
        for offset, subset in enumerate((rows, gate4)):
            total = len(subset) or 1
            left = 0.0
            counts = Counter(str(r.get(field, "")).strip().lower() for r in subset)
            for colour_index, (key, label) in enumerate(order):
                share = 100 * counts.get(key, 0) / total
                if share <= 0:
                    continue
                if colour_index not in present:
                    present.append(colour_index)
                ax.barh(offset, share, left=left, height=0.58,
                        color=STRATUM_COLOURS[colour_index % len(STRATUM_COLOURS)],
                        edgecolor="white", linewidth=0.5)
                if share >= 22:
                    ax.text(left + share / 2, offset, label, ha="center", va="center",
                            fontsize=SMALL * 0.9,
                            color="white" if colour_index < 2 else INK)
                left += share
        ax.set_yticks([0, 1])
        ax.set_yticklabels([f"All\n$n$={len(rows)}", f"Gate 4+\n$n$={len(gate4)}"],
                           fontsize=TICK)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0%", "50%", "100%"], fontsize=TICK)
        ax.set_title(title, fontsize=LABEL, color=INK, loc="left", pad=3)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        # Legend covers every category present, including slivers too narrow to
        # carry an inline label.
        ax.legend(
            handles=[Rectangle((0, 0), 1, 1,
                               facecolor=STRATUM_COLOURS[i % len(STRATUM_COLOURS)],
                               edgecolor="white", label=order[i][1])
                     for i in sorted(present)],
            loc="upper center", bbox_to_anchor=(0.5, -0.34),
            ncol=2 if len(present) > 3 else max(len(present), 1),
            frameon=False, fontsize=SMALL * 0.9,
            handlelength=0.9, handleheight=0.8, columnspacing=0.8)

    stamp_if_synthetic(fig, synthetic)

    # Labels are placed last, once the axes limits and the colorbar have fixed
    # the data-to-display transform they are measured against.
    fig.canvas.draw()
    place_labels(annotations, [point for _, point in labelled], ax_map,
                 fig.canvas.get_renderer())

    figstyle.save(fig, FIGURES / "africa_map")
    plt.close(fig)


def report(rows: list[dict[str, str]]) -> None:
    """Print every number the paper quotes, so placeholders can be replaced."""
    counts = funnel_counts(rows)
    ratios = retention(counts)
    tally = country_counts(rows)
    print("\nNumbers for main.tex\n" + "-" * 52)
    for gate, n, r in zip(GATES, counts, ratios):
        line = f"  gate {gate.number}  n = {n:4d}"
        if r is not None:
            line += f"   retention = {r * 100:5.1f}%"
        print(line)
    print(f"  overall retention n6/n1 = {counts[-1] / counts[0] * 100:.1f}%" if counts[0] else "")
    print(f"  largest single drop at gate {largest_drop(counts)}")
    print(f"  countries represented    = {len(tally)}")
    print(f"  countries with no study  = {sum(1 for c in CENTROIDS if c not in tally)}")
    deep = sum(1 for row in rows if deep_sequenced(row))
    print(f"  shotgun or multi-omic    = {deep} ({100 * deep / len(rows):.1f}%)")
    both = sum(1 for row in rows if deep_sequenced(row) and passes_through(row, 4))
    print(f"  deep-sequenced AND clinically labelled = {both}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", default="data/studies.csv",
                        help="path to the extraction table")
    args = parser.parse_args()

    path = Path(args.studies)
    if not path.is_absolute():
        path = REPO / path
    rows = load(path)
    synthetic = is_synthetic(rows)
    if synthetic:
        print("!" * 60)
        print("SYNTHETIC DATA IN USE -- figures are stamped and numbers are fake.")
        print("!" * 60)

    FIGURES.mkdir(exist_ok=True)
    draw_funnel(rows, synthetic)
    draw_map(rows, synthetic)
    report(rows)
    print(f"wrote {FIGURES / 'funnel.pdf'} and {FIGURES / 'africa_map.pdf'}")


if __name__ == "__main__":
    main()
