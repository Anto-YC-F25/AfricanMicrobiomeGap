"""House figure style: the paper's typeface, point sizes, and page geometry.

Import this before creating any figure::

    import figstyle
    figstyle.apply()

Every figure script in this repository draws through it, so the figures and the
body text share one typeface and one point scale.

**Typeface.** ``main.tex`` sets Computer Modern, the LaTeX default. Matplotlib
cannot use the Type 1 CM fonts TeX ships, and its own bundled ``cmr10`` has no
bold or italic face, so a bold label silently falls back to DejaVu Sans and the
figure stops matching the page. We therefore register Latin Modern Roman, the
Unicode-complete redrawing of Computer Modern that TeX Live installs as
OpenType. It is metrically and visually the same face as the body text and it
carries real bold, italic, and bold-italic. Math is left to matplotlib's ``cm``
fontset, which is Computer Modern proper, so ``$n$`` in a figure matches ``$n$``
in the prose. Where Latin Modern is absent the chain degrades to bundled
``cmr10`` and then to DejaVu Serif, so a clone without TeX Live still renders.

**Point sizes are literal.** A figure is drawn at the width it is printed at,
so one point in matplotlib is one point on the page. Drawing wide and letting
``\\includegraphics`` shrink to ``\\textwidth`` is what makes figure text
illegible: a 7pt label on a 9-inch canvas lands near 3pt in an LNCS text block.
Author at ``WIDTH_IN`` and include at ``width=\\textwidth``.

**Type 42 fonts.** Matplotlib embeds Type 3 by default, which many publishers
reject and which renders poorly on screen. Both PDF and PS output are pinned to
Type 42 instead.
"""

from __future__ import annotations

import glob
import warnings

import matplotlib
from matplotlib import font_manager

# The LNCS text block is 12.2cm wide; see the \lncsbudget geometry in main.tex.
WIDTH_IN = 12.2 / 2.54

# Point sizes, in printed points. Panel titles carry a letter and a few words;
# the explanation belongs in the caption, which is set at the paper's own size.
TITLE, LABEL, TICK, SMALL = 7.0, 5.8, 5.2, 5.0

# Shared palette. Africa is the saturated ink, comparators are the pale wash,
# and the accent is reserved for the one thing a panel wants read first.
INK = "#1a1a1a"
AFRICA_FILL = "#1f4e79"
OTHER_FILL = "#c9d6e3"
OTHER_EDGE = "#7d93a8"
ZERO_FILL = "#f0f0f0"
ZERO_EDGE = "#b0b0b0"
ACCENT = "#c0392b"
BORDER = "#8e99a4"

# TeX Live installs Latin Modern as OpenType. The glob avoids pinning a year.
_LM_PATTERNS = (
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf",
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm/lmmono10-*.otf",
    "/usr/share/texlive/*/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf",
    "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf",
)

_applied = False


def _register_latin_modern() -> bool:
    """Add Latin Modern to the font manager. True when at least one face loads."""
    loaded = False
    for pattern in _LM_PATTERNS:
        for path in glob.glob(pattern):
            try:
                font_manager.fontManager.addfont(path)
                loaded = True
            except (OSError, RuntimeError):
                continue
    return loaded


def apply() -> None:
    """Install the house style. Safe to call more than once."""
    global _applied
    if _applied:
        return

    have_lm = _register_latin_modern()
    if not have_lm:
        warnings.warn(
            "Latin Modern not found; figures fall back to cmr10, which has no "
            "bold face. Install TeX Live for figures that match the paper.",
            stacklevel=2,
        )

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
        "font.monospace": ["Latin Modern Mono", "cmtt10", "DejaVu Sans Mono"],
        # Computer Modern math, so $n$ in a figure is the $n$ in the prose.
        "mathtext.fontset": "cm",
        # cmr10 has no U+2212, and the fallback chain must not produce tofu.
        "axes.unicode_minus": False,

        "font.size": LABEL,
        "axes.titlesize": TITLE,
        "axes.labelsize": LABEL,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": SMALL,
        "figure.titlesize": TITLE,

        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,

        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.7,
        "grid.linewidth": 0.4,

        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.borderpad": 0.2,

        "figure.dpi": 200,
        "savefig.dpi": 400,
        "savefig.facecolor": "white",
        # Type 3 is the matplotlib default and is rejected by many publishers.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    _applied = True


def resolved_font() -> str:
    """The face matplotlib actually picked, for a build log to record."""
    prop = font_manager.FontProperties(family=matplotlib.rcParams["font.serif"])
    return font_manager.findfont(prop)


def save(fig, stem, formats=("pdf", "png"), pad: float = 0.02) -> None:
    """Write a figure cropped vertically but held to exactly ``WIDTH_IN`` wide.

    Drawing at print size only pays off if the file is that width when it
    reaches ``\\includegraphics``. Saving with ``bbox_inches="tight"`` breaks
    that: it crops to the ink, every figure lands on a different width, and
    ``width=\\textwidth`` then rescales each one by a different factor, which
    is how six figures drawn at one point scale end up printing at six. Here
    the crop box is padded back out to the text block, so the horizontal scale
    is exactly one and the point sizes survive the trip onto the page.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    x0, y0 = tight.x0 - pad, tight.y0 - pad
    x1, y1 = tight.x1 + pad, tight.y1 + pad

    slack = WIDTH_IN - (x1 - x0)
    if slack < 0:
        warnings.warn(
            f"{stem} draws {-slack:.2f}in wider than the text block and will be "
            "shrunk on the page; reduce its content or its figsize.",
            stacklevel=2,
        )
    else:
        x0 -= slack / 2
        x1 += slack / 2

    box = Bbox([[x0, y0], [x1, y1]])
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", bbox_inches=box)
