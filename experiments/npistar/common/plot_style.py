"""Paper plot style of the IQA benchmark figures -- colours, fonts and axes in one file.

Usage
-----
    import paper_plot_style as pps

    pps.apply()                                  # notebook size (10 pt body)
    pps.apply(pps.PRINT_SCALE)                   # print size (8 pt body, 183 mm figure)

    fig, ax = plt.subplots()
    pps.style_axes(ax)
    ax.scatter(x, y, color=pps.series_color(0), edgecolor=pps.SURFACE, linewidth=0.6)
    ax.bar(xs, heights, **pps.bar_style(pps.bar_color(1)))
    fig.savefig("figure.pdf", **pps.SAVEFIG)

Run `python paper_plot_style.py` for a demo figure (paper_plot_style_demo.png/.pdf).

Rules of the style
------------------
* Open axes in ink: no top/right spine, no grid, outward ticks.  The data carries colour.
* Colour follows the entity in fixed order.  Points, lines, histograms and densities use
  `SERIES_COLORS`; bars use the muted `BAR_COLORS` (pale face, coloured edge).  Both run
  through the same hues -- teal, red, gold, blue, pink, green, purple -- so a dataset keeps
  its hue between a bar chart and a scatter.  Past the seventh series split the figure,
  never invent a hue.  Gold and pink are below 3:1 contrast on white: label bars with their
  values and give every multi-series panel a legend.
* A second dimension (several terms *and* several datasets) goes on `SERIES_HATCHES`:
  hue = dataset, texture = term.  Survives greyscale print.
* Ramps: `DENSITY_CMAP` for hexbins / 2-D histograms, `SEQ_CMAP` for a magnitude on points,
  `ERROR_CMAP` for an error, `DIV_CMAP` for a value that changes sign (zero = neutral grey).
  Never a rainbow (jet, hsv, ...): it invents boundaries the data does not have.
* Statistics go as plain monospace text in a hairline box (`stats_box`).
* Font: Arial, with Liberation Sans (metric-identical) or DejaVu Sans as fallback.  PDFs
  embed TrueType (fonttype 42), so text stays editable, as journals ask.

Needs only matplotlib and numpy.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import (Colormap, LinearSegmentedColormap, LogNorm, Normalize,
                               TwoSlopeNorm, to_hex, to_rgb)

SERIES_COLORS = ["#0095A1", "#DB4241", "#EBA42C", "#1D60BC", "#E577AF", "#36A558", "#6A3EA5"]
BAR_COLORS = ["#00919E", "#A4464D", "#CF9F46", "#3F5F9C", "#D386AB", "#66995B", "#703E7B"]
SERIES_HATCHES = ["", "///", "...", "xxx", "\\\\\\", "ooo", "++", "**"]

INK = "#2F3A3A"                   # text, axes, ticks, fit lines
INK_MUTED = "#6B7280"             # secondary text, parity / reference lines
SURFACE = "#ffffff"               # background, point edges
GRID = "#D6DAE0"                  # hairlines and faint background points; no axis grid
CONTEXT = "#7A828C"               # marks that are context, never the subject, and 'Other'
ACCENT, ACCENT_SOFT = "#D1344B", "#F9D9DC"     # a headline series and its fill
SUPPORT, SUPPORT_SOFT = "#00838F", "#D5F0F0"   # a second series and its fill
BAR_FACE_MIX = 0.72               # a bar's face is its colour this far towards the surface

# teal (sparse) -> rose -> crimson -> ivory (densest)
DENSITY_CMAP = LinearSegmentedColormap.from_list("paper_density", list(zip(
    (0.0, 0.32, 0.58, 0.965, 1.0), ("#2BB3AD", "#8FC9C4", "#D98C9A", "#D1344B", "#FFF7EC"))),
    N=512)
# the density ramp without its ivory end, which would vanish as a point on white
SEQ_CMAP = LinearSegmentedColormap.from_list("paper_seq", DENSITY_CMAP(np.linspace(0, 0.93, 256)))
# viridis reversed, palest end cut: pale yellow-green = small error, dark violet = large
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "paper_error", plt.get_cmap("viridis")(np.linspace(0.92, 0.0, 256)))
# blue-teal negative <- neutral grey at zero -> red positive
DIV_CMAP = LinearSegmentedColormap.from_list("paper_div", [
    "#005F66", SUPPORT, "#7FC4C9", "#EEEEEC", "#EE9AA4", ACCENT, "#8E1B2E"])

SANS = ["Arial", "Liberation Sans", "DejaVu Sans"]
PRINT_SCALE = 1.0                 # 8 pt body: print size for a 183 mm double-column figure
NOTEBOOK_SCALE = 1.25             # 10 pt body: on-screen / notebook figures
SAVEFIG = {"bbox_inches": "tight", "dpi": 600}

_font_scale = NOTEBOOK_SCALE


def font_rc(scale: float) -> dict[str, float]:
    """Font-size rcParams; `scale` 1 = 8 pt body."""
    return {
        "font.size": 8.0 * scale,
        "axes.titlesize": 8.5 * scale,
        "axes.labelsize": 8.0 * scale,
        "xtick.labelsize": 7.0 * scale,
        "ytick.labelsize": 7.0 * scale,
        "legend.fontsize": 7.0 * scale,
        "figure.titlesize": 9.0 * scale,
    }


def paper_rc(scale: float) -> dict[str, str | float | bool | list[str]]:
    """All rcParams of the style, fonts at `scale`."""
    return {
        **font_rc(scale),
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "mathtext.fontset": "stixsans",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": False,
        "axes.prop_cycle": plt.cycler(color=SERIES_COLORS),
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "lines.solid_capstyle": "round",
        "hatch.linewidth": 0.6,
    }


def apply(scale: float = NOTEBOOK_SCALE) -> None:
    """Switch matplotlib to the paper style; `font_size` follows the same `scale`."""
    global _font_scale
    if not scale > 0:
        raise ValueError(f"font scale must be positive, got {scale!r}")
    _font_scale = scale
    plt.rcParams.update(paper_rc(scale))


def font_size(points: float) -> float:
    """An explicit font size, given at print size (8 pt body), at the current scale."""
    return points * _font_scale


def mix(color: str, into: str, t: float) -> str:
    """`color` moved a fraction `t` of the way towards `into`, as a hex string."""
    a, b = np.asarray(to_rgb(color)), np.asarray(to_rgb(into))
    return to_hex(a + t * (b - a))


def _palette_slot(palette: Sequence[str], i: int) -> str:
    if i >= len(palette):
        raise ValueError(f"{i + 1} series exceeds the {len(palette)} validated slots -- "
                         "split the figure instead of adding hues")
    return palette[i]


def series_color(i: int) -> str:
    """Slot `i` for points, lines, histograms and category maps."""
    return _palette_slot(SERIES_COLORS, i)


def bar_color(i: int) -> str:
    """Slot `i` for bars -- the hue of `series_color(i)`, in the muted register."""
    return _palette_slot(BAR_COLORS, i)


def series_hatch(i: int) -> str:
    """Texture slot `i`, the second encoding next to the hue."""
    return _palette_slot(SERIES_HATCHES, i)


def bar_style(color: str) -> dict[str, str | float]:
    """Keyword arguments for `ax.bar`: pale face, coloured edge (a hatch takes the edge's
    colour)."""
    return {"facecolor": mix(color, SURFACE, BAR_FACE_MIX), "edgecolor": color,
            "linewidth": 0.6}


def style_axes(ax: Axes) -> None:
    """Open axes in ink -- no top/right spine and no grid."""
    ax.set_axisbelow(True)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=INK, length=2.8, width=0.7)


def panel_title(ax: Axes, title: str) -> None:
    """Left-aligned panel title, as all figures use."""
    ax.set_title(title, fontsize=font_size(8.8), color=INK, loc="left", pad=10)


def stats_box(ax: Axes, lines: Sequence[str], loc: str = "upper left") -> None:
    """Statistics as monospace text in a hairline box, inside the axes."""
    x, ha = (0.03, "left") if loc.endswith("left") else (0.97, "right")
    y, va = (0.97, "top") if loc.startswith("upper") else (0.03, "bottom")
    ax.text(x, y, "\n".join(lines), transform=ax.transAxes, va=va, ha=ha,
            fontsize=font_size(6.4), color=INK, family="monospace",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": SURFACE, "edgecolor": GRID,
                  "lw": 0.8})


def labelled_colorbar(mappable: ScalarMappable, ax: Axes, label: str) -> Colorbar:
    """A slim colour bar right of `ax`, label in ink, ticks muted."""
    cbar = ax.figure.colorbar(mappable, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label(label, fontsize=font_size(7.2), color=INK)
    cbar.ax.tick_params(labelsize=font_size(6.4), colors=INK_MUTED)
    cbar.outline.set_edgecolor(INK)
    cbar.outline.set_linewidth(0.7)
    return cbar


def numeric_norm(values: np.ndarray, diverging: bool, log: bool = False,
                 clip: tuple[float, float] = (2, 98)) -> tuple[Normalize, Colormap]:
    """(norm, colormap) for colouring points by a number; the ramp spans the `clip`
    percentiles, so outliers saturate instead of stretching it.  A diverging scale is
    symmetric about zero."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("no finite values to colour by")
    lo, hi = (float(v) for v in np.percentile(finite, clip))
    if diverging:
        span = max(abs(lo), abs(hi)) or 1.0
        return TwoSlopeNorm(0.0, -span, span), DIV_CMAP
    if log:
        positive = finite[finite > 0]
        if positive.size == 0:
            raise ValueError("a log colour scale needs positive values")
        lo = max(lo, float(positive.min()))
        return LogNorm(lo, max(hi, lo * 10)), SEQ_CMAP
    return Normalize(lo, max(hi, lo + 1e-12)), SEQ_CMAP


def parity_panel(ax: Axes, true: np.ndarray, pred: np.ndarray, color: str, xlabel: str,
                 ylabel: str, title: str, stats: Sequence[str] = ()) -> None:
    """Truth vs prediction: points, dashed parity line, ink fit line, stats box."""
    lo, hi = float(min(true.min(), pred.min())), float(max(true.max(), pred.max()))
    pad = 0.03 * ((hi - lo) or 1.0)
    lim = (lo - pad, hi + pad)
    style_axes(ax)
    ax.scatter(true, pred, s=26, facecolor=color, edgecolor=SURFACE, linewidth=0.6,
               alpha=0.75 if true.size > 500 else 1.0, zorder=3)
    ax.plot(lim, lim, color=INK_MUTED, lw=1.6, ls="--", zorder=2, label="perfect prediction")
    slope, intercept = np.polyfit(true, pred, 1)
    ax.plot(lim, slope * np.asarray(lim) + intercept, color=INK, lw=2.0, zorder=4,
            label=f"fit  y = {slope:.3f}x + {intercept:.3g}")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    panel_title(ax, title)
    ax.legend(loc="lower right")
    if stats:
        stats_box(ax, stats)


def demo() -> None:
    """Three panels: parity scatter, soft bars with hatches, a coloured scatter."""
    apply()
    rng = np.random.default_rng(0)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")

    true = rng.normal(0, 50, 400)
    pred = true + rng.normal(0, 5, true.size)
    mae = float(np.mean(np.abs(pred - true)))
    r = float(np.corrcoef(true, pred)[0, 1])
    parity_panel(a, true, pred, series_color(0), "true E [kcal/mol]", "predicted E [kcal/mol]",
                 "a  parity", [f"MAE  {mae:6.2f} kcal/mol", f"r    {r:6.4f}"])

    style_axes(b)
    datasets, terms = ["Testsplit", "L7", "QUID"], ["E_intra", "V_cl", "V_xc"]
    width = 0.8 / len(datasets)
    for i, name in enumerate(datasets):
        for j in range(len(terms)):
            value = rng.uniform(0.5, 4.0)
            x = j + (i - (len(datasets) - 1) / 2) * width
            b.bar(x, value, width, hatch=series_hatch(i), **bar_style(bar_color(i)),
                  label=name if j == 0 else None)
            b.annotate(f"{value:.2g}", (x, value), xytext=(0, 3), textcoords="offset points",
                       ha="center", fontsize=font_size(6), color=INK_MUTED)
    b.set_xticks(range(len(terms)), terms)
    b.set_ylabel("MAE [kcal/mol]")
    panel_title(b, "b  bars")
    b.set_ylim(top=1.25 * b.get_ylim()[1])           # headroom for the legend
    b.legend(loc="upper left", ncols=len(datasets))

    style_axes(c)
    xy = rng.normal(size=(2, 1500))
    charge = xy[0] - 0.5 * xy[1] + rng.normal(0, 0.3, xy.shape[1])
    norm, cmap = numeric_norm(charge, diverging=True)
    points = c.scatter(*xy, c=charge, cmap=cmap, norm=norm, s=10, edgecolor="none")
    labelled_colorbar(points, c, "q(A) [e]")
    c.set_xlabel("UMAP 1")
    c.set_ylabel("UMAP 2")
    panel_title(c, "c  diverging colour")

    for suffix in ("png", "pdf"):
        fig.savefig(f"paper_plot_style_demo.{suffix}", **SAVEFIG)
    print("wrote paper_plot_style_demo.png / .pdf")


if __name__ == "__main__":
    demo()
