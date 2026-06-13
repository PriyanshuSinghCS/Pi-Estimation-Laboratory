from __future__ import annotations

import matplotlib
from cycler import cycler

# --- Palette (data) --------------------------------------------------------
# Okabe-Ito colourblind-safe qualitative palette.
PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermilion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
)

# Semantic colours for the convergence taxonomy, drawn from the palette so the whole
# project shares one colour language: a method's convergence class fixes its colour.
CLASS_COLORS: dict[str, str] = {
    "sublinear":   "#0072B2",  # blue
    "linear":      "#E69F00",  # orange
    "superlinear": "#009E73",  # bluish green
}

# Fallback for a style key that is not a known convergence class.
_DEFAULT_COLOR = "#444444"


def color_for(style_key: str) -> str:
    """Return the colour for a series' style key.

    A known convergence class ("sublinear"/"linear"/"superlinear") maps to its
    semantic colour; anything else falls back to a neutral default, so an unknown
    key never raises.
    """
    return CLASS_COLORS.get(style_key, _DEFAULT_COLOR)


# --- rcParams (the matplotlib application of the style decisions) ----------
_RC_PARAMS: dict[str, object] = {
    # Typography. Family stays the always-available DejaVu Sans for reproducibility
    # (a missing custom font would warn and silently fall back); the weights and
    # sizes are what give the figures a polished, legible feel in a README.
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    # Colour cycle: the colourblind-safe palette, used for any series not given an
    # explicit (semantic) colour and for multi-series figures.
    "axes.prop_cycle": cycler(color=list(PALETTE)),
    # Lines and markers.
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    # Grid and spines: a subtle grid behind the data; drop the top/right spines.
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    # Legend.
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    # Figure geometry and export: a README-friendly size, crisp export, white bg.
    "figure.figsize": (8.0, 5.0),
    "figure.dpi": 100,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
}


def context():
    """Return a scoped context manager that applies the theme's rcParams.

    Usage::

        with theme.context():
            fig = render(spec)
            fig.savefig(path)

    Temporarily sets the theme's rcParams and restores the previous values on exit
    (including on exception), so applying the theme never permanently mutates
    matplotlib's global state. A fresh context manager is returned on each call.
    """
    return matplotlib.rc_context(rc=_RC_PARAMS)


if __name__ == "__main__":
    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure

    # 1. Palette is colourblind-safe data: enough distinct, well-formed hex colours.
    assert len(PALETTE) >= 6
    assert all(isinstance(c, str) and c.startswith("#") and len(c) == 7 for c in PALETTE)
    assert len(set(PALETTE)) == len(PALETTE)  # no duplicates

    # 2. Semantic class colours cover the taxonomy and are drawn from the palette.
    assert set(CLASS_COLORS) == {"sublinear", "linear", "superlinear"}
    assert all(c in PALETTE for c in CLASS_COLORS.values())
    for convergence_class, colour in CLASS_COLORS.items():
        assert color_for(convergence_class) == colour
    assert color_for("not-a-class") == _DEFAULT_COLOR  # unknown key -> default, no raise

    # 3. The context applies the themed rcParams while active.
    watched = ["font.size", "axes.grid", "axes.spines.top", "axes.spines.right",
               "lines.linewidth", "savefig.dpi", "axes.titleweight"]
    before = {k: matplotlib.rcParams[k] for k in watched}
    with context():
        assert matplotlib.rcParams["font.size"] == 11
        assert matplotlib.rcParams["axes.grid"] is True
        assert matplotlib.rcParams["axes.spines.top"] is False
        assert matplotlib.rcParams["axes.spines.right"] is False
        assert matplotlib.rcParams["lines.linewidth"] == 2.0
        cycle_colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        assert cycle_colors == list(PALETTE)

    # 4. ... and restores every watched value on exit (no persistent mutation).
    after = {k: matplotlib.rcParams[k] for k in watched}
    assert after == before, {k: (before[k], after[k]) for k in watched if before[k] != after[k]}

    # 5. Restoration holds even if the body raises.
    base_font = matplotlib.rcParams["font.size"]
    try:
        with context():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert matplotlib.rcParams["font.size"] == base_font

    # 6. Each call yields a fresh context manager.
    assert context() is not context()

    # 7. A figure built inside the context actually picks up the theme.
    with context():
        fig = Figure()
        ax = fig.subplots()
        (line,) = ax.plot([1, 2, 3], [1, 4, 9])
    assert ax.spines["top"].get_visible() is False        # spine dropped
    assert line.get_linewidth() == 2.0                    # themed line width
    assert to_hex(line.get_color()) == PALETTE[0].lower()  # first palette colour

    print("theme.py: all sanity checks passed")
    print("  palette:", " ".join(PALETTE))
    print("  class colours:", CLASS_COLORS)