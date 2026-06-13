from __future__ import annotations

from matplotlib.figure import Figure

from pi_lab.viz.dataprep import PlotSpec
from pi_lab.viz import theme


# The only role-based rendering: measured points get markers; every other role
# (fit, bound, reference) draws as a plain line. Colour/font/house-style: later.
_ROLE_STYLE: dict[str, dict] = {
    "measured": {"marker": "o"},
}


def render(spec: PlotSpec) -> Figure:
    """Render a `PlotSpec` to a matplotlib `Figure`.

    Creates a `Figure` with a single `Axes`, applies the spec's title, axis labels,
    and axis scales, draws each series and each annotation, and returns the Figure.
    Decides nothing scientific and writes nothing; uses the object-oriented API, so
    it holds no global state and leaves display and export to the caller.
    """
    fig = Figure()
    ax = fig.subplots()

    ax.set_title(spec.title)
    ax.set_xlabel(spec.axes.x_label)
    ax.set_ylabel(spec.axes.y_label)
    ax.set_xscale(spec.axes.x_scale)
    ax.set_yscale(spec.axes.y_scale)

    for s in spec.series:
        ax.plot(s.x, s.y, color=theme.color_for(s.style_key),
                label=s.label, **_ROLE_STYLE.get(s.role, {}))

    for a in spec.annotations:
        ax.annotate(a.text, xy=(a.x, a.y))

    if spec.series:
        ax.legend()

    return fig


if __name__ == "__main__":
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_hex
    from pi_lab.viz.dataprep import Annotation, Axes, Series

    def _approx_seq(a, b, tol=1e-9):
        return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))

    # 1. A log-log spec with one measured series and one annotation.
    spec = PlotSpec(
        title="Demo (sublinear)",
        axes=Axes(x_label="terms", y_label="absolute error", x_scale="log", y_scale="log"),
        series=(Series("demo", (1.0, 10.0, 100.0, 1000.0), (1.0, 0.1, 0.01, 0.001),
                       "measured", "sublinear"),),
        annotations=(Annotation("slope ~ -1", 100.0, 0.01),),
    )
    fig = render(spec)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert ax.get_title() == "Demo (sublinear)"
    assert ax.get_xlabel() == "terms" and ax.get_ylabel() == "absolute error"
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert len(ax.lines) == 1
    line = ax.lines[0]
    assert line.get_label() == "demo"
    assert _approx_seq(line.get_xdata(), (1.0, 10.0, 100.0, 1000.0))
    assert _approx_seq(line.get_ydata(), (1.0, 0.1, 0.01, 0.001))
    assert line.get_marker() == "o"   
    assert to_hex(line.get_color()) == theme.CLASS_COLORS["sublinear"].lower()                           # measured -> markers
    assert any(t.get_text() == "slope ~ -1" for t in ax.texts)   # annotation rendered
    assert ax.get_legend() is not None

    # 2. Scales are taken from the spec (linear x, log y).
    spec2 = PlotSpec(
        title="g",
        axes=Axes("steps", "absolute error", "linear", "log"),
        series=(Series("g", (1.0, 2.0, 3.0), (0.1, 0.01, 0.001), "measured", "linear"),),
        annotations=(),
    )
    ax2 = render(spec2).axes[0]
    assert ax2.get_xscale() == "linear" and ax2.get_yscale() == "log"

    # 3. Multiple series; role decides only whether markers are drawn.
    spec3 = PlotSpec(
        title="multi",
        axes=Axes("x", "y", "linear", "linear"),
        series=(
            Series("measured", (0.0, 1.0, 2.0), (1.0, 2.0, 3.0), "measured", "linear"),
            Series("fit", (0.0, 2.0), (1.0, 3.0), "fit", "linear"),
        ),
        annotations=(),
    )
    ax3 = render(spec3).axes[0]
    assert len(ax3.lines) == 2
    by_label = {ln.get_label(): ln for ln in ax3.lines}
    assert by_label["measured"].get_marker() == "o"
    assert by_label["fit"].get_marker() != "o"                   # a plain line

    # 4. An empty spec still yields a valid Figure: axes, labels, scales, no lines.
    empty = PlotSpec(title="empty", axes=Axes("x", "y", "linear", "linear"),
                     series=(), annotations=())
    ax4 = render(empty).axes[0]
    assert len(ax4.lines) == 0
    assert ax4.get_legend() is None

    # 5. Each call returns an independent Figure (no shared global state).
    assert render(spec) is not render(spec)

    # 6. The Figure actually rasterizes, in memory, without error (no file written).
    FigureCanvasAgg(fig)
    fig.canvas.draw()

    print("plots.py: all sanity checks passed")
    print("  figure axes:", len(fig.axes), "| series rendered:", len(ax.lines),
          "| scales:", ax.get_xscale(), ax.get_yscale())