
from __future__ import annotations

import math

from pi_lab.viz.dataprep import PlotSpec
from pi_lab.viz import theme

# A "measured" series shows discrete observations (line + markers); every other role
# is a continuous line, mirroring the matplotlib renderer.
_ROLE_MODE = {"measured": "lines+markers"}
_LINE_WIDTH = 2
_MARKER_SIZE = 7

# Dark-mode foreground styling. Backgrounds are transparent so the figure inherits
# the dashboard's dark surface rather than imposing its own; the font is light and
# the grid a subtle translucent white tuned for a dark backdrop. These may later move
# into `theme` as data shared with the page CSS.
_FONT_COLOR = "#E6E6E6"
_GRID_COLOR = "rgba(255,255,255,0.12)"
_TRANSPARENT = "rgba(0,0,0,0)"


def _axis(title: str, scale: str) -> dict:
    return {
        "title": {"text": title},
        "type": scale,  # "linear" | "log" -- Plotly's own axis-type strings
        "gridcolor": _GRID_COLOR,
        "zerolinecolor": _GRID_COLOR,
    }


def to_plotly_figure(spec: PlotSpec) -> dict:
    """Render a `PlotSpec` to a plain, JSON-serializable Plotly figure dict.

    Each series becomes a scatter trace (line+markers for "measured", a plain line
    otherwise), coloured by `theme.color_for(style_key)`. Axis titles and scales,
    annotations, a legend, and a dark-mode layout are set from the spec. Annotation
    coordinates are converted to log10 on a logarithmic axis, per Plotly's
    convention; trace data is left raw. Returns ``{"data": [...], "layout": {...}}``.
    """
    data = []
    for s in spec.series:
        colour = theme.color_for(s.style_key)
        data.append({
            "type": "scatter",
            "mode": _ROLE_MODE.get(s.role, "lines"),
            "name": s.label,
            "x": list(s.x),
            "y": list(s.y),
            "line": {"color": colour, "width": _LINE_WIDTH},
            "marker": {"color": colour, "size": _MARKER_SIZE},
        })

    x_log = spec.axes.x_scale == "log"
    y_log = spec.axes.y_scale == "log"
    annotations = []
    for a in spec.annotations:
        annotations.append({
            "text": a.text,
            "x": math.log10(a.x) if x_log else a.x,  # Plotly: log axes take log10(value)
            "y": math.log10(a.y) if y_log else a.y,
            "xref": "x",
            "yref": "y",
            "showarrow": False,
            "font": {"color": _FONT_COLOR},
        })

    layout = {
        "title": {"text": spec.title},
        "xaxis": _axis(spec.axes.x_label, spec.axes.x_scale),
        "yaxis": _axis(spec.axes.y_label, spec.axes.y_scale),
        "paper_bgcolor": _TRANSPARENT,
        "plot_bgcolor": _TRANSPARENT,
        "font": {"color": _FONT_COLOR},
        "showlegend": bool(spec.series),
        "annotations": annotations,
    }

    return {"data": data, "layout": layout}


if __name__ == "__main__":
    import json

    from pi_lab.viz.dataprep import Annotation, Axes, Series

    # 1. A log-log spec: one measured trace + one annotation.
    spec = PlotSpec(
        title="Demo (sublinear)",
        axes=Axes("terms", "absolute error", "log", "log"),
        series=(Series("demo", (1.0, 10.0, 100.0), (1.0, 0.1, 0.01), "measured", "sublinear"),),
        annotations=(Annotation("slope ~ -1", 100.0, 0.01),),
    )
    fig = to_plotly_figure(spec)
    assert set(fig) == {"data", "layout"}
    assert isinstance(fig["data"], list) and len(fig["data"]) == 1
    tr = fig["data"][0]
    assert tr["type"] == "scatter" and tr["mode"] == "lines+markers"  # measured
    assert tr["name"] == "demo"
    assert tr["x"] == [1.0, 10.0, 100.0] and tr["y"] == [1.0, 0.1, 0.01]
    assert tr["line"]["color"] == theme.color_for("sublinear")
    assert tr["marker"]["color"] == theme.color_for("sublinear")
    lay = fig["layout"]
    assert lay["title"]["text"] == "Demo (sublinear)"
    assert lay["xaxis"]["title"]["text"] == "terms" and lay["xaxis"]["type"] == "log"
    assert lay["yaxis"]["title"]["text"] == "absolute error" and lay["yaxis"]["type"] == "log"
    assert lay["font"]["color"] == _FONT_COLOR
    assert lay["paper_bgcolor"] == _TRANSPARENT and lay["plot_bgcolor"] == _TRANSPARENT
    assert lay["showlegend"] is True
    # Annotation on log axes: coordinates are log10 of the data values.
    ann = lay["annotations"][0]
    assert ann["text"] == "slope ~ -1" and ann["showarrow"] is False
    assert abs(ann["x"] - math.log10(100.0)) < 1e-12   # -> 2.0
    assert abs(ann["y"] - math.log10(0.01)) < 1e-12    # -> -2.0

    # 2. Linear x / log y; role decides the trace mode; both coloured by class.
    spec2 = PlotSpec(
        title="g",
        axes=Axes("doublings", "absolute error", "linear", "log"),
        series=(
            Series("measured", (1.0, 2.0, 3.0), (0.1, 0.01, 0.001), "measured", "linear"),
            Series("fit", (1.0, 3.0), (0.1, 0.001), "fit", "linear"),
        ),
        annotations=(),
    )
    fig2 = to_plotly_figure(spec2)
    assert fig2["layout"]["xaxis"]["type"] == "linear" and fig2["layout"]["yaxis"]["type"] == "log"
    modes = {t["name"]: t["mode"] for t in fig2["data"]}
    assert modes["measured"] == "lines+markers" and modes["fit"] == "lines"
    assert all(t["line"]["color"] == theme.color_for("linear") for t in fig2["data"])
    assert fig2["layout"]["annotations"] == []

    # 3. Annotation on linear axes is NOT log-transformed.
    spec3 = PlotSpec(
        title="lin",
        axes=Axes("x", "y", "linear", "linear"),
        series=(Series("s", (0.0, 1.0), (1.0, 2.0), "measured", "superlinear"),),
        annotations=(Annotation("note", 0.5, 1.5),),
    )
    ann3 = to_plotly_figure(spec3)["layout"]["annotations"][0]
    assert ann3["x"] == 0.5 and ann3["y"] == 1.5  # raw coordinates on linear axes

    # 4. An empty spec yields a valid figure: no traces, legend off.
    empty = PlotSpec("empty", Axes("x", "y", "linear", "linear"), series=(), annotations=())
    fe = to_plotly_figure(empty)
    assert fe["data"] == [] and fe["layout"]["showlegend"] is False

    # 5. Each convergence class gets its semantic colour.
    for convergence_class in ("sublinear", "linear", "superlinear"):
        sp = PlotSpec("t", Axes("x", "y", "linear", "linear"),
                      (Series("s", (0.0, 1.0), (1.0, 2.0), "measured", convergence_class),), ())
        assert to_plotly_figure(sp)["data"][0]["line"]["color"] == theme.color_for(convergence_class)

    # 6. An unknown style key falls back via color_for, without raising.
    sp = PlotSpec("t", Axes("x", "y", "linear", "linear"),
                  (Series("s", (0.0,), (1.0,), "measured", "mystery"),), ())
    assert to_plotly_figure(sp)["data"][0]["line"]["color"] == theme.color_for("mystery")

    # 7. Every figure is JSON-serializable and round-trips.
    for f in (fig, fig2, fig3 := to_plotly_figure(spec3), fe):
        restored = json.loads(json.dumps(f))
        assert restored["layout"]["title"]["text"] == f["layout"]["title"]["text"]

    print("plotly_renderer.py: all sanity checks passed")
    print("  trace mode (measured):", fig["data"][0]["mode"],
          "| colour:", fig["data"][0]["line"]["color"])
    print("  axis types:", fig["layout"]["xaxis"]["type"], "/", fig["layout"]["yaxis"]["type"])
    print("  JSON bytes:", len(json.dumps(fig)))