# → src/pi_lab/viz/plotly_renderer.py
"""Render a neutral `PlotSpec` to a plain Plotly figure dictionary.

This is the Plotly counterpart of `plots.py`: where that module renders a `PlotSpec`
to a matplotlib `Figure` for static export, this one renders the *same* spec to a
``{"data": [...], "layout": {...}}`` dict matching Plotly.js's figure schema, for the
browser to draw. One producer (`dataprep`), two renderers -- the spec is the seam.

It consumes a `PlotSpec` and nothing else: no `Measurement`, no estimators, nothing
from `experiments`. It reuses `theme.color_for` so the web charts carry the same
semantic colours as the static figures. It requires neither Flask nor the Plotly
Python package -- the dict is hand-built to Plotly.js's JSON schema and rendered in
the browser via Plotly.js -- and the returned dict is JSON-serializable as-is.

Two schema points worth remembering:

`to_plotly_figure` dispatches on the spec's coordinate system: a CARTESIAN spec
becomes scatter traces on x/y axes; a POLAR (orbital) spec becomes scatterpolar
traces on a radial/angular axis. The schema points worth remembering:

* Axis scales map straight onto Plotly's axis `type` ("linear"/"log" are exactly
  Plotly's strings), so no translation is needed -- for the cartesian x/y axes and
  for the polar `radialaxis` alike.

* Trace data is passed RAW; a Plotly log axis transforms it. For cartesian traces
  that is x/y; for polar traces it is the radial values `r`. A log radial axis
  (`radialaxis.type == "log"`) does the log itself, so the error is never
  pre-transformed.

* Layout-positioned ANNOTATIONS on a cartesian log axis must be given as
  log10(value) -- Plotly's documented convention -- so annotation coordinates are
  log-transformed when the relevant axis is logarithmic, while trace data never is.
  Polar figures carry no x/y axes and so (for now) no annotations.
"""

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

    Dispatches on the spec's coordinate system: a CARTESIAN spec becomes scatter
    traces on x/y axes, a POLAR spec becomes scatterpolar traces on a radial/angular
    axis. Both return ``{"data": [...], "layout": {...}}`` ready for Plotly.js.
    """
    if spec.coordinates == "polar":
        return _polar_figure(spec)
    return _cartesian_figure(spec)


def _cartesian_figure(spec: PlotSpec) -> dict:
    """Render a cartesian `PlotSpec` to a Plotly figure dict.

    Each series becomes a scatter trace (line+markers for "measured", a plain line
    otherwise), coloured by `theme.color_for(style_key)`. Axis titles and scales,
    annotations, a legend, and a dark-mode layout are set from the spec. Annotation
    coordinates are converted to log10 on a logarithmic axis, per Plotly's
    convention; trace data is left raw.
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


def _polar_figure(spec: PlotSpec) -> dict:
    """Render a polar `PlotSpec` to a Plotly scatterpolar figure dict.

    The orbital counterpart of `_cartesian_figure`. Each series becomes a
    `scatterpolar` trace whose `theta` is the series' `x` (the angle, in degrees)
    and whose `r` is the series' `y` (the radius -- the absolute error); that is the
    radius/angle convention `orbital_spec` writes. As with the cartesian renderer,
    RADIAL values are passed RAW and a log radial axis (`radialaxis.type`) does the
    log itself -- nothing is pre-transformed here. A polar figure carries no x/y
    axes, so it has no annotations (orbital_spec emits none); polar annotations are
    a later concern. The dark-mode treatment mirrors the cartesian one: transparent
    backgrounds (here `polar.bgcolor` rather than `plot_bgcolor`), a light font, and
    a translucent grid.
    """
    axes = spec.axes  # a PolarAxes: radial_label / angular_label / radial_scale
    data = []
    for s in spec.series:
        colour = theme.color_for(s.style_key)
        data.append({
            "type": "scatterpolar",
            "mode": _ROLE_MODE.get(s.role, "lines"),
            "name": s.label,
            "theta": list(s.x),  # angular coordinate, in degrees
            "r": list(s.y),      # radial coordinate: the absolute error (raw)
            "line": {"color": colour, "width": _LINE_WIDTH},
            "marker": {"color": colour, "size": _MARKER_SIZE},
        })

    layout = {
        "title": {"text": spec.title},
        "polar": {
            "bgcolor": _TRANSPARENT,
            "radialaxis": {
                "title": {"text": axes.radial_label},
                "type": axes.radial_scale,  # "linear" | "log" -- Plotly's own strings
                "gridcolor": _GRID_COLOR,
                "linecolor": _GRID_COLOR,
            },
            "angularaxis": {
                "direction": "counterclockwise",
                "rotation": 90,             # 0 deg at the top, so the spiral starts up
                "gridcolor": _GRID_COLOR,
                "linecolor": _GRID_COLOR,
            },
        },
        "paper_bgcolor": _TRANSPARENT,
        "font": {"color": _FONT_COLOR},
        "showlegend": bool(spec.series),
    }

    return {"data": data, "layout": layout}


if __name__ == "__main__":
    import json

    from pi_lab.viz.dataprep import Annotation, Axes, PolarAxes, Series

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

    # --- polar branch: scatterpolar from a coordinates="polar" spec --------------

    # 8. A polar spec -> a scatterpolar trace (theta from x, r from y, both RAW) and
    #    a polar layout: radialaxis carries the radial scale, there are NO x/y axes,
    #    and there are no annotations.
    polar = PlotSpec(
        title="Demo orbit (sublinear)",
        axes=PolarAxes("absolute error", "terms", "log"),
        series=(Series("demo", (0.0, 180.0, 540.0), (1.0, 0.1, 0.001), "measured", "sublinear"),),
        annotations=(),
        coordinates="polar",
    )
    pf = to_plotly_figure(polar)
    assert set(pf) == {"data", "layout"}
    ptr = pf["data"][0]
    assert ptr["type"] == "scatterpolar" and ptr["mode"] == "lines+markers"  # measured
    assert ptr["name"] == "demo"
    assert ptr["theta"] == [0.0, 180.0, 540.0]   # angle from series.x, raw
    assert ptr["r"] == [1.0, 0.1, 0.001]          # radius from series.y, raw (log axis logs it)
    assert ptr["line"]["color"] == theme.color_for("sublinear")
    assert ptr["marker"]["color"] == theme.color_for("sublinear")
    play = pf["layout"]
    assert play["title"]["text"] == "Demo orbit (sublinear)"
    assert "xaxis" not in play and "yaxis" not in play          # polar: no cartesian axes
    assert play["polar"]["radialaxis"]["type"] == "log"
    assert play["polar"]["radialaxis"]["title"]["text"] == "absolute error"
    assert "angularaxis" in play["polar"]
    assert play["polar"]["bgcolor"] == _TRANSPARENT
    assert play["paper_bgcolor"] == _TRANSPARENT
    assert play["font"]["color"] == _FONT_COLOR
    assert play["showlegend"] is True
    assert "annotations" not in play                           # polar carries none for now

    # 9. Role still picks the trace mode in polar, and the colour comes from the key.
    polar_fit = PlotSpec("o", PolarAxes("err", "u", "log"),
                         (Series("fit", (0.0, 360.0), (1.0, 0.01), "fit", "linear"),), (), "polar")
    ptr2 = to_plotly_figure(polar_fit)["data"][0]
    assert ptr2["mode"] == "lines" and ptr2["line"]["color"] == theme.color_for("linear")

    # 10. A linear radial scale passes straight through to radialaxis.type.
    polar_lin = PlotSpec("o", PolarAxes("err", "u", "linear"),
                         (Series("s", (0.0,), (1.0,), "measured", "sublinear"),), (), "polar")
    assert to_plotly_figure(polar_lin)["layout"]["polar"]["radialaxis"]["type"] == "linear"

    # 11. An empty polar spec is valid: no traces, legend off, polar block present.
    empty_polar = PlotSpec("e", PolarAxes("err", "u", "log"), (), (), "polar")
    fep = to_plotly_figure(empty_polar)
    assert fep["data"] == [] and fep["layout"]["showlegend"] is False and "polar" in fep["layout"]

    # 12. Polar figures are JSON-serializable and round-trip.
    for f in (pf, to_plotly_figure(polar_fit), fep):
        json.loads(json.dumps(f))

    # 13. End to end: orbital_spec -> to_plotly_figure. The renderer passes the
    #     orbital radius and angle through untouched onto r/theta of a scatterpolar
    #     trace with a log radial axis.
    from pi_lab.viz.dataprep import orbital_spec
    from pi_lab.experiments.measurement import Measurement
    leib = [Measurement(effort=e, estimate=0.0, error=err) for e, err in
            [(10, 0.09975303), (100, 0.00999975), (1000, 0.001), (10000, 0.0001), (100000, 1e-05)]]
    ospec = orbital_spec(leib, "sublinear", label="Gregory-Leibniz", effort_unit="terms")
    ofig = to_plotly_figure(ospec)
    otr = ofig["data"][0]
    assert otr["type"] == "scatterpolar"
    assert otr["r"] == list(ospec.series[0].y)       # radius passed through verbatim
    assert otr["theta"] == list(ospec.series[0].x)   # angle passed through verbatim
    assert ofig["layout"]["polar"]["radialaxis"]["type"] == "log"
    json.dumps(ofig)

    print("plotly_renderer.py: all sanity checks passed")
    print("  cartesian trace:", fig["data"][0]["mode"],
          "| colour:", fig["data"][0]["line"]["color"],
          "| axis types:", fig["layout"]["xaxis"]["type"], "/", fig["layout"]["yaxis"]["type"])
    print("  polar trace:", ptr["type"], "| radial axis:", play["polar"]["radialaxis"]["type"],
          "| theta:", ptr["theta"], "| r:", ptr["r"])
    print("  orbital_spec -> figure r:", [round(v, 5) for v in otr["r"]],
          "| theta:", [round(v, 1) for v in otr["theta"]])