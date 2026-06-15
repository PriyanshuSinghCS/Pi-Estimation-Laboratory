# → src/pi_lab/web.py
"""Web layer for the Pi Estimation Laboratory -- the Convergence Orrery.

This is the top of the stack and a pure ADAPTER: it imports the engine, the analysis
layer, `viz`, and `dossier`, and translates between HTTP and those already-built,
framework-free pieces -- never the reverse. The web layer computes no mathematics and
owns no state; it validates requests, calls the existing pipeline, and serves the
results. `create_app()` is the application factory, so tests and future configurations
can build isolated instances, and the surface can grow (blueprints, templates, static
assets) without rework.

Routes, by kind:
  * ops   GET /health          -> JSON liveness, monitorable, no engine dependency
  * page  GET /                 -> the dashboard: one self-contained HTML document that
                                   fetches the JSON APIs client-side and draws the
                                   figure with Plotly.js (loaded from a CDN)
  * data  GET /api/estimators   -> the catalog (registry metadata joined with dossier)
          GET /api/convergence  -> a Plotly figure dict for one estimator and view,
                                   straight from measure -> spec -> to_plotly_figure

The figure flow is engine -> Flask -> browser, with Flask a pass-through: the figure
dict is produced by `viz`, serialised here, and drawn by Plotly.js; Flask adds nothing
to it. The dashboard holds no algorithm data -- it is a static shell filled entirely
from `/api/estimators` and `/api/convergence`. There is still no database, no
authentication, and no Flask extension. As the surface grows this module becomes a
`web/` package (an `__init__` factory, `api`, page blueprints, `templates/`, `static/`);
keeping it one module keeps each step minimal.
"""

from __future__ import annotations

from flask import Flask, request

from pi_lab.core.registry import all_estimators
from pi_lab.dossier import all_dossiers, dossier_for
from pi_lab.experiments.comparison import PROFILES
from pi_lab.experiments.measurement import measure
from pi_lab.viz.dataprep import convergence_spec, orbital_spec
from pi_lab.viz.plotly_renderer import to_plotly_figure


# The observatory page: one self-contained HTML document (dark-space CSS + vanilla JS,
# Plotly.js from a CDN) returned verbatim -- NOT a Jinja template, so its JS/CSS braces
# are literal. It holds no algorithm data; on load it fetches the existing JSON APIs and
# composites the seven algorithms into one figure (a polar "orrery" of phase-offset
# spirals, or an unrolled log-log comparison). The web layer stays a thin adapter.
_DASHBOARD_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>The Convergence Orrery</title>
  <!-- Plotly.js from CDN (pinned; bump the version freely). -->
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    :root {
      color-scheme: dark;
      --fg: #e8ecf6; --muted: #8b93a7; --dim: #5a627a;
      --panel: rgba(12, 16, 28, 0.82); --line: rgba(255, 255, 255, 0.10);
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body { margin: 0; overflow: hidden; color: var(--fg);
           font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
           background: radial-gradient(ellipse at 50% 32%, #0a1024 0%, #04060f 58%, #020308 100%), #020308; }

    .starfield { position: fixed; inset: 0; z-index: 0; pointer-events: none; }
    .starfield .star { position: absolute; border-radius: 50%; background: #ffffff; }
    .vignette { position: fixed; inset: 0; z-index: 1; pointer-events: none;
                background: radial-gradient(ellipse at 50% 45%, rgba(0,0,0,0) 42%, rgba(0,0,0,0.6) 100%); }

    .app { position: relative; z-index: 2; height: 100vh; display: flex; flex-direction: column;
           padding: 1.4rem 2rem 0.9rem; }
    header.top { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
    h1 { font-weight: 300; letter-spacing: 0.05em; margin: 0; font-size: 1.55rem; }
    .sub { color: var(--muted); margin: 0.25rem 0 0; font-size: 0.88rem; letter-spacing: 0.03em; }

    .toggle { display: inline-flex; border: 1px solid var(--line); border-radius: 999px; overflow: hidden; }
    .toggle button { background: transparent; color: var(--muted); border: 0; padding: 0.5rem 1.15rem;
                     font-size: 0.82rem; cursor: pointer; letter-spacing: 0.06em; transition: background 0.2s, color 0.2s; }
    .toggle button.active { background: rgba(255, 255, 255, 0.10); color: var(--fg); }

    .stage { position: relative; flex: 1; min-height: 0; }
    #chart-wrap { position: absolute; inset: 0; }
    #chart { position: absolute; inset: 0; }
    #pi-core { position: absolute; left: 50%; top: 47%; transform: translate(-50%, -50%); z-index: 3;
               pointer-events: none; font-size: 3.4rem; font-weight: 300; color: #eaf0ff;
               text-shadow: 0 0 12px rgba(150,180,255,0.9), 0 0 30px rgba(110,150,255,0.7), 0 0 64px rgba(80,120,255,0.5);
               animation: pipulse 4.2s ease-in-out infinite; }
    @keyframes pipulse {
      0%, 100% { opacity: 0.85; transform: translate(-50%, -50%) scale(1.0); }
      50%      { opacity: 1.0;  transform: translate(-50%, -50%) scale(1.06); }
    }

    #dossier { position: absolute; top: 0; right: 0; height: 100%; width: 22rem; max-width: 88vw;
               transform: translateX(106%); transition: transform 0.35s ease; z-index: 4; pointer-events: none; }
    #dossier.open { transform: translateX(0); pointer-events: auto; }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 1rem;
            padding: 1.3rem 1.4rem; backdrop-filter: blur(10px); height: 100%; overflow-y: auto; }
    .card .close { float: right; background: none; border: 0; color: var(--muted); font-size: 1.2rem;
                   line-height: 1; cursor: pointer; }
    .card h2 { margin: 0 0 0.15rem; font-weight: 500; font-size: 1.25rem; }
    .card .who { color: var(--muted); margin: 0 0 0.85rem; font-size: 0.87rem; }
    .chip { display: inline-block; padding: 0.16rem 0.65rem; border-radius: 1rem; font-size: 0.72rem;
            border: 1px solid; text-transform: capitalize; letter-spacing: 0.04em; }
    .card .formula { font-family: ui-monospace, monospace; font-size: 0.9rem; line-height: 1.5;
                     background: rgba(255, 255, 255, 0.05); border-radius: 0.55rem;
                     padding: 0.75rem 0.85rem; margin: 1rem 0; overflow-x: auto; }
    .card .desc { color: #c8cfde; line-height: 1.55; margin: 0 0 1rem; font-size: 0.93rem; }
    .card .unit { color: var(--dim); font-size: 0.78rem; margin: 0; }

    .status { color: var(--muted); font-size: 0.8rem; min-height: 1.1em; padding-top: 0.45rem; letter-spacing: 0.03em; }

    /* Best-effort luminosity on the spiral/curve paths; harmless if the selector misses. */
    #chart .main-svg g.trace path { filter: drop-shadow(0 0 3px rgba(170, 195, 255, 0.45)); }
  </style>
</head>
<body>
  <div class="starfield" id="starfield"></div>
  <div class="vignette"></div>

  <div class="app">
    <header class="top">
      <div>
        <h1>The Convergence Orrery</h1>
        <p class="sub">Seven algorithms orbiting &pi;</p>
      </div>
      <div class="toggle" role="group" aria-label="View mode">
        <button type="button" data-mode="orrery" class="active">Orrery</button>
        <button type="button" data-mode="unrolled">Unrolled</button>
      </div>
    </header>

    <div class="stage">
      <div id="chart-wrap">
        <div id="chart"></div>
        <div id="pi-core">&pi;</div>
      </div>
      <aside id="dossier"></aside>
    </div>

    <p class="status" id="status"></p>
  </div>

  <script>
    // Phase 1 -- the observatory. Everything is composited in the browser from the two
    // existing JSON APIs; no backend endpoint is added.
    //   GET /api/estimators                      -> roster + dossier content
    //   GET /api/convergence?estimator=&view=    -> ONE Plotly trace per algorithm.
    // The seven orbital traces are merged into one polar figure (each spiral rotated
    // into its own angular lane); the seven cartesian traces merge into one log-log
    // comparison. Class colours mirror the engine theme so the dossier chip matches.
    var CLASS_COLOURS = { sublinear: "#0072B2", linear: "#E69F00", superlinear: "#009E73" };

    var worlds = [];          // catalog from /api/estimators (index-aligned with traces)
    var orbitalFig = null;    // merged polar figure
    var cartesianFig = null;  // merged cartesian figure (built lazily on first unroll)
    var mode = "orrery";
    var highlighted = null;
    var eventsBound = false;

    var chart = document.getElementById("chart");
    var piCore = document.getElementById("pi-core");
    var dossier = document.getElementById("dossier");
    var statusEl = document.getElementById("status");

    function buildStars() {
      var sf = document.getElementById("starfield");
      var html = "";
      for (var i = 0; i < 140; i++) {
        var size = (Math.random() * 1.6 + 0.4).toFixed(2);
        var x = (Math.random() * 100).toFixed(3);
        var y = (Math.random() * 100).toFixed(3);
        var op = (Math.random() * 0.7 + 0.2).toFixed(2);
        html += '<span class="star" style="width:' + size + 'px;height:' + size + 'px;left:'
              + x + '%;top:' + y + '%;opacity:' + op + ';"></span>';
      }
      sf.innerHTML = html;
    }

    // Merge the per-estimator figures (one trace each) into a single shared figure.
    // For the polar view, rotate spiral i by i*(360/n) degrees so the seven occupy
    // different orbital lanes instead of all starting at the same angle.
    function mergeFigures(figures, isPolar) {
      var n = figures.length;
      var traces = [];
      for (var i = 0; i < n; i++) {
        var src = figures[i].data[0];
        var t = Object.assign({}, src);
        t.line = Object.assign({}, src.line, { width: 2 });
        t.marker = Object.assign({}, src.marker, { size: 6 });
        t.opacity = 1;
        if (isPolar && src.theta) {
          var offset = i * (360 / n);
          t.theta = src.theta.map(function (a) { return a + offset; });
        }
        traces.push(t);
      }
      var layout = Object.assign({}, figures[0].layout);
      delete layout.title;                       // the merged view is not one algorithm
      layout.showlegend = true;
      layout.legend = { orientation: "h", x: 0.5, xanchor: "center", y: -0.12,
                        font: { color: "#cfd6e4", size: 11 } };
      layout.paper_bgcolor = "rgba(0,0,0,0)";
      layout.plot_bgcolor = "rgba(0,0,0,0)";
      if (isPolar) {
        layout.margin = { l: 40, r: 40, t: 20, b: 72 };
      } else {
        layout.margin = { l: 72, r: 30, t: 20, b: 72 };
        layout.xaxis = Object.assign({}, layout.xaxis, { title: { text: "effort (log scale)" } });
        layout.yaxis = Object.assign({}, layout.yaxis, { title: { text: "absolute error (log scale)" } });
      }
      return { data: traces, layout: layout };
    }

    function showDossier(name) {
      var e = null;
      for (var i = 0; i < worlds.length; i++) { if (worlds[i].name === name) { e = worlds[i]; break; } }
      if (!e) { return; }
      var colour = CLASS_COLOURS[e.convergence_class] || "#888888";
      var flags = [];
      if (e.stochastic) { flags.push("stochastic"); }
      if (e.produces_bounds) { flags.push("two-sided bounds"); }
      if (e.arbitrary_precision) { flags.push("arbitrary precision"); }
      var tail = flags.length ? " · " + flags.join(" · ") : "";
      dossier.innerHTML =
        '<div class="card"><button class="close" aria-label="Close">×</button>' +
        '<h2></h2><p class="who"></p><span class="chip"></span>' +
        '<p class="formula"></p><p class="desc"></p><p class="unit"></p></div>';
      dossier.querySelector("h2").textContent = e.name;
      dossier.querySelector(".who").textContent = e.discoverer + " · " + e.year;
      var chip = dossier.querySelector(".chip");
      chip.textContent = e.convergence_class;
      chip.style.color = colour;
      chip.style.borderColor = colour + "66";
      chip.style.background = colour + "1a";
      dossier.querySelector(".formula").textContent = e.formula;
      dossier.querySelector(".desc").textContent = e.description;
      dossier.querySelector(".unit").textContent = "effort measured in " + e.effort_unit + tail;
      dossier.querySelector(".close").addEventListener("click", closeDossier);
      dossier.classList.add("open");
    }

    function closeDossier() { dossier.classList.remove("open"); }

    function setHighlight(cn) {
      var n = chart.data ? chart.data.length : 0;
      if (!n) { return; }
      var op = [], lw = [];
      for (var i = 0; i < n; i++) { op.push(i === cn ? 1 : 0.12); lw.push(i === cn ? 3.5 : 1.5); }
      Plotly.restyle(chart, { "opacity": op, "line.width": lw });
    }

    function clearHighlight() {
      var n = chart.data ? chart.data.length : 0;
      if (!n) { return; }
      var op = [], lw = [];
      for (var i = 0; i < n; i++) { op.push(1); lw.push(2); }
      Plotly.restyle(chart, { "opacity": op, "line.width": lw });
    }

    function bindEvents() {
      if (eventsBound) { return; }
      eventsBound = true;
      chart.on("plotly_hover", function (ev) {
        var cn = ev.points[0].curveNumber;
        if (cn === highlighted) { return; }
        highlighted = cn;
        setHighlight(cn);
      });
      chart.on("plotly_unhover", function () {
        highlighted = null;
        clearHighlight();
      });
      chart.on("plotly_click", function (ev) {
        showDossier(ev.points[0].data.name);
      });
    }

    function draw() {
      var fig = (mode === "orrery") ? orbitalFig : cartesianFig;
      Plotly.react(chart, fig.data, fig.layout, { responsive: true, displayModeBar: false })
        .then(function () { bindEvents(); });
      piCore.style.display = (mode === "orrery") ? "" : "none";
      highlighted = null;
    }

    function statusText() {
      return (mode === "orrery")
        ? "Seven algorithms spiralling toward π · hover to highlight · click for the dossier"
        : "The same seven, unrolled · every spiral is a log–log convergence curve";
    }

    function updateToggle() {
      var btns = document.querySelectorAll(".toggle button");
      for (var i = 0; i < btns.length; i++) {
        btns[i].classList.toggle("active", btns[i].getAttribute("data-mode") === mode);
      }
    }

    function setMode(next) {
      if (next === mode) { return; }
      if (next === "unrolled" && !cartesianFig) {
        statusEl.textContent = "Unrolling the orbits…";
        Promise.all(worlds.map(function (e) {
          return fetch("/api/convergence?estimator=" + encodeURIComponent(e.name) + "&view=cartesian")
            .then(function (r) { return r.json(); });
        })).then(function (res) {
          cartesianFig = mergeFigures(res.map(function (j) { return j.figure; }), false);
          mode = next; updateToggle(); draw(); statusEl.textContent = statusText();
        }).catch(function (err) { statusEl.textContent = "Could not load the unrolled view: " + err.message; });
        return;
      }
      mode = next; updateToggle(); draw(); statusEl.textContent = statusText();
    }

    function init() {
      buildStars();
      statusEl.textContent = "Charting the observatory…";
      fetch("/api/estimators")
        .then(function (r) { return r.json(); })
        .then(function (data) {
          worlds = data.estimators;
          return Promise.all(worlds.map(function (e) {
            return fetch("/api/convergence?estimator=" + encodeURIComponent(e.name) + "&view=orbital")
              .then(function (r) { return r.json(); });
          }));
        })
        .then(function (res) {
          orbitalFig = mergeFigures(res.map(function (j) { return j.figure; }), true);
          draw();
          statusEl.textContent = statusText();
        })
        .catch(function (err) { statusEl.textContent = "Could not load the orrery: " + err.message; });

      var btns = document.querySelectorAll(".toggle button");
      for (var i = 0; i < btns.length; i++) {
        btns[i].addEventListener("click", function () { setMode(this.getAttribute("data-mode")); });
      }
      window.addEventListener("resize", function () { try { Plotly.Plots.resize(chart); } catch (e) {} });
    }

    init();
  </script>
</body>
</html>
"""


# Maps the `view` query parameter to the neutral-spec producer it selects. The two
# producers share a signature, so the route dispatches through this table.
_VIEW_SPECS = {
    "cartesian": convergence_spec,
    "orbital": orbital_spec,
}


def _convergence_payload(cls: type, view: str) -> dict:
    """Run the convergence pipeline for one estimator class in one view.

    Assumes the caller has validated that `cls` is chartable (registered AND present
    in PROFILES) and that `view` is one of `_VIEW_SPECS`. Performs construction,
    measurement, spec building, and rendering -- no Flask, no validation -- reusing
    the same run recipe (`PROFILES`) the comparison study uses, so the chart's effort
    range and precision match it. Returns the computed part of the response: the
    figure plus the metadata used (the convergence class and the effort unit).
    """
    name = cls.name
    profile = PROFILES[name]                                  # construct_kwargs, efforts, measure_dps
    convergence_class = dossier_for(name).convergence_class   # the dossier is the class authority
    estimator = cls(**profile.construct_kwargs)
    curve = measure(estimator, profile.efforts, dps=profile.measure_dps)
    spec = _VIEW_SPECS[view](curve, convergence_class, label=name, effort_unit=cls.effort_unit)
    return {
        "convergence_class": convergence_class,
        "effort_unit": cls.effort_unit,
        "figure": to_plotly_figure(spec),
    }


def create_app(config: dict | None = None) -> Flask:
    """Build and return the Flask application (the application-factory pattern).

    Args:
        config: optional mapping merged into ``app.config`` (e.g. ``{"TESTING": True}``),
            so tests and future deployments can configure an isolated instance.

    Returns:
        A configured Flask app with the `/health` and `/` routes registered.
    """
    app = Flask(__name__)
    if config:
        app.config.update(config)

    @app.get("/health")
    def health() -> dict:
        """Liveness probe: returns JSON and depends on nothing else."""
        return {"status": "ok"}

    @app.get("/")
    def home() -> str:
        """The observatory page: one HTML document that fetches the JSON APIs
        client-side and composites the seven algorithms' orbital (polar) or unrolled
        (log-log) figures into a single Plotly view."""
        return _DASHBOARD_TEMPLATE

    @app.get("/api/estimators")
    def api_estimators() -> dict:
        """Catalog of every registered estimator.

        Joins each estimator class's runtime metadata (effort unit, capability flags)
        with its dossier content (convergence class, discoverer, year, formula,
        description), keyed by name. The registry decides the list and its order;
        this view only shapes JSON -- it computes nothing and mutates nothing.
        """
        content = {d.name: d for d in all_dossiers()}
        estimators = []
        for cls in all_estimators():  # registry-authoritative list and ordering
            d = content[cls.name]
            estimators.append({
                "name": cls.name,
                "effort_unit": cls.effort_unit,
                "convergence_class": d.convergence_class,
                "discoverer": d.discoverer,
                "year": d.year,
                "formula": d.formula,
                "description": d.description,
                "stochastic": cls.is_stochastic,
                "produces_bounds": cls.produces_bounds,
                "arbitrary_precision": cls.uses_arbitrary_precision,
            })
        return {"estimators": estimators}

    @app.get("/api/convergence")
    def api_convergence():
        """Plotly figure for one estimator's convergence, cartesian or orbital.

        Thin adapter: validate the query parameters, resolve the estimator, call the
        existing pipeline (measure -> convergence_spec/orbital_spec -> to_plotly_figure)
        via `_convergence_payload`, and return JSON. It computes no mathematics. The
        `view` parameter is optional and defaults to "cartesian". Validation order: a
        missing `estimator` or an invalid `view` is 400; a well-formed request that
        names an estimator with no chart is 404.
        """
        name = request.args.get("estimator", "")
        if not name:
            return {"error": "query parameter 'estimator' is required"}, 400
        view = request.args.get("view", "cartesian")
        if view not in _VIEW_SPECS:
            return {
                "error": "view must be 'cartesian' or 'orbital'",
                "valid_views": sorted(_VIEW_SPECS),
            }, 400
        # Chartable = registered AND has a run recipe in PROFILES (currently all seven).
        chartable = {c.name: c for c in all_estimators() if c.name in PROFILES}
        if name not in chartable:
            return {
                "error": f"unknown estimator {name!r}",
                "valid_estimators": sorted(chartable),
            }, 404
        return {"estimator": name, "view": view, **_convergence_payload(chartable[name], view)}

    return app


if __name__ == "__main__":
    # Headless verification via Flask's test client -- no server, no port binding.
    app = create_app()
    client = app.test_client()

    # 1. Health: 200, JSON, the liveness payload.
    r = client.get("/health")
    assert r.status_code == 200, r.status_code
    assert "application/json" in r.content_type, r.content_type
    assert r.get_json() == {"status": "ok"}, r.get_json()

    # 2. Observatory page: 200 HTML carrying the scaffold that wires to the two APIs.
    #    All algorithm data is fetched and composited client-side, so it is NOT in the
    #    server HTML; assert the observatory elements and the API/Plotly hooks instead.
    r = client.get("/")
    assert r.status_code == 200, r.status_code
    assert "text/html" in r.content_type, r.content_type
    body = r.get_data(as_text=True)
    for marker in (
        "<title>The Convergence Orrery</title>",
        "cdn.plot.ly/plotly",                  # Plotly.js from CDN
        'id="starfield"', 'id="pi-core"',       # observatory: starfield + glowing pi
        'data-mode="orrery"', 'data-mode="unrolled"',  # the global toggle
        'id="chart"', 'id="dossier"',           # the polar field and the dossier card
        "mergeFigures",                         # the seven traces merged client-side
        "360 / n",                              # per-spiral phase offset into its own lane
        "view=orbital", "view=cartesian",       # both views of the existing API
        "/api/estimators", "/api/convergence",  # reuses the existing endpoints unchanged
        "Plotly.react",                         # draws the merged figure
    ):
        assert marker in body, marker

    # 3. An unknown route -> 404 (routing is real; there is no catch-all).
    assert client.get("/does-not-exist").status_code == 404

    # 4. The factory yields independent instances and honours config.
    other = create_app({"TESTING": True})
    assert other is not app and other.config["TESTING"] is True

    # 5. Catalog endpoint: a JSON object with one entry per registered estimator,
    #    each class's runtime metadata joined with its dossier content.
    r = client.get("/api/estimators")
    assert r.status_code == 200, r.status_code
    assert "application/json" in r.content_type, r.content_type
    payload = r.get_json()
    assert set(payload) == {"estimators"}, set(payload)
    cat = payload["estimators"]
    assert [e["name"] for e in cat] == sorted(d.name for d in all_dossiers())
    fields = {"name", "effort_unit", "convergence_class", "discoverer", "year",
              "formula", "description", "stochastic", "produces_bounds",
              "arbitrary_precision"}
    for e in cat:
        assert set(e) == fields, set(e) ^ fields
        assert isinstance(e["name"], str) and e["name"]
        assert isinstance(e["effort_unit"], str) and e["effort_unit"]
        assert e["convergence_class"] in {"sublinear", "linear", "superlinear"}
        assert all(isinstance(e[f], bool)
                   for f in ("stochastic", "produces_bounds", "arbitrary_precision"))
    by = {e["name"]: e for e in cat}
    assert by["Monte Carlo"]["stochastic"] is True
    assert by["Archimedes"]["produces_bounds"] is True
    assert by["Ramanujan"]["arbitrary_precision"] is True
    assert by["Gregory-Leibniz"]["convergence_class"] == "sublinear"
    assert by["Gauss-Legendre"]["convergence_class"] == "superlinear"

    # 6. Convergence endpoint -- a valid cartesian request.
    r = client.get("/api/convergence?estimator=Gregory-Leibniz&view=cartesian")
    assert r.status_code == 200, r.status_code
    assert "application/json" in r.content_type, r.content_type
    j = r.get_json()
    assert j["estimator"] == "Gregory-Leibniz" and j["view"] == "cartesian"
    assert j["convergence_class"] == "sublinear" and j["effort_unit"] == "terms"
    assert j["figure"]["data"][0]["type"] == "scatter"
    assert j["figure"]["layout"]["xaxis"]["type"] == "log"
    assert j["figure"]["layout"]["yaxis"]["type"] == "log"

    # 7. A valid orbital request -> a scatterpolar figure with a log radial axis.
    j = client.get("/api/convergence?estimator=Gregory-Leibniz&view=orbital").get_json()
    assert j["view"] == "orbital"
    assert j["figure"]["data"][0]["type"] == "scatterpolar"
    assert j["figure"]["layout"]["polar"]["radialaxis"]["type"] == "log"
    assert "xaxis" not in j["figure"]["layout"]

    # 8. The view parameter defaults to cartesian.
    j = client.get("/api/convergence?estimator=Ramanujan").get_json()
    assert j["view"] == "cartesian" and j["figure"]["data"][0]["type"] == "scatter"

    # 9. A missing estimator -> 400.
    r = client.get("/api/convergence")
    assert r.status_code == 400 and "error" in r.get_json()

    # 10. An invalid view -> 400, with the allowed values.
    r = client.get("/api/convergence?estimator=Ramanujan&view=spiral")
    assert r.status_code == 400
    assert r.get_json()["valid_views"] == ["cartesian", "orbital"]

    # 11. An unknown estimator -> 404, with the chartable names.
    r = client.get("/api/convergence?estimator=Squircle")
    assert r.status_code == 404
    body404 = r.get_json()
    assert "Squircle" in body404["error"] and "Ramanujan" in body404["valid_estimators"]

    # 12. The endpoint's figure equals the direct pipeline output -- the adapter adds
    #     nothing. Archimedes is deterministic, so the two curves coincide exactly.
    cls = {c.name: c for c in all_estimators()}["Archimedes"]
    prof = PROFILES["Archimedes"]
    cc = dossier_for("Archimedes").convergence_class
    curve = measure(cls(**prof.construct_kwargs), prof.efforts, dps=prof.measure_dps)
    direct_cart = to_plotly_figure(convergence_spec(curve, cc, label="Archimedes", effort_unit=cls.effort_unit))
    direct_orb = to_plotly_figure(orbital_spec(curve, cc, label="Archimedes", effort_unit=cls.effort_unit))
    assert client.get("/api/convergence?estimator=Archimedes&view=cartesian").get_json()["figure"] == direct_cart
    assert client.get("/api/convergence?estimator=Archimedes&view=orbital").get_json()["figure"] == direct_orb

    names = [e["name"] for e in cat]
    print("web.py: all sanity checks passed")
    print("  GET /health             -> 200  {'status': 'ok'}")
    print(f"  GET /                   -> 200  HTML dashboard ({len(body)} bytes)")
    print(f"  GET /api/estimators     -> 200  JSON ({len(cat)} estimators)")
    print("  GET /api/convergence    -> 200  cartesian=scatter(log/log), orbital=scatterpolar(log r)")
    print("  /api/convergence errors -> missing=400, bad view=400, unknown=404")