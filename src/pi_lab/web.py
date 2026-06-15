# → src/pi_lab/web.py
"""Flask shell for the Pi Estimation Laboratory -- the Convergence Orrery web layer.

This is the top of the stack and a pure ADAPTER: it imports the engine, the analysis
layer, `viz`, and `dossier`, and translates between HTTP and those already-built,
framework-free pieces -- never the reverse. The web layer computes no mathematics and
owns no state; it constructs figures and content from the lower layers and serves them.

This first step is only the shell. `create_app()` builds a Flask application, registers
two routes, and returns it -- the application-factory pattern, so tests and future
configurations can build isolated instances, and so the surface can grow (blueprints,
an `/api` namespace, templates, static assets) without rework. There is no dashboard,
no JavaScript, no Plotly, no database, no authentication, and no Flask extension here.

Routes, by kind (only the first two exist yet):
  * ops   GET /health  -> JSON liveness, monitorable, no engine dependency
  * page  GET /         -> the landing page (server-rendered HTML), which doubles as a
                           wiring proof: it lists the registered algorithms via the
                           `dossier` layer, exercising web -> dossier -> registry
  * data  GET /api/*    -> reserved for the future figure/metadata endpoints (none yet)

How the future fits (explained, not built here): a `/api/convergence` endpoint will
call the existing pipeline -- measure() -> convergence_spec/orbital_spec -> PlotSpec ->
to_plotly_figure -> a JSON-serializable figure dict -- and simply `return` that dict;
Flask serialises it and the browser draws it with `Plotly.newPlot`. Flask adds nothing
to the figure. As the surface grows this module becomes a `web/` package (an `__init__`
factory, `api`, page blueprints, `templates/`, `static/`); starting as one module keeps
this step minimal.
"""

from __future__ import annotations

from flask import Flask, render_template_string

from pi_lab.core.registry import all_estimators
from pi_lab.dossier import all_dossiers


# A deliberately tiny landing page: dark, in the observatory's voice, listing the seven
# algorithms as a faithful (static) precursor to the orrery home. No script, no chart.
_LANDING_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>The Convergence Orrery</title>
  <style>
    :root { color-scheme: dark; }
    body { margin: 0; min-height: 100vh; background: #05070d; color: #e6e6e6;
           font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
           display: flex; align-items: center; justify-content: center; }
    main { width: 100%; max-width: 44rem; padding: 3rem 1.5rem; }
    h1 { font-weight: 400; letter-spacing: 0.01em; margin: 0 0 0.35rem; font-size: 1.9rem; }
    .sub { color: #8b93a7; margin: 0 0 2rem; }
    ul { list-style: none; padding: 0; margin: 0; }
    li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.55rem 0;
         border-bottom: 1px solid rgba(255, 255, 255, 0.08); }
    .name { color: #f0f0f3; }
    .meta { color: #8b93a7; font-family: ui-monospace, monospace; font-size: 0.85rem;
            font-variant-numeric: tabular-nums; }
    footer { margin-top: 2rem; color: #5a627a; font-family: ui-monospace, monospace;
             font-size: 0.8rem; }
  </style>
</head>
<body>
  <main>
    <h1>The Convergence Orrery</h1>
    <p class="sub">Seven ways of reaching for &pi;. &middot; early shell, dashboard to come</p>
    <ul>
      {% for d in dossiers %}
      <li><span class="name">{{ d.name }}</span><span class="meta">{{ d.year }} &middot; {{ d.convergence_class }}</span></li>
      {% endfor %}
    </ul>
    <footer>{{ dossiers|length }} algorithms tracked &middot; liveness at <code>/health</code></footer>
  </main>
</body>
</html>
"""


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
        """Landing page; also proves the web layer can reach the dossier/registry."""
        return render_template_string(_LANDING_TEMPLATE, dossiers=all_dossiers())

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

    # 2. Landing: 200, HTML, and the seven algorithms are present -- proving the shell
    #    serves pages AND reaches the dossier layer (web -> dossier -> registry).
    r = client.get("/")
    assert r.status_code == 200, r.status_code
    assert "text/html" in r.content_type, r.content_type
    body = r.get_data(as_text=True)
    assert "The Convergence Orrery" in body
    for nm in ("Gregory-Leibniz", "Ramanujan", "Chudnovsky", "Gauss-Legendre"):
        assert nm in body, nm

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

    names = [e["name"] for e in cat]
    print("web.py: all sanity checks passed")
    print("  GET /health         -> 200 {'status': 'ok'} (application/json)")
    print(f"  GET /               -> 200 HTML ({len(body)} bytes)")
    print(f"  GET /api/estimators -> 200 JSON ({len(cat)} estimators)")
    print(f"  catalog: {names}")