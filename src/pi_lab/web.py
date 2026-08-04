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
  * page  GET /                 -> the observatory: one self-contained HTML document
                                   that fetches the JSON APIs client-side and composites
                                   the seven algorithms into one Plotly figure (CDN)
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
from pi_lab.simulator import simulate_one, accuracy_analysis, TARGETS


# The homepage: a single, self-contained HTML document (dark-space CSS + vanilla JS,
# HTML5 Canvas, NO charting library) returned verbatim -- NOT a Jinja template, so its
# JS/CSS braces are literal. It holds no algorithm data; on load it fetches the existing
# JSON APIs (`/api/estimators` for the roster + dossier, `/api/convergence` for each
# algorithm's error array) and renders the Convergence Orrery on a <canvas>. The web
# layer stays a thin adapter.
_DASHBOARD_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>The Convergence Orrery</title>
  <style>
    :root {
      color-scheme: dark;
      --fg: #e8ecf6; --muted: #8b93a7; --dim: #5a627a;
      --panel: rgba(12, 16, 28, 0.85); --line: rgba(255, 255, 255, 0.10);
    }
    * { box-sizing: border-box; }
    html { height: 100%; }
    body { margin: 0; min-height: 100%; overflow-x: hidden; color: var(--fg);
           font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
           background: radial-gradient(ellipse at 50% 35%, #0a1024 0%, #04060f 60%, #020308 100%), #020308; }

    /* The observatory is now a hero section (the first screenful); the page scrolls past it
       to the Pi Simulator below. The two drawing layers fill the hero (absolute, not fixed),
       so they no longer cover the simulator once the reader scrolls. */
    .observatory { position: relative; height: 100vh; min-height: 30rem; overflow: hidden; }
    #stars, #orrery { position: absolute; inset: 0; display: block; }
    #stars { z-index: 0; }
    #orrery { z-index: 1; }

    .hud { position: absolute; top: 1.4rem; left: 2rem; z-index: 2; pointer-events: none; }
    .hud h1 { font-weight: 300; letter-spacing: 0.05em; margin: 0; font-size: 1.55rem; }
    .hud .sub { color: var(--muted); margin: 0.25rem 0 0; font-size: 0.88rem; letter-spacing: 0.03em; }
    .status { position: absolute; bottom: 1rem; left: 2rem; z-index: 2; pointer-events: none;
              color: var(--muted); font-size: 0.8rem; letter-spacing: 0.03em; }
    .scroll-cue { position: absolute; left: 50%; bottom: 1.1rem; transform: translateX(-50%); z-index: 2;
                  color: var(--muted); font-size: 0.78rem; letter-spacing: 0.06em; text-align: center;
                  pointer-events: none; animation: bob 2.4s ease-in-out infinite; }
    @keyframes bob { 0%, 100% { transform: translateX(-50%) translateY(0); }
                     50% { transform: translateX(-50%) translateY(6px); } }

    /* Dossier overlay card (reused from the previous homepage; populated on click). */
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
    /* --- Pi Simulator + Accuracy Comparison: the primary, always-visible experience --- */
    main.content { max-width: 60rem; margin: 0 auto; padding: 3rem 1.5rem 4.5rem; }
    .tbtn { background: rgba(255,255,255,0.08); color: var(--fg); border: 1px solid var(--line);
            border-radius: 0.5rem; padding: 0.55rem 1rem; font-size: 0.9rem; cursor: pointer; letter-spacing: 0.02em; }
    .tbtn:hover { background: rgba(255,255,255,0.16); }
    .tbtn:disabled { opacity: 0.55; cursor: progress; }
    .sim-section { background: var(--panel); border: 1px solid var(--line); border-radius: 1rem;
                   padding: 1.6rem 1.6rem 1.85rem; margin-bottom: 1.8rem; backdrop-filter: blur(8px); }
    .sim-title { font-weight: 500; font-size: 1.5rem; margin: 0 0 0.35rem; letter-spacing: 0.02em; }
    .sim-lead { color: var(--muted); font-size: 0.92rem; margin: 0 0 1.3rem; line-height: 1.55; max-width: 46rem; }
    .sim-controls { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 1rem; margin-bottom: 1.3rem; }
    .sim-controls label { color: var(--muted); font-size: 0.82rem; display: flex; flex-direction: column; gap: 0.35rem; }
    .sim-controls select { background: rgba(255,255,255,0.06); color: var(--fg); border: 1px solid var(--line);
                           border-radius: 0.5rem; padding: 0.5rem 0.7rem; font-size: 0.95rem; min-width: 12rem; }
    .sim-run { align-self: flex-end; }
    .sim-result { font-size: 0.9rem; }
    .sim-row { display: flex; justify-content: space-between; gap: 1.5rem; padding: 0.4rem 0;
               border-bottom: 1px solid rgba(255,255,255,0.07); }
    .sim-k { color: var(--muted); white-space: nowrap; }
    .sim-v { color: var(--fg); font-family: ui-monospace, monospace; text-align: right; word-break: break-all; }
    .sim-v.ok { color: #5ad19a; } .sim-v.bad { color: #ff8e8e; }
    .sim-note { color: var(--dim); font-size: 0.8rem; margin: 0.9rem 0 0; }
    /* comparison table: one row per algorithm, one column per target precision */
    .acc-table { width: 100%; border-collapse: collapse; margin: 0.2rem 0 1.7rem; font-size: 0.88rem; }
    .acc-table th, .acc-table td { padding: 0.55rem 0.7rem; text-align: left;
                                   border-bottom: 1px solid rgba(255,255,255,0.08); vertical-align: top; }
    .acc-table thead th { color: var(--muted); font-weight: 500; letter-spacing: 0.03em;
                          border-bottom: 1px solid var(--line); }
    .acc-table .acc-name { color: var(--fg); white-space: nowrap; }
    .acc-table .acc-mark { display: inline-block; width: 1.2rem; font-weight: 600; }
    .acc-table .acc-ok .acc-mark { color: #5ad19a; }
    .acc-table .acc-bad .acc-mark { color: #ff8e8e; }
    .acc-table .acc-err { color: var(--muted); font-family: ui-monospace, monospace; font-size: 0.82rem; }
    /* per-target summaries + written conclusions */
    .acc-summaries { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr));
                     gap: 1.1rem; margin-bottom: 1.4rem; }
    .acc-sum h4, .acc-concl h4 { margin: 0 0 0.4rem; font-weight: 500; font-size: 0.98rem; }
    .acc-concl p { color: #c8cfde; font-size: 0.9rem; line-height: 1.55; margin: 0 0 0.7rem; }
  </style>
</head>
<body>
  <header class="observatory">
    <canvas id="stars"></canvas>
    <canvas id="orrery"></canvas>

    <div class="hud">
      <h1>The Convergence Orrery</h1>
      <p class="sub">Seven algorithms orbiting &pi;</p>
    </div>

    <aside id="dossier"></aside>
    <p class="status" id="status"></p>
    <div class="scroll-cue">Pi Simulator below &darr;</div>
  </header>

  <main class="content">
    <section id="simulator" class="sim-section">
      <h2 class="sim-title">Pi Simulator</h2>
      <p class="sim-lead">Pick an algorithm and a target precision, then estimate &pi; and read the
         estimate against the true value, its absolute and relative error, the effort spent, the
         runtime, and whether the requested precision was actually reached.</p>
      <div class="sim-controls">
        <label>Algorithm<select id="sim-estimator"></select></label>
        <label>Precision
          <select id="sim-digits">
            <option value="8">8 digits</option>
            <option value="16">16 digits</option>
            <option value="32">32 digits</option>
          </select>
        </label>
        <button type="button" id="sim-run" class="tbtn sim-run">Run Simulation</button>
      </div>
      <div id="sim-result" class="sim-result"></div>
    </section>

    <section class="sim-section">
      <h2 class="sim-title">Accuracy Comparison</h2>
      <p class="sim-lead">Run every algorithm at 8, 16 and 32 digits and compare them side by side:
         which reach each precision, how much effort and time each needs, and which are the most
         accurate &mdash; followed by a short written summary of the findings.</p>
      <button type="button" id="sim-accuracy" class="tbtn">Accuracy Comparison</button>
      <div id="sim-accuracy-result" class="sim-result"></div>
    </section>
  </main>

  <script>
    // The Convergence Orrery -- a Canvas observatory (no charting library). Powered by the
    // existing JSON APIs:
    //   GET /api/estimators                      -> the seven bodies: name (label),
    //       convergence_class (colour + orbital band), and the full dossier payload.
    //   GET /api/convergence?estimator=&view=orbital -> each algorithm's error array r[],
    //       read as DATA (not via a chart library). From r[] we derive a "reach"
    //       (-log10 min error ~ correct digits) and a "rate" (digits per step); reach +
    //       convergence class set the orbit lane, rate sets the orbital speed.
    var CLASS_COLOURS = { sublinear: "#0072B2", linear: "#E69F00", superlinear: "#009E73" };
    var CLASS_BAND = { superlinear: 0, linear: 1, sublinear: 2 };   // 0 = innermost band
    var OMEGA_MIN = 0.16, OMEGA_MAX = 0.55;                          // rad/sec

    var worlds = [];        // /api/estimators records, cached for the dossier
    var bodies = [];        // scene state, one per algorithm
    var hovered = -1;
    var lastMouse = null;

    var starsCanvas, starsCtx, orreryCanvas, octx, dossier, statusEl, obsEl;
    var stars = [];
    var cx = 0, cy = 0, maxR = 0, dpr = 1, viewW = 0, viewH = 0;
    var t0 = 0, raf = null;

    function hexA(hex, a) {
      var n = parseInt(hex.slice(1), 16);
      return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
    }

    // ---- sizing / starfield (responsive) --------------------------------------
    function fit() {
      var w = obsEl.clientWidth, h = obsEl.clientHeight;   // size to the observatory hero, not the page
      viewW = w; viewH = h;
      dpr = window.devicePixelRatio || 1;
      [starsCanvas, orreryCanvas].forEach(function (cv) {
        cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
        cv.style.width = w + "px"; cv.style.height = h + "px";
      });
      starsCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cx = w / 2; cy = h / 2;
      maxR = Math.min(w, h) * 0.5 - 70;
      if (maxR < 80) { maxR = Math.max(60, Math.min(w, h) * 0.42); }
      layoutLanes();
      makeStars(w, h);
      drawStars(w, h);
    }

    function makeStars(w, h) {
      stars = [];
      var n = Math.round(Math.min(280, (w * h) / 9000));
      for (var i = 0; i < n; i++) {
        stars.push({ x: Math.random() * w, y: Math.random() * h,
                     r: Math.random() * 1.4 + 0.3, a: Math.random() * 0.7 + 0.2 });
      }
    }

    function drawStars(w, h) {
      starsCtx.clearRect(0, 0, w, h);
      starsCtx.fillStyle = "#ffffff";
      for (var i = 0; i < stars.length; i++) {
        var s = stars[i];
        starsCtx.globalAlpha = s.a;
        starsCtx.beginPath();
        starsCtx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        starsCtx.fill();
      }
      starsCtx.globalAlpha = 1;
    }

    // ---- scene model ----------------------------------------------------------
    // Each body's lane radius depends on the current maxR; ranks are fixed (set once
    // from the convergence metrics), so layoutLanes() just re-spaces them on resize.
    function layoutLanes() {
      if (!bodies.length) { return; }
      var innerR = Math.max(46, maxR * 0.18);
      var step = (maxR - innerR) / Math.max(1, bodies.length - 1);
      for (var i = 0; i < bodies.length; i++) {
        bodies[i].radius = innerR + bodies[i].rank * step;
      }
    }

    // Build bodies from the roster + the per-algorithm error arrays.
    function buildBodies(records, rArrays) {
      var metrics = records.map(function (rec, i) {
        var pos = (rArrays[i] || []).filter(function (v) { return v > 0; });
        var reach = 0, rate = 0;
        if (pos.length) {
          var mn = Math.min.apply(null, pos), mx = Math.max.apply(null, pos);
          reach = -Math.log(mn) / Math.LN10;                                   // ~ correct digits
          rate = (pos.length > 1 && mx > mn) ? (Math.log(mx / mn) / Math.LN10) / (pos.length - 1) : 0;
        }
        return { rec: rec, reach: reach, rate: rate };
      });

      // Order innermost -> outermost by (band asc, reach desc): superlinear inside, then
      // linear by accuracy, then sublinear -- the convergence-order taxonomy as rings.
      var order = metrics.slice().sort(function (a, b) {
        var ba = CLASS_BAND[a.rec.convergence_class], bb = CLASS_BAND[b.rec.convergence_class];
        return (ba !== bb) ? ba - bb : b.reach - a.reach;
      });
      var rankOf = {};
      for (var k = 0; k < order.length; k++) { rankOf[order[k].rec.name] = k; }

      var rates = metrics.map(function (m) { return m.rate; });
      var minRate = Math.min.apply(null, rates), maxRate = Math.max.apply(null, rates);

      bodies = metrics.map(function (m, i) {
        var rateNorm = (maxRate > minRate) ? (m.rate - minRate) / (maxRate - minRate) : 0.5;
        return {
          name: m.rec.name,
          color: CLASS_COLOURS[m.rec.convergence_class] || "#9aa3b8",
          rank: rankOf[m.rec.name],
          omega: OMEGA_MIN + rateNorm * (OMEGA_MAX - OMEGA_MIN),
          angle0: i * (Math.PI * 2 / records.length),
          radius: 0, x: 0, y: 0
        };
      });
      layoutLanes();
    }

    // ---- hit testing (hover + click) ------------------------------------------
    function nearestBody(mx, my) {
      var best = -1, bestD = 18;   // px (CSS units; ctx is scaled by dpr)
      for (var i = 0; i < bodies.length; i++) {
        var dx = bodies[i].x - mx, dy = bodies[i].y - my;
        var d = Math.sqrt(dx * dx + dy * dy);
        if (d < bestD) { bestD = d; best = i; }
      }
      return best;
    }

    // ---- the animation loop ---------------------------------------------------
    function frame(ts) {
      if (!t0) { t0 = ts; }
      var t = (ts - t0) / 1000;
      var w = viewW, h = viewH;
      octx.clearRect(0, 0, w, h);

      // re-evaluate hover each frame so it tracks the moving bodies under a still cursor
      if (lastMouse) {
        hovered = nearestBody(lastMouse.x, lastMouse.y);
        orreryCanvas.style.cursor = (hovered >= 0) ? "pointer" : "default";
      }

      // glowing pi at the centre
      var pulse = 0.5 + 0.5 * Math.sin(t * 1.6);
      var glowR = Math.max(40, maxR * 0.16) * (1 + 0.06 * pulse);
      var g = octx.createRadialGradient(cx, cy, 0, cx, cy, glowR);
      g.addColorStop(0, "rgba(185,208,255," + (0.55 + 0.25 * pulse) + ")");
      g.addColorStop(0.4, "rgba(120,150,255,0.22)");
      g.addColorStop(1, "rgba(80,120,255,0)");
      octx.fillStyle = g;
      octx.beginPath(); octx.arc(cx, cy, glowR, 0, Math.PI * 2); octx.fill();

      octx.save();
      octx.font = "300 " + Math.max(26, maxR * 0.17) + "px ui-sans-serif, system-ui, sans-serif";
      octx.textAlign = "center"; octx.textBaseline = "middle";
      octx.shadowColor = "rgba(150,180,255,0.9)"; octx.shadowBlur = 24;
      octx.fillStyle = "#eaf0ff";
      octx.fillText("π", cx, cy);
      octx.restore();

      // faint orbit rings (the distinct lanes)
      for (var i = 0; i < bodies.length; i++) {
        octx.beginPath();
        octx.arc(cx, cy, bodies[i].radius, 0, Math.PI * 2);
        octx.strokeStyle = (i === hovered) ? hexA(bodies[i].color, 0.5) : "rgba(255,255,255,0.06)";
        octx.lineWidth = 1;
        octx.stroke();
      }

      // bodies, trails and labels
      for (var i = 0; i < bodies.length; i++) {
        var b = bodies[i];
        var ang = b.angle0 + b.omega * t;
        b.x = cx + b.radius * Math.cos(ang);
        b.y = cy + b.radius * Math.sin(ang);
        var isH = (i === hovered);
        var dim = (hovered >= 0 && !isH) ? 0.25 : 1.0;

        octx.beginPath();
        octx.arc(cx, cy, b.radius, ang - 0.55, ang);   // short trailing arc
        octx.strokeStyle = hexA(b.color, 0.28 * dim);
        octx.lineWidth = isH ? 3 : 2;
        octx.stroke();

        octx.save();
        octx.globalAlpha = dim;
        octx.shadowColor = b.color; octx.shadowBlur = isH ? 22 : 12;
        octx.fillStyle = b.color;
        octx.beginPath(); octx.arc(b.x, b.y, isH ? 9 : 6, 0, Math.PI * 2); octx.fill();
        octx.restore();

        var ux = Math.cos(ang), uy = Math.sin(ang);
        octx.globalAlpha = isH ? 1 : 0.78 * dim;
        octx.font = (isH ? "600 14" : "400 12") + "px ui-sans-serif, system-ui, sans-serif";
        octx.fillStyle = isH ? "#ffffff" : "#cfd6e4";
        octx.textAlign = (ux >= 0) ? "left" : "right";
        octx.textBaseline = "middle";
        octx.shadowColor = "rgba(0,0,0,0.85)"; octx.shadowBlur = 4;
        octx.fillText(b.name, b.x + ux * 12, b.y + uy * 12);
        octx.shadowBlur = 0; octx.globalAlpha = 1;
      }

      raf = requestAnimationFrame(frame);
    }

    // ---- dossier (reused; populated from the cached /api/estimators record) ----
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

    // ---- boot -----------------------------------------------------------------
    // ---- simulator (uses /api/simulate and /api/accuracy; observatory unaffected) ----
    function populateSimSelect() {
      var sel = document.getElementById("sim-estimator");
      sel.innerHTML = "";
      for (var i = 0; i < worlds.length; i++) {
        var o = document.createElement("option");
        o.value = worlds[i].name; o.textContent = worlds[i].name;
        sel.appendChild(o);
      }
    }

    function kvRow(label, value, cls) {
      var r = document.createElement("div"); r.className = "sim-row";
      var k = document.createElement("span"); k.className = "sim-k"; k.textContent = label;
      var v = document.createElement("span"); v.className = "sim-v" + (cls ? " " + cls : "");
      v.textContent = (value === null || value === undefined) ? "—" : value;
      r.appendChild(k); r.appendChild(v); return r;
    }

    function renderSimResult(d) {
      var el = document.getElementById("sim-result");
      el.innerHTML = "";
      el.appendChild(kvRow("Estimated π", d.estimate));
      el.appendChild(kvRow("Actual π", d.actual_pi));
      el.appendChild(kvRow("Requested precision", d.requested_digits + " digits"));
      el.appendChild(kvRow("Absolute error", d.absolute_error));
      el.appendChild(kvRow("Relative error", d.relative_error));
      el.appendChild(kvRow("Effort used", d.effort + " " + d.effort_unit));
      el.appendChild(kvRow("Runtime", (d.runtime_seconds * 1000).toFixed(2) + " ms"));
      el.appendChild(kvRow("Reached precision", d.success ? "yes" : "no", d.success ? "ok" : "bad"));
    }

    function runSimulation() {
      var name = document.getElementById("sim-estimator").value;
      var digits = document.getElementById("sim-digits").value;
      var el = document.getElementById("sim-result");
      var btn = document.getElementById("sim-run");
      el.textContent = "Running…"; btn.disabled = true;
      fetch("/api/simulate?estimator=" + encodeURIComponent(name) + "&digits=" + encodeURIComponent(digits))
        .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
        .then(function (res) {
          if (!res.ok) { el.textContent = (res.j && res.j.error) || "Simulation failed"; return; }
          renderSimResult(res.j);
        })
        .catch(function (err) { el.textContent = "Simulation failed: " + err.message; })
        .then(function () { btn.disabled = false; });
    }

    function renderAccuracy(a) {
      var el = document.getElementById("sim-accuracy-result");
      el.innerHTML = "";

      // Group the flat rows by algorithm (first-seen order) and by precision, so the
      // comparison reads as one row per algorithm with a column per target precision.
      var names = [], byName = {};
      for (var i = 0; i < a.rows.length; i++) {
        var row = a.rows[i];
        if (!byName[row.estimator]) { byName[row.estimator] = {}; names.push(row.estimator); }
        byName[row.estimator][row.requested_digits] = row;
      }

      var table = document.createElement("table"); table.className = "acc-table";
      var thead = document.createElement("thead"), htr = document.createElement("tr");
      var hAlgo = document.createElement("th"); hAlgo.textContent = "Algorithm"; htr.appendChild(hAlgo);
      for (var t = 0; t < a.targets.length; t++) {
        var th = document.createElement("th"); th.textContent = a.targets[t] + " digits"; htr.appendChild(th);
      }
      thead.appendChild(htr); table.appendChild(thead);

      var tbody = document.createElement("tbody");
      for (var n = 0; n < names.length; n++) {
        var tr = document.createElement("tr");
        var nameTd = document.createElement("td"); nameTd.className = "acc-name";
        nameTd.textContent = names[n]; tr.appendChild(nameTd);
        for (var c = 0; c < a.targets.length; c++) {
          var rec = byName[names[n]][a.targets[c]];
          var td = document.createElement("td");
          if (rec) {
            td.className = rec.success ? "acc-ok" : "acc-bad";
            var mark = document.createElement("span"); mark.className = "acc-mark";
            mark.textContent = rec.success ? "✓" : "✗";
            var err = document.createElement("span"); err.className = "acc-err";
            err.textContent = rec.absolute_error;
            td.appendChild(mark); td.appendChild(err);
          } else {
            td.textContent = "—";
          }
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody); el.appendChild(table);

      // Per-target summaries: winners are chosen among the runs that reached the target
      // (fastest / slowest / least / most effort), plus best/worst accuracy over all runs.
      var sums = document.createElement("div"); sums.className = "acc-summaries";
      for (var t2 = 0; t2 < a.targets.length; t2++) {
        var d = a.targets[t2], s = a.summaries[String(d)];
        var block = document.createElement("div"); block.className = "acc-sum";
        var h = document.createElement("h4"); h.textContent = d + " digits"; block.appendChild(h);
        block.appendChild(kvRow("Fastest", s.fastest));
        block.appendChild(kvRow("Slowest", s.slowest));
        block.appendChild(kvRow("Least effort", s.least_effort));
        block.appendChild(kvRow("Most effort", s.most_effort));
        block.appendChild(kvRow("Best accuracy", s.best_accuracy));
        block.appendChild(kvRow("Worst accuracy", s.worst_accuracy));
        sums.appendChild(block);
      }
      el.appendChild(sums);

      var concl = document.createElement("div"); concl.className = "acc-concl";
      var ch = document.createElement("h4"); ch.textContent = "Conclusions"; concl.appendChild(ch);
      for (var k = 0; k < a.conclusions.length; k++) {
        var p = document.createElement("p"); p.textContent = a.conclusions[k]; concl.appendChild(p);
      }
      el.appendChild(concl);
    }

    function runAccuracy() {
      var el = document.getElementById("sim-accuracy-result");
      var btn = document.getElementById("sim-accuracy");
      el.textContent = "Analysing every algorithm at 8, 16 and 32 digits…"; btn.disabled = true;
      fetch("/api/accuracy").then(function (r) { return r.json(); }).then(renderAccuracy)
        .catch(function (err) { el.textContent = "Analysis failed: " + err.message; })
        .then(function () { btn.disabled = false; });
    }

    function init() {
      obsEl = document.querySelector(".observatory");
      starsCanvas = document.getElementById("stars");
      orreryCanvas = document.getElementById("orrery");
      starsCtx = starsCanvas.getContext("2d");
      octx = orreryCanvas.getContext("2d");
      dossier = document.getElementById("dossier");
      statusEl = document.getElementById("status");

      orreryCanvas.addEventListener("mousemove", function (ev) {
        var rect = orreryCanvas.getBoundingClientRect();
        lastMouse = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
      });
      orreryCanvas.addEventListener("mouseleave", function () {
        lastMouse = null; hovered = -1; orreryCanvas.style.cursor = "default";
      });
      orreryCanvas.addEventListener("click", function (ev) {
        var rect = orreryCanvas.getBoundingClientRect();
        var i = nearestBody(ev.clientX - rect.left, ev.clientY - rect.top);
        if (i >= 0) { showDossier(bodies[i].name); } else { closeDossier(); }
      });
      window.addEventListener("resize", fit);
      document.getElementById("sim-run").addEventListener("click", runSimulation);
      document.getElementById("sim-accuracy").addEventListener("click", runAccuracy);

      fit();                                   // size canvases + draw the starfield now
      raf = requestAnimationFrame(frame);      // pi + starfield animate immediately

      statusEl.textContent = "Charting the observatory…";
      fetch("/api/estimators")
        .then(function (r) { return r.json(); })
        .then(function (data) {
          worlds = data.estimators;
          populateSimSelect();
          return Promise.all(worlds.map(function (e) {
            return fetch("/api/convergence?estimator=" + encodeURIComponent(e.name) + "&view=orbital")
              .then(function (r) { return r.json(); })
              .then(function (j) { return j.figure.data[0].r; })   // reuse the error array
              .catch(function () { return []; });                  // graceful per-body fallback
          }));
        })
        .then(function (rArrays) {
          buildBodies(worlds, rArrays);
          layoutLanes();
          statusEl.textContent = "Seven algorithms orbiting π · hover to highlight · click for the dossier";
        })
        .catch(function (err) {
          statusEl.textContent = "Could not load the observatory: " + err.message;
        });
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

    @app.get("/api/simulate")
    def api_simulate():
        """Run one estimator to a target precision (8, 16, or 32 digits).

        Thin adapter: validate, then call the simulator (which reuses the engine) and
        return its result. Validation order: a missing estimator or a non-{8,16,32}
        digits is 400; a well-formed request naming an unknown estimator is 404.
        """
        name = request.args.get("estimator", "")
        if not name:
            return {"error": "query parameter 'estimator' is required"}, 400
        digits_raw = request.args.get("digits", "")
        try:
            digits = int(digits_raw)
        except ValueError:
            return {"error": "query parameter 'digits' must be an integer (8, 16, or 32)"}, 400
        if digits not in TARGETS:
            return {"error": "digits must be one of 8, 16, 32", "valid_digits": list(TARGETS)}, 400
        chartable = {c.name: c for c in all_estimators()}
        if name not in chartable:
            return {"error": f"unknown estimator {name!r}", "valid_estimators": sorted(chartable)}, 404
        return simulate_one(name, digits)

    @app.get("/api/accuracy")
    def api_accuracy():
        """Compare every estimator at 8, 16, and 32 digits, with written conclusions."""
        return accuracy_analysis()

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

    # 2. Observatory homepage: 200 HTML carrying the Canvas observatory that wires to
    #    the APIs. All algorithm data is fetched client-side, so it is NOT in the server
    #    HTML; assert the canvas/animation elements and the API reuse, and assert that
    #    Plotly is ABSENT from the homepage (it is reserved for later analysis views).
    r = client.get("/")
    assert r.status_code == 200, r.status_code
    assert "text/html" in r.content_type, r.content_type
    body = r.get_data(as_text=True)
    for marker in (
        "<title>The Convergence Orrery</title>",
        'class="observatory"',                   # the observatory is preserved, now a hero section
        'id="stars"', 'id="orrery"',            # the two canvas layers (starfield + orrery)
        "getContext",                            # HTML5 Canvas 2D rendering
        "requestAnimationFrame",                 # the animation loop
        'id="dossier"',                          # the dossier overlay card
        "nearestBody",                           # hover / click hit-testing on the canvas
        "fillText",                              # glowing pi glyph + algorithm labels
        "/api/estimators",                       # roster + dossier content (one call)
        "view=orbital",                          # convergence data reused (r[] -> lane + speed)
        "Pi Simulator", 'id="simulator"', "sim-section",          # the visible simulator section
        'id="sim-estimator"', 'id="sim-digits"', 'id="sim-run"',  # algorithm + precision + run
        "Run Simulation",                        # the run control's label
        '<option value="8">', '<option value="16">', '<option value="32">',  # the 8/16/32 choices
        'id="sim-result"',                       # where the seven result fields render
        "Accuracy Comparison",                   # the comparison section + button label
        'id="sim-accuracy"', 'id="sim-accuracy-result"',          # comparison trigger + output
        "acc-table",                             # the comparison table the script builds
        "/api/simulate", "/api/accuracy",        # the endpoints the page calls
        "runSimulation", "renderAccuracy",       # simulator + comparison wiring
    ):
        assert marker in body, marker
    for absent in ("cdn.plot.ly", "Plotly.react", "Plotly.newPlot", "scatterpolar"):
        assert absent not in body, ("plotly leaked into homepage", absent)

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

    # 13. Simulate endpoint: a valid request returns the full result contract.
    r = client.get("/api/simulate?estimator=" + cat[0]["name"] + "&digits=8")
    assert r.status_code == 200, r.status_code
    assert "application/json" in r.content_type, r.content_type
    sim = r.get_json()
    sim_keys = {"estimator", "effort_unit", "requested_digits", "estimate", "actual_pi",
                "absolute_error", "relative_error", "effort", "runtime_seconds", "success"}
    assert set(sim) == sim_keys, set(sim) ^ sim_keys
    assert sim["estimator"] == cat[0]["name"] and sim["requested_digits"] == 8
    assert isinstance(sim["success"], bool) and isinstance(sim["effort"], int)
    assert isinstance(sim["runtime_seconds"], (int, float))

    # 14. Simulate validation: missing estimator -> 400, bad digits -> 400, unknown -> 404.
    assert client.get("/api/simulate?digits=8").status_code == 400
    assert client.get("/api/simulate?estimator=" + cat[0]["name"] + "&digits=10").status_code == 400
    assert client.get("/api/simulate?estimator=Squircle&digits=8").status_code == 404

    # 15. Accuracy endpoint: targets 8/16/32, one row per (estimator, target), conclusions.
    r = client.get("/api/accuracy")
    assert r.status_code == 200, r.status_code
    acc = r.get_json()
    assert acc["targets"] == [8, 16, 32]
    assert set(acc["summaries"]) == {"8", "16", "32"}
    assert len(acc["rows"]) == len(cat) * 3
    for d in ("8", "16", "32"):
        s = acc["summaries"][d]
        assert {"fastest", "slowest", "least_effort", "most_effort",
                "best_accuracy", "worst_accuracy"} <= set(s)
        assert s["best_accuracy"] in [e["name"] for e in cat]
    assert isinstance(acc["conclusions"], list) and len(acc["conclusions"]) >= 3

    names = [e["name"] for e in cat]
    print("web.py: all sanity checks passed")
    print("  GET /health             -> 200  {'status': 'ok'}")
    print(f"  GET /                   -> 200  HTML dashboard ({len(body)} bytes)")
    print(f"  GET /api/estimators     -> 200  JSON ({len(cat)} estimators)")
    print("  GET /api/convergence    -> 200  cartesian=scatter(log/log), orbital=scatterpolar(log r)")
    print("  /api/convergence errors -> missing=400, bad view=400, unknown=404")
    print(f"  GET /api/simulate       -> 200  {sim['estimator']} @ 8 digits (success={sim['success']})")
    print(f"  GET /api/accuracy       -> 200  {len(acc['rows'])} rows, {len(acc['conclusions'])} conclusions")