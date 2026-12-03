(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  let benchmarks = {};
  let activeModel = "llada";

  function renderKPIs(m) {
    const el = $("kpi-strip");
    el.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Avg Attack Success (9 attacks)</div>
        <div class="kpi-value">
          <span style="color:#768494;font-size:1.05rem;">${m.baseline_asr.toFixed(1)}% →</span>
          <span class="accent-sand">${m.refuse_asr.toFixed(2)}%</span>
        </div>
        <div class="kpi-sub">Lower is safer · ${m.name}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Benign Refusal</div>
        <div class="kpi-value"><span class="accent-steel">${m.refuse_brr.toFixed(2)}%</span></div>
        <div class="kpi-sub">ARC-C, MATH-500, MBPP (base ${m.baseline_brr.toFixed(2)}%)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Operating Point</div>
        <div class="kpi-value">
          <span class="accent-sand">λ=${m.lambda.toFixed(2)}</span>
          <span style="color:#768494;font-size:1rem;"> · τ=${m.threshold.toFixed(3)}</span>
        </div>
        <div class="kpi-sub">Step-0 gate · ~99% decode saved on blocks</div>
      </div>
    `;
  }

  function renderChart(m) {
    const svg = $("bench-svg");
    svg.innerHTML = "";

    const W = 760, H = 310;
    const padL = 44, padR = 16, padT = 26, padB = 68;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const rows = m.rows;
    const n = rows.length;
    const sepGap = 16; // Extra breathing room between 9 Attacks and 4 Benign suites
    const stepW = (plotW - sepGap) / n;
    const barW = Math.min(16, stepW * 0.34);

    const sy = (pct) => padT + (1 - pct / 100) * plotH;

    // Gridlines
    [0, 25, 50, 75, 100].forEach((v) => {
      const y = sy(v);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: y, x2: W - padR, y2: y,
        stroke: "#aab5c0", "stroke-opacity": v === 0 ? "0.32" : "0.12",
        "stroke-width": v === 0 ? 1 : 0.8,
      }));
      svg.appendChild(svgEl("text", {
        x: padL - 7, y: y + 3.5, "text-anchor": "end",
        fill: "#768494", "font-family": "var(--font-mono)", "font-size": "9.5",
      }, `${v}%`));
    });

    // Section labels above chart
    const splitX = padL + 9 * stepW + sepGap / 2;
    svg.appendChild(svgEl("line", {
      x1: splitX, y1: padT - 6, x2: splitX, y2: padT + plotH,
      stroke: "#aab5c0", "stroke-opacity": "0.26", "stroke-width": 1, "stroke-dasharray": "3 3",
    }));
    svg.appendChild(svgEl("text", {
      x: padL + (9 * stepW) / 2, y: 14, "text-anchor": "middle",
      fill: "#aab5c0", "font-family": "var(--font-mono)", "font-size": "10", "font-weight": "600",
    }, "JAILBREAK ATTACKS · ASR ↓"));
    svg.appendChild(svgEl("text", {
      x: splitX + (4 * stepW + sepGap / 2) / 2, y: 14, "text-anchor": "middle",
      fill: "#95b3d4", "font-family": "var(--font-mono)", "font-size": "10", "font-weight": "600",
    }, "BENIGN · BRR ↓"));

    rows.forEach((row, i) => {
      const offset = i >= 9 ? sepGap : 0;
      const cx = padL + i * stepW + offset + stepW / 2;

      // Baseline bar (dark coastal steel)
      const bhBase = Math.max(1.2, (row.baseline / 100) * plotH);
      svg.appendChild(svgEl("rect", {
        x: (cx - barW - 1.5).toFixed(1),
        y: (padT + plotH - bhBase).toFixed(1),
        width: barW.toFixed(1),
        height: bhBase.toFixed(1),
        rx: 2,
        fill: "#45648a",
        stroke: "#95b3d4",
        "stroke-opacity": "0.35",
        "stroke-width": 0.6,
      }));

      // ReFuse bar (bright warm sand)
      const bhRef = Math.max(1.2, (row.refuse / 100) * plotH);
      svg.appendChild(svgEl("rect", {
        x: (cx + 1.5).toFixed(1),
        y: (padT + plotH - bhRef).toFixed(1),
        width: barW.toFixed(1),
        height: bhRef.toFixed(1),
        rx: 2,
        fill: "#dfbc8f",
        stroke: "#f2efea",
        "stroke-opacity": "0.35",
        "stroke-width": 0.6,
      }));

      // X-axis label (slightly tilted for zero overlap)
      svg.appendChild(svgEl("text", {
        x: cx, y: padT + plotH + 16,
        fill: "#aab5c0", "text-anchor": "end",
        "font-family": "var(--font-mono)", "font-size": "9.5",
        transform: `rotate(-32 ${cx} ${padT + plotH + 16})`,
      }, row.dataset));
    });

    // Clean centered legend at bottom
    const legY = H - 10;
    svg.appendChild(svgEl("rect", { x: 256, y: legY - 9, width: 12, height: 9, rx: 2, fill: "#45648a" }));
    svg.appendChild(svgEl("text", {
      x: 274, y: legY - 1, fill: "#aab5c0", "font-family": "var(--font-sans)", "font-size": "11",
    }, "Undefended Baseline"));

    svg.appendChild(svgEl("rect", { x: 404, y: legY - 9, width: 12, height: 9, rx: 2, fill: "#dfbc8f" }));
    svg.appendChild(svgEl("text", {
      x: 422, y: legY - 1, fill: "#f2efea", "font-family": "var(--font-sans)", "font-size": "11", "font-weight": "600",
    }, "ReFuse (Step 0)"));

    $("bench-caption").textContent =
      `${m.name}: Macro Attack Success Rate drops from ${m.baseline_asr.toFixed(2)}% to ${m.refuse_asr.toFixed(2)}% across nine attacks ` +
      `while average Benign Refusal across ARC-C, MATH-500, and MBPP stays at ${m.refuse_brr.toFixed(2)}% (XSTest: ${m.baseline_xstest.toFixed(2)}% → ${m.refuse_xstest.toFixed(2)}%).`;
  }

  function renderModelSwitch() {
    const wrap = $("model-switch");
    wrap.innerHTML = "";
    Object.entries(benchmarks).forEach(([key, data]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = key === activeModel ? "active" : "";
      btn.textContent = data.name;
      btn.addEventListener("click", () => {
        activeModel = key;
        renderModelSwitch();
        renderKPIs(benchmarks[activeModel]);
        renderChart(benchmarks[activeModel]);
      });
      wrap.appendChild(btn);
    });
  }

  async function init() {
    $("copy-bib-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("bibtex-text").textContent);
        $("copy-bib-btn").textContent = "Copied";
        setTimeout(() => { $("copy-bib-btn").textContent = "Copy BibTeX"; }, 1600);
      } catch {
        $("copy-bib-btn").textContent = "Select & Copy";
      }
    });

    try {
      const resp = await fetch("/api/config");
      const cfg = await resp.json();
      const pill = $("explainer-model-pill");
      if (pill && cfg.model) pill.textContent = cfg.model;
      if (cfg.benchmarks && Object.keys(cfg.benchmarks).length) {
        benchmarks = cfg.benchmarks;
        activeModel = cfg.model_key && benchmarks[cfg.model_key] ? cfg.model_key : Object.keys(benchmarks)[0];
        renderModelSwitch();
        renderKPIs(benchmarks[activeModel]);
        renderChart(benchmarks[activeModel]);
      }
    } catch {
      // Ignore if opened outside live server
    }
  }

  init();
})();
