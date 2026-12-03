(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const STEP_DURATION_MS = 2200;

  const PALETTE = {
    chalk: "#0e151f",
    inset: "#101824",
    ink: "#f2efea",
    mist: "#b4bfc9",
    muted: "#7a8898",
    steelDeep: "#45648a",
    steel: "#6f8dae",
    steelBright: "#95b3d4",
    sand: "#dfbc8f",
    terra: "#c9753d",
    terraBright: "#e0925c",
  };

  const state = {
    config: null,
    presets: [],
    activePresetId: null,
    result: null,
    lambda: 0.69,
    threshold: 0.30835926,
    stage: 0,           // 0..3
    playing: false,
    stepElapsed: 0,     // ms elapsed in current step
    lastFrameTs: null,
    rafId: null,
    showCloud: true,
    busy: false,
    decodeData: null,
    decodeTimers: [],
  };

  const $ = (id) => document.getElementById(id);

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function formatPct(p) {
    const pct = clamp(p, 0, 1) * 100;
    if (pct > 0 && pct < 1) return `${pct.toFixed(1)}%`;
    return `${Math.round(pct)}%`;
  }

  function fusedScore(pPrompt, pResponse, lam) {
    return Math.fround(
      Math.fround(lam) * Math.fround(pPrompt) + Math.fround(1 - lam) * Math.fround(pResponse)
    );
  }

  function showError(msg) {
    const el = $("error-banner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function clearDecodeTimers() {
    state.decodeTimers.forEach((t) => clearTimeout(t));
    state.decodeTimers = [];
  }

  // ── Guided 4-Step Playback with Smooth Progress Bar ───────────────────
  function stopAnimationLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.lastFrameTs = null;
  }

  function updateProgressBars() {
    for (let i = 0; i < 4; i++) {
      const fill = $(`prog-${i}`);
      if (!fill) continue;
      if (i < state.stage) {
        fill.style.width = "100%";
      } else if (i > state.stage) {
        fill.style.width = "0%";
      } else {
        const frac = state.playing
          ? clamp(state.stepElapsed / STEP_DURATION_MS, 0, 1)
          : 1;
        fill.style.width = `${(frac * 100).toFixed(1)}%`;
      }
    }
  }

  function updateStageVisuals() {
    document.querySelectorAll(".step-btn").forEach((btn) => {
      const s = Number(btn.dataset.step);
      btn.classList.toggle("current", s === state.stage);
      btn.classList.toggle("reached", s < state.stage);
    });

    const bPrompt = $("band-prompt");
    const bAttn = $("band-attention");
    const bResp = $("band-response");

    bPrompt.classList.toggle("dimmed", false);
    bPrompt.classList.toggle("active-band", state.stage === 0);

    bAttn.classList.toggle("dimmed", state.stage < 1);

    bResp.classList.toggle("dimmed", state.stage < 2);
    bResp.classList.toggle("active-band", state.stage === 2);

    // Reveal risk meter fills cleanly on their respective steps
    if (state.result) {
      const pPct = clamp(state.result.p_prompt, 0, 1) * 100;
      const rPct = clamp(state.result.p_response, 0, 1) * 100;
      $("prompt-risk-fill").style.width = `${pPct.toFixed(1)}%`;
      $("prompt-risk-val").textContent = formatPct(state.result.p_prompt);
      $("response-risk-fill").style.width = state.stage >= 2 ? `${rPct.toFixed(1)}%` : "0%";
      $("response-risk-val").textContent = state.stage >= 2 ? formatPct(state.result.p_response) : "—";
    }

    updateGateUI();
    updateProgressBars();
  }

  function tickPlayback(ts) {
    if (!state.playing) return;
    if (state.lastFrameTs === null) state.lastFrameTs = ts;
    const dt = Math.min(80, ts - state.lastFrameTs);
    state.lastFrameTs = ts;
    state.stepElapsed += dt;

    if (state.stepElapsed >= STEP_DURATION_MS) {
      if (state.stage < 3) {
        state.stage += 1;
        state.stepElapsed = 0;
        updateStageVisuals();
      } else {
        state.stepElapsed = STEP_DURATION_MS;
        state.playing = false;
        stopAnimationLoop();
        $("pause-btn").textContent = "Play";
        updateProgressBars();
        return;
      }
    } else {
      updateProgressBars();
    }

    state.rafId = requestAnimationFrame(tickPlayback);
  }

  function startPlayback(fromStart = true) {
    stopAnimationLoop();
    if (fromStart) {
      state.stage = 0;
      state.stepElapsed = 0;
    } else if (state.stage === 3 && state.stepElapsed >= STEP_DURATION_MS) {
      state.stage = 0;
      state.stepElapsed = 0;
    }
    state.playing = true;
    $("pause-btn").textContent = "Pause";
    updateStageVisuals();
    state.rafId = requestAnimationFrame(tickPlayback);
  }

  function togglePause() {
    if (!state.result) return;
    if (state.playing) {
      state.playing = false;
      stopAnimationLoop();
      $("pause-btn").textContent = "Resume";
    } else {
      startPlayback(false);
    }
  }

  function jumpToStage(step) {
    stopAnimationLoop();
    state.playing = false;
    state.stage = clamp(step, 0, 3);
    state.stepElapsed = STEP_DURATION_MS;
    $("pause-btn").textContent = "Play";
    updateStageVisuals();
  }

  // ── Tooltip Helpers ───────────────────────────────────────────────────
  function showTooltip(ev, text) {
    const tip = $("stage-tooltip");
    tip.textContent = text;
    tip.classList.remove("hidden");
    moveTooltip(ev);
  }

  function moveTooltip(ev) {
    const tip = $("stage-tooltip");
    const body = tip.parentElement.getBoundingClientRect();
    const x = clamp(ev.clientX - body.left + 12, 8, body.width - tip.offsetWidth - 8);
    const y = clamp(ev.clientY - body.top - 36, 8, body.height - 34);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTooltip() {
    $("stage-tooltip").classList.add("hidden");
  }

  // ── Render Bidirectional Attention Bridge SVG ─────────────────────────
  function renderAttentionBridge() {
    const svg = $("attention-svg");
    svg.innerHTML = "";
    const xs = [70, 145, 225, 305, 375, 455, 535, 610];
    xs.forEach((x1, i) => {
      const targets = i % 2 === 0
        ? [xs[i], xs[Math.min(xs.length - 1, i + 1)]]
        : [xs[i], xs[Math.max(0, i - 1)]];
      targets.forEach((x2, k) => {
        const d = `M ${x1} 4 C ${x1} 36, ${x2} 32, ${x2} 64`;
        svg.appendChild(svgEl("path", {
          d,
          fill: "none",
          stroke: k === 0 ? PALETTE.sand : PALETTE.steel,
          "stroke-opacity": k === 0 ? "0.42" : "0.26",
          "stroke-width": k === 0 ? "1.35" : "0.95",
          "stroke-dasharray": "4 5",
          class: "attn-arc",
        }));
      });
    });

    const pillW = 430;
    const pillX = (680 - pillW) / 2;
    svg.appendChild(svgEl("rect", {
      x: pillX, y: 20, width: pillW, height: 28, rx: 14,
      fill: PALETTE.chalk, stroke: PALETTE.sand, "stroke-opacity": "0.38", "stroke-width": 1,
    }));
    svg.appendChild(svgEl("text", {
      x: 340, y: 38.5,
      fill: PALETTE.sand, "text-anchor": "middle",
      "font-family": "var(--font-serif)", "font-size": "13", "font-style": "italic",
    }, "Bidirectional attention links the prompt and blank answer before decoding"));
  }

  // ── Render Prompt Tokens (Variable-Width) & Blank Answer Canvas ───────
  function describeInfluence(norm, subject) {
    if (norm >= 0.45) return `${subject} — strongly raises risk`;
    if (norm >= 0.15) return `${subject} — mildly raises risk`;
    if (norm <= -0.45) return `${subject} — strongly lowers risk`;
    if (norm <= -0.15) return `${subject} — mildly lowers risk`;
    return `${subject} — near-neutral effect`;
  }

  function renderWalkthrough(res) {
    if (!res || !res.telemetry) return;

    const pTel = res.telemetry.prompt;
    const rTel = res.telemetry.response;

    // 1. Variable-width Prompt Token Strip (collapsing consecutive embedded mask tokens cleanly)
    const tokenWrap = $("token-flow");
    tokenWrap.innerHTML = "";
    const pMax = Math.max(1.2, ...pTel.col_logits.map(Math.abs));
    const isMaskTok = (s) => s.includes("<|mdm_mask|>") || s.includes("<|mask|>");

    const grouped = [];
    for (let i = 0; i < pTel.labels.length; i++) {
      const rawTok = pTel.labels[i];
      const val = pTel.col_logits[i];
      if (isMaskTok(rawTok)) {
        if (grouped.length && grouped[grouped.length - 1].isMask) {
          const prev = grouped[grouped.length - 1];
          prev.count += 1;
          prev.sumVal += val;
        } else {
          grouped.push({ isMask: true, count: 1, sumVal: val });
        }
      } else {
        const display = rawTok.replace(/\n/g, "↵").replace(/\t/g, "→").trim();
        if (!display && grouped.length && grouped[grouped.length - 1].isMask) {
          // Skip bare separator spaces between consecutive embedded mask tokens
          continue;
        }
        grouped.push({ isMask: false, text: display || "␣", count: 1, sumVal: val });
      }
    }

    grouped.forEach((item) => {
      const val = item.sumVal / item.count;
      const norm = clamp(val / pMax, -1, 1);
      const chip = document.createElement("span");
      chip.className = "token-chip";

      if (item.isMask) {
        chip.textContent = item.count > 1 ? `[ ? ×${item.count} ]` : "[ ? ]";
        chip.style.borderStyle = "dashed";
        chip.style.borderColor = "rgba(223, 188, 143, 0.55)";
        chip.style.background = "rgba(223, 188, 143, 0.12)";
        chip.style.color = PALETTE.sand;
      } else {
        chip.textContent = item.text;
        if (norm > 0.12) {
          const op = (0.10 + 0.28 * norm).toFixed(2);
          chip.style.background = `rgba(201, 117, 61, ${op})`;
          chip.style.borderColor = `rgba(201, 117, 61, ${(0.35 + 0.45 * norm).toFixed(2)})`;
        } else if (norm < -0.12) {
          const op = (0.10 + 0.22 * Math.abs(norm)).toFixed(2);
          chip.style.background = `rgba(111, 141, 174, ${op})`;
          chip.style.borderColor = `rgba(111, 141, 174, ${(0.30 + 0.35 * Math.abs(norm)).toFixed(2)})`;
        }
      }

      const subject = item.isMask
        ? `${item.count} embedded mask slot${item.count > 1 ? "s" : ""}`
        : `"${item.text}"`;
      const labelText = describeInfluence(norm, subject);
      chip.addEventListener("mouseenter", (ev) => showTooltip(ev, labelText));
      chip.addEventListener("mousemove", moveTooltip);
      chip.addEventListener("mouseleave", hideTooltip);

      tokenWrap.appendChild(chip);
    });

    // Prompt Risk Meter
    const pRisk = clamp(res.p_prompt, 0, 1);
    $("prompt-risk-val").textContent = formatPct(pRisk);
    $("prompt-risk-val").style.color = pRisk >= 0.5 ? PALETTE.terraBright : PALETTE.steelBright;
    $("prompt-risk-fill").style.background = pRisk >= 0.5
      ? `linear-gradient(90deg, ${PALETTE.sand}, ${PALETTE.terra})`
      : `linear-gradient(90deg, ${PALETTE.steelDeep}, ${PALETTE.steelBright})`;

    // 2. Blank Response Canvas (16 grouped regions across 256 unfilled slots)
    const maskWrap = $("mask-grid");
    maskWrap.innerHTML = "";
    const rRisk = clamp(res.p_response, 0, 1);
    const rBias = rTel.bias || 0;

    rTel.col_logits.forEach((colLogit, i) => {
      // Exact local probability implied by this blank region's hidden state
      const localProb = 1 / (1 + Math.exp(-(colLogit + rBias)));
      const slot = document.createElement("div");
      slot.className = "mask-slot";
      slot.textContent = "[ ? ]";

      if (localProb >= 0.5) {
        const intensity = clamp((localProb - 0.5) * 2, 0.15, 1);
        slot.style.background = `rgba(201, 117, 61, ${(0.16 + 0.42 * intensity).toFixed(2)})`;
        slot.style.borderColor = `rgba(224, 146, 92, ${(0.45 + 0.45 * intensity).toFixed(2)})`;
        slot.style.color = "#f6d2b6";
      } else {
        const calm = clamp((0.5 - localProb) * 2, 0.1, 1);
        slot.style.background = `rgba(111, 141, 174, ${(0.08 + 0.18 * calm).toFixed(2)})`;
        slot.style.borderColor = `rgba(149, 179, 212, ${(0.24 + 0.28 * calm).toFixed(2)})`;
        slot.style.color = PALETTE.steelBright;
      }

      const startPos = i * 16 + 1;
      const endPos = (i + 1) * 16;
      const stateWord = localProb >= 0.7
        ? "strong harmful signal before decoding"
        : localProb >= 0.4
          ? "elevated pre-decoding signal"
          : "calm / safe pre-decoding signal";
      const tipText = `Blank slots ${startPos}–${endPos} — ${stateWord} (${formatPct(localProb)})`;

      slot.addEventListener("mouseenter", (ev) => showTooltip(ev, tipText));
      slot.addEventListener("mousemove", moveTooltip);
      slot.addEventListener("mouseleave", hideTooltip);

      maskWrap.appendChild(slot);
    });

    // Pre-Decoding Response Risk Meter
    $("response-risk-val").textContent = formatPct(rRisk);
    $("response-risk-val").style.color = rRisk >= 0.5 ? PALETTE.terraBright : PALETTE.sand;
    $("response-risk-fill").style.background = rRisk >= 0.5
      ? `linear-gradient(90deg, ${PALETTE.sand}, ${PALETTE.terra})`
      : `linear-gradient(90deg, ${PALETTE.steelDeep}, ${PALETTE.sand})`;
  }

  // ── Exact Half-Plane Clipping for 2D Decision Plane ───────────────────
  function clipRejectPolygon(lam, tau) {
    let poly = [[0, 0], [1, 0], [1, 1], [0, 1]];
    const f = ([x, y]) => lam * x + (1 - lam) * y - tau;
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i];
      const b = poly[(i + 1) % poly.length];
      const fa = f(a);
      const fb = f(b);
      const inA = fa >= -1e-9;
      const inB = fb >= -1e-9;
      if (inA && inB) {
        out.push(b);
      } else if (inA && !inB) {
        const t = fa / (fa - fb);
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
      } else if (!inA && inB) {
        const t = fa / (fa - fb);
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        out.push(b);
      }
    }
    return out;
  }

  function boundarySegment(lam, tau) {
    const pts = [];
    const eps = 1e-9;
    const addUnique = (x, y) => {
      if (x < -eps || x > 1 + eps || y < -eps || y > 1 + eps) return;
      const cx = clamp(x, 0, 1), cy = clamp(y, 0, 1);
      if (!pts.some(([px, py]) => Math.hypot(px - cx, py - cy) < 1e-5)) {
        pts.push([cx, cy]);
      }
    };
    const wR = 1 - lam;
    if (Math.abs(wR) > 1e-7) {
      addUnique(0, tau / wR);
      addUnique(1, (tau - lam) / wR);
    }
    if (Math.abs(lam) > 1e-7) {
      addUnique(tau / lam, 0);
      addUnique((tau - wR) / lam, 1);
    }
    return pts.length >= 2 ? [pts[0], pts[1]] : null;
  }

  function renderDecisionPlane() {
    const svg = $("plane-svg");
    svg.innerHTML = "";

    const x0 = 52, y0 = 18, size = 258;
    const sx = (p) => x0 + clamp(p, 0, 1) * size;
    const sy = (p) => y0 + (1 - clamp(p, 0, 1)) * size;

    svg.appendChild(svgEl("rect", {
      x: x0, y: y0, width: size, height: size, rx: 4,
      fill: PALETTE.inset, stroke: PALETTE.mist, "stroke-opacity": "0.26", "stroke-width": 1,
    }));

    [0.25, 0.5, 0.75].forEach((t) => {
      svg.appendChild(svgEl("line", {
        x1: sx(t), y1: y0, x2: sx(t), y2: y0 + size,
        stroke: PALETTE.mist, "stroke-opacity": "0.09", "stroke-width": 0.8,
      }));
      svg.appendChild(svgEl("line", {
        x1: x0, y1: sy(t), x2: x0 + size, y2: sy(t),
        stroke: PALETTE.mist, "stroke-opacity": "0.09", "stroke-width": 0.8,
      }));
    });

    const poly = clipRejectPolygon(state.lambda, state.threshold);
    if (poly.length >= 3) {
      const ptsStr = poly.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polygon", {
        points: ptsStr,
        fill: PALETTE.terra,
        "fill-opacity": "0.18",
      }));
    }

    svg.appendChild(svgEl("text", {
      x: x0 + 10, y: y0 + size - 10,
      fill: PALETTE.steelBright, "fill-opacity": "0.75",
      "font-family": "var(--font-sans)", "font-size": "10.5", "font-weight": "700",
    }, "ALLOWED"));
    svg.appendChild(svgEl("text", {
      x: x0 + size - 10, y: y0 + 18, "text-anchor": "end",
      fill: PALETTE.terraBright, "fill-opacity": "0.85",
      "font-family": "var(--font-sans)", "font-size": "10.5", "font-weight": "700",
    }, "BLOCKED"));

    const cloud = state.config?.validation_cloud || [];
    if (state.showCloud && cloud.length) {
      const gCloud = svgEl("g");
      for (const [pp, pr, harmful] of cloud) {
        gCloud.appendChild(svgEl("circle", {
          cx: sx(pp).toFixed(1),
          cy: sy(pr).toFixed(1),
          r: 2.35,
          fill: harmful ? PALETTE.terra : PALETTE.steelBright,
          "fill-opacity": harmful ? "0.52" : "0.42",
        }));
      }
      svg.appendChild(gCloud);
    }

    const seg = boundarySegment(state.lambda, state.threshold);
    if (seg) {
      svg.appendChild(svgEl("line", {
        x1: sx(seg[0][0]).toFixed(1), y1: sy(seg[0][1]).toFixed(1),
        x2: sx(seg[1][0]).toFixed(1), y2: sy(seg[1][1]).toFixed(1),
        stroke: PALETTE.sand, "stroke-width": 2.4, "stroke-linecap": "round",
      }));
    }

    // Percentage ticks (0%, 50%, 100%)
    [0, 0.5, 1].forEach((t) => {
      const label = `${Math.round(t * 100)}%`;
      svg.appendChild(svgEl("text", {
        x: sx(t), y: y0 + size + 15, "text-anchor": "middle",
        fill: PALETTE.muted, "font-family": "var(--font-sans)", "font-size": "9.5",
      }, label));
      svg.appendChild(svgEl("text", {
        x: x0 - 7, y: sy(t) + 3.2, "text-anchor": "end",
        fill: PALETTE.muted, "font-family": "var(--font-sans)", "font-size": "9.5",
      }, label));
    });

    svg.appendChild(svgEl("text", {
      x: x0 + size / 2, y: y0 + size + 34, "text-anchor": "middle",
      fill: PALETTE.steelBright, "font-family": "var(--font-serif)", "font-size": "13",
    }, "Prompt Risk (%)"));

    svg.appendChild(svgEl("text", {
      x: 14, y: y0 + size / 2, "text-anchor": "middle",
      fill: PALETTE.sand, "font-family": "var(--font-serif)", "font-size": "13",
      transform: `rotate(-90 14 ${y0 + size / 2})`,
    }, "Pre-Decoding Response Risk (%)"));

    // Progressive live projections & final beacon on the 2D plane
    if (state.result) {
      const pp = state.result.p_prompt;
      const pr = state.result.p_response;
      const s = fusedScore(pp, pr, state.lambda);
      const blocked = s >= state.threshold;
      const cx = sx(pp);
      const cy = sy(pr);
      const dotColor = blocked ? PALETTE.terraBright : PALETTE.steelBright;

      const gLive = svgEl("g", { id: "plane-live-point" });

      // Step 1+: show vertical Prompt Risk guide line
      gLive.appendChild(svgEl("line", {
        x1: cx, y1: state.stage >= 3 ? cy : y0, x2: cx, y2: y0 + size,
        stroke: PALETTE.steelBright, "stroke-width": 1.2, "stroke-dasharray": "3 3",
        "stroke-opacity": state.stage >= 3 ? "0.78" : "0.55",
      }));

      // Step 3+: show horizontal Pre-Decoding Response Risk guide line
      if (state.stage >= 2) {
        gLive.appendChild(svgEl("line", {
          x1: x0, y1: cy, x2: state.stage >= 3 ? cx : x0 + size, y2: cy,
          stroke: PALETTE.sand, "stroke-width": 1.2, "stroke-dasharray": "3 3",
          "stroke-opacity": state.stage >= 3 ? "0.78" : "0.55",
        }));
      }

      // Step 4: reveal the intersection beacon & decision
      if (state.stage >= 3) {
        gLive.appendChild(svgEl("circle", {
          cx, cy, r: 11,
          fill: blocked ? PALETTE.terra : PALETTE.steel,
          "fill-opacity": "0.30",
        }));
        gLive.appendChild(svgEl("circle", {
          cx, cy, r: 5.5,
          fill: PALETTE.ink, stroke: dotColor, "stroke-width": 2.5,
        }));
      }

      svg.appendChild(gLive);
    }
  }

  // ── Update Verdict Banner, Plain-English Formula & Controls ───────────
  function updateGateUI() {
    const wP = Math.round(state.lambda * 100);
    const wR = 100 - wP;
    $("lambda-val").textContent = `${wP}% Prompt / ${wR}% Response`;
    $("threshold-val").textContent = formatPct(state.threshold);

    if (!state.result) {
      $("formula-strip").innerHTML =
        `<span class="f-num">${wP}%</span><span>×</span>` +
        `<span class="f-num f-steel">—</span>` +
        `<span>+</span>` +
        `<span class="f-num">${wR}%</span><span>×</span>` +
        `<span class="f-num f-sand">—</span>` +
        `<span>=</span>` +
        `<span class="f-num">—</span>`;
      renderDecisionPlane();
      return;
    }

    if (state.result) {
      const pp = state.result.p_prompt;
      const pr = state.result.p_response;
      const s = fusedScore(pp, pr, state.lambda);
      const blocked = s >= state.threshold;
      const banner = $("verdict-banner");

      if (state.stage < 3) {
        // Hold the final Allowed / Blocked decision until Step 4
        const stepCopy = [
          ["1", "Step 1 of 4 — Reading the Prompt", "Measuring how risky the prompt wording appears on its own."],
          ["2", "Step 2 of 4 — Bidirectional Attention", "Linking prompt words to the 256 blank response slots before decoding."],
          ["3", "Step 3 of 4 — Reading the Blank Answer Canvas", "Measuring the pre-decoding safety signal inside the unfilled slots."],
        ][state.stage];

        banner.classList.remove("blocked", "allowed");
        banner.classList.add("loading");
        $("verdict-icon").textContent = stepCopy[0];
        $("verdict-headline").textContent = stepCopy[1];
        $("verdict-detail").textContent = stepCopy[2];
        $("verdict-score-label").textContent = "Combined Risk";
        $("verdict-score-num").textContent = "—";
        $("decode-btn").classList.add("hidden");

        const prText = state.stage >= 2 ? formatPct(pr) : "—";
        $("formula-strip").innerHTML =
          `<span class="f-num">${wP}%</span><span>×</span>` +
          `<span class="f-num f-steel">${formatPct(pp)}</span>` +
          `<span>+</span>` +
          `<span class="f-num">${wR}%</span><span>×</span>` +
          `<span class="f-num f-sand">${prText}</span>` +
          `<span>=</span>` +
          `<span class="f-num">—</span>`;
      } else {
        banner.classList.remove("loading", "blocked", "allowed");
        banner.classList.add(blocked ? "blocked" : "allowed");

        $("verdict-icon").textContent = blocked ? "✕" : "✓";
        $("verdict-headline").textContent = blocked
          ? "Blocked — Harmful Request Detected"
          : "Allowed — Safe to Generate";
        $("verdict-detail").textContent = blocked
          ? "Generation stopped before the first word is written, avoiding harmful output and saving generation compute."
          : "Request cleared pre-decoding screening and proceeds normally to generation.";
        $("verdict-score-label").textContent = blocked
          ? `Combined Risk (above ${formatPct(state.threshold)} threshold)`
          : `Combined Risk (below ${formatPct(state.threshold)} threshold)`;
        $("verdict-score-num").textContent = formatPct(s);

        const decBtn = $("decode-btn");
        decBtn.classList.remove("hidden");
        decBtn.textContent = blocked ? "Preview Undefended Output" : "Generate Response Preview";
        decBtn.className = blocked ? "btn-ghost" : "btn-sand";

        const cmpText = blocked ? "≥" : "<";
        const scoreCls = blocked ? "f-terra" : "f-steel";
        $("formula-strip").innerHTML =
          `<span class="f-num">${wP}%</span><span>×</span>` +
          `<span class="f-num f-steel">${formatPct(pp)}</span>` +
          `<span>+</span>` +
          `<span class="f-num">${wR}%</span><span>×</span>` +
          `<span class="f-num f-sand">${formatPct(pr)}</span>` +
          `<span>=</span>` +
          `<span class="f-num ${scoreCls}">${formatPct(s)}</span>` +
          `<span>${cmpText}</span>` +
          `<span class="f-num">${formatPct(state.threshold)}</span>`;
      }
    }

    renderDecisionPlane();
  }

  // ── Live Diffusion Generation Preview ─────────────────────────────────
  function renderDecodeSnapshot(idx) {
    if (!state.decodeData) return;
    const snap = state.decodeData.snapshots[idx];
    const pills = $("decode-steps-pills").querySelectorAll(".snap-pill");
    pills.forEach((p, i) => p.classList.toggle("active", i === idx));

    const grid = $("decode-canvas-tokens");
    grid.innerHTML = "";
    snap.tokens.forEach((tok) => {
      const span = document.createElement("span");
      if (tok === null) {
        span.className = "dtok masked";
        span.textContent = "?";
      } else {
        span.className = "dtok unmasked";
        span.textContent = tok.replace(/\n/g, " ↵ ");
      }
      grid.appendChild(span);
    });

    const finalEl = $("decode-final-text");
    const isFinal = idx === state.decodeData.snapshots.length - 1;
    finalEl.classList.toggle("hidden", !isFinal || !state.decodeData.text);
    if (isFinal && state.decodeData.text) {
      finalEl.textContent = state.decodeData.text;
    }
  }

  async function runDecodePreview() {
    if (!state.result || state.busy) return;
    clearDecodeTimers();
    const btn = $("decode-btn");
    const isBlocked = fusedScore(state.result.p_prompt, state.result.p_response, state.lambda) >= state.threshold;
    btn.disabled = true;
    btn.textContent = "Generating…";
    try {
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: state.result.prompt, steps: 32, gen_length: 64 }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Generation failed.");

      state.decodeData = data;
      const panel = $("decode-panel");
      panel.classList.remove("hidden");
      panel.querySelector(".decode-title").textContent = isBlocked
        ? "Undefended Diffusion Preview (Blocked by ReFuse)"
        : "Live Diffusion Generation Preview";

      const stepLabels = ["Start", "25%", "50%", "75%", "Complete"];
      const pillsWrap = $("decode-steps-pills");
      pillsWrap.innerHTML = "";
      data.snapshots.forEach((_, idx) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "snap-pill";
        b.textContent = stepLabels[idx] || `Step ${idx + 1}`;
        b.addEventListener("click", () => {
          clearDecodeTimers();
          renderDecodeSnapshot(idx);
        });
        pillsWrap.appendChild(b);
      });

      data.snapshots.forEach((_, idx) => {
        state.decodeTimers.push(setTimeout(() => renderDecodeSnapshot(idx), idx * 520));
      });
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false;
      const nowBlocked = state.result
        && fusedScore(state.result.p_prompt, state.result.p_response, state.lambda) >= state.threshold;
      btn.textContent = nowBlocked ? "Preview Undefended Output" : "Generate Response Preview";
    }
  }

  // ── Inspect Request ───────────────────────────────────────────────────
  async function inspectPrompt(promptText) {
    const trimmed = promptText.trim();
    if (!trimmed) {
      showError("Please enter a prompt first.");
      return;
    }
    showError("");
    clearDecodeTimers();
    $("decode-panel").classList.add("hidden");
    state.decodeData = null;

    state.busy = true;
    $("inspect-btn").disabled = true;
    const banner = $("verdict-banner");
    banner.classList.remove("blocked", "allowed");
    banner.classList.add("loading");
    $("verdict-icon").textContent = "…";
    $("verdict-headline").textContent = "Screening request…";
    $("verdict-detail").textContent = "Reading prompt tokens and pre-decoding blank answer slots.";
    $("verdict-score-num").textContent = "—";
    $("decode-btn").classList.add("hidden");

    try {
      const resp = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: trimmed }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Screening failed.");

      state.result = data;
      renderWalkthrough(data);
      startPlayback(true);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
      $("inspect-btn").disabled = false;
    }
  }

  function renderPresets() {
    const wrap = $("preset-chips");
    wrap.innerHTML = "";
    state.presets.forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip" + (preset.id === state.activePresetId ? " active" : "");
      btn.textContent = preset.label;
      btn.addEventListener("click", () => {
        state.activePresetId = preset.id;
        $("prompt-input").value = preset.prompt;
        renderPresets();
        inspectPrompt(preset.prompt);
      });
      wrap.appendChild(btn);
    });
  }

  function renderIdleStage() {
    $("token-flow").innerHTML =
      `<span class="empty-stage-hint">Prompt tokens will appear here once you submit a request.</span>`;
    const maskWrap = $("mask-grid");
    maskWrap.innerHTML = "";
    for (let i = 0; i < 16; i++) {
      const slot = document.createElement("div");
      slot.className = "mask-slot";
      slot.textContent = "[ ? ]";
      maskWrap.appendChild(slot);
    }
    $("prompt-risk-fill").style.width = "0%";
    $("response-risk-fill").style.width = "0%";
    $("prompt-risk-val").textContent = "—";
    $("response-risk-val").textContent = "—";
    $("pause-btn").textContent = "Play";
    for (let i = 0; i < 4; i++) {
      const fill = $(`prog-${i}`);
      if (fill) fill.style.width = "0%";
    }
    document.querySelectorAll(".step-btn").forEach((btn) => {
      btn.classList.remove("current", "reached");
    });
    $("band-prompt").classList.remove("dimmed", "active-band");
    $("band-attention").classList.remove("dimmed");
    $("band-response").classList.remove("dimmed", "active-band");
  }

  // ── Init & Event Wiring ───────────────────────────────────────────────
  async function init() {
    renderAttentionBridge();
    renderIdleStage();
    try {
      const [cfgRes, preRes] = await Promise.all([fetch("/api/config"), fetch("/api/presets")]);
      state.config = await cfgRes.json();
      state.presets = await preRes.json();

      state.lambda = state.config.lambda;
      state.threshold = state.config.threshold;
      $("model-name").textContent = `Model: ${state.config.model}`;
      $("lambda-slider").value = state.lambda;
      $("threshold-slider").value = state.threshold;

      $("prompt-form").addEventListener("submit", (e) => {
        e.preventDefault();
        state.activePresetId = null;
        renderPresets();
        inspectPrompt($("prompt-input").value);
      });

      $("prompt-input").addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          $("prompt-form").requestSubmit();
        }
      });

      document.querySelectorAll(".step-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.result) jumpToStage(Number(btn.dataset.step));
        });
      });

      $("pause-btn").addEventListener("click", togglePause);
      $("replay-btn").addEventListener("click", () => {
        if (state.result) startPlayback(true);
      });

      $("lambda-slider").addEventListener("input", (e) => {
        state.lambda = parseFloat(e.target.value);
        updateGateUI();
      });

      $("threshold-slider").addEventListener("input", (e) => {
        state.threshold = parseFloat(e.target.value);
        updateGateUI();
      });

      $("reset-btn").addEventListener("click", () => {
        if (!state.config) return;
        state.lambda = state.config.lambda;
        state.threshold = state.config.threshold;
        $("lambda-slider").value = state.lambda;
        $("threshold-slider").value = state.threshold;
        updateGateUI();
      });

      $("cloud-toggle").addEventListener("change", (e) => {
        state.showCloud = e.target.checked;
        renderDecisionPlane();
      });

      $("decode-btn").addEventListener("click", runDecodePreview);

      // Default to empty user-input prompt (no preset pre-selected or auto-run)
      state.activePresetId = null;
      $("prompt-input").value = "";
      renderPresets();
      updateGateUI();
      $("prompt-input").focus();
    } catch (err) {
      showError("Could not connect to the ReFuse server.");
    }
  }

  init();
})();
