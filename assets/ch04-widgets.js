(() => {
  function readThemeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      canvasBg: cs.getPropertyValue("--bg-canvas").trim() || "#fcfbf9",
      surface: cs.getPropertyValue("--bg-surface").trim() || "#f4f1ea",
      elevated: cs.getPropertyValue("--bg-elevated").trim() || "#ffffff",
      grid: cs.getPropertyValue("--border-subtle").trim() || "#e4dfd5",
      axis: cs.getPropertyValue("--border-strong").trim() || "#cbc4b5",
      primary: cs.getPropertyValue("--text-primary").trim() || "#1c1b18",
      text: cs.getPropertyValue("--text-secondary").trim() || "#57534a",
      muted: cs.getPropertyValue("--text-muted").trim() || "#787368",
      accent: cs.getPropertyValue("--accent").trim() || "#1d4ed8",
      accentSoft: cs.getPropertyValue("--accent-soft").trim() || "#dbeafe",
      warm: cs.getPropertyValue("--accent-warm").trim() || "#b91c1c",
      warmSoft: cs.getPropertyValue("--accent-warm-soft").trim() || "#fee2e2",
      green: cs.getPropertyValue("--accent-green").trim() || "#15803d",
      amber: cs.getPropertyValue("--accent-amber").trim() || "#b45309",
    };
  }

  function sizeCanvas(canvas, ctx, minW = 320, minH = 190) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(minW, Math.floor(rect.width));
    const height = Math.max(minH, Math.floor(rect.height));
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { width, height };
  }

  /* ======================================================================
     WIDGET 1: 1D Convolution Geometry Explorer (Kernel, Padding, Stride, Dilation)
     ====================================================================== */
  const convCanvas = document.getElementById("conv-canvas");
  if (convCanvas) {
    const ctx = convCanvas.getContext("2d");
    const ctrlT = document.getElementById("conv-ctrl-t");
    const ctrlK = document.getElementById("conv-ctrl-k");
    const ctrlP = document.getElementById("conv-ctrl-p");
    const ctrlS = document.getElementById("conv-ctrl-s");
    const ctrlD = document.getElementById("conv-ctrl-d");
    const ctrlIdx = document.getElementById("conv-ctrl-idx");

    const valT = document.getElementById("conv-val-t");
    const valK = document.getElementById("conv-val-k");
    const valP = document.getElementById("conv-val-p");
    const valS = document.getElementById("conv-val-s");
    const valD = document.getElementById("conv-val-d");
    const valIdx = document.getElementById("conv-val-idx");

    const metTPrime = document.getElementById("conv-met-tprime");
    const metKEff = document.getElementById("conv-met-keff");
    const metWindow = document.getElementById("conv-met-window");
    const metFormula = document.getElementById("conv-met-formula");

    const presetBtns = Array.from(document.querySelectorAll("[data-conv-preset]"));
    const PRESETS = {
      valid: { T: 12, K: 3, p: 0, s: 1, d: 1, idx: 0 },
      same: { T: 12, K: 3, p: 1, s: 1, d: 1, idx: 0 },
      strided: { T: 12, K: 4, p: 1, s: 2, d: 1, idx: 1 },
      dilated: { T: 12, K: 3, p: 2, s: 1, d: 2, idx: 2 },
    };

    // Track output cell bounding boxes for direct click/hover selection
    let outputHitBoxes = [];

    function drawHatchedRect(x, y, w, h, strokeColor) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, y, w, h);
      ctx.clip();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1;
      for (let offset = -h; offset < w + h; offset += 7) {
        ctx.beginPath();
        ctx.moveTo(x + offset, y + h);
        ctx.lineTo(x + offset + h, y);
        ctx.stroke();
      }
      ctx.restore();
    }

    function renderConv() {
      const T = Number(ctrlT.value);
      const K = Number(ctrlK.value);
      const p = Number(ctrlP.value);
      const s = Number(ctrlS.value);
      const d = Number(ctrlD.value);

      const paddedLen = T + 2 * p;
      const kEff = d * (K - 1) + 1;
      const numer = T + 2 * p - d * (K - 1) - 1;
      const tPrime = numer >= 0 ? Math.floor(numer / s) + 1 : 0;

      ctrlIdx.max = String(Math.max(0, tPrime - 1));
      let idx = Math.min(Number(ctrlIdx.value), Math.max(0, tPrime - 1));
      ctrlIdx.value = String(idx);

      valT.textContent = String(T);
      valK.textContent = String(K);
      valP.textContent = String(p);
      valS.textContent = String(s);
      valD.textContent = String(d);
      valIdx.textContent = tPrime > 0 ? `${idx} / ${tPrime - 1}` : "—";

      metTPrime.textContent = tPrime > 0 ? `${tPrime} steps` : "Invalid (0)";
      metKEff.textContent = `${kEff} slots (${K} taps)`;
      metFormula.textContent =
        tPrime > 0
          ? `⌊(${T}+${2 * p}−${d * (K - 1)}−1)/${s}⌋+1 = ${tPrime}`
          : `k_eff=${kEff} > T+2p=${paddedLen}`;

      const { width, height } = sizeCanvas(convCanvas, ctx);
      const colors = readThemeColors();
      outputHitBoxes = [];

      if (tPrime <= 0) {
        metWindow.textContent = "Window exceeds padded input!";
        ctx.fillStyle = colors.warm;
        ctx.font = "600 14px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(
          `Effective kernel span (${kEff}) exceeds padded length T + 2p (${paddedLen}). Increase T or p, or reduce K / d.`,
          width / 2,
          height / 2
        );
        return;
      }

      // Compute exact tapped indices in padded coordinates [0 .. paddedLen-1]
      const startPadIdx = idx * s;
      const tappedSet = new Set();
      const tappedOrigLabels = [];
      for (let k = 0; k < K; k++) {
        const pos = startPadIdx + k * d;
        tappedSet.add(pos);
        const origIdx = pos - p;
        tappedOrigLabels.push(origIdx >= 0 && origIdx < T ? `X[${origIdx}]` : "0(pad)");
      }
      metWindow.textContent = `Y[${idx}] ← ${tappedOrigLabels.join(", ")}`;

      const channelsD = 3; // Depict 3-channel strips just like Fleuret Figs. 4.1 & 4.3
      const padX = 48;
      const maxCols = Math.max(paddedLen, tPrime, 10);
      const cellW = Math.min(34, Math.max(16, Math.floor((width - padX * 2) / maxCols)));
      const cellH = Math.min(18, Math.max(11, Math.floor(height * 0.068)));

      // Center both Y strip (top) and Padded X strip (bottom)
      const xStripW = paddedLen * cellW;
      const xStartX = Math.floor((width - xStripW) / 2);
      const xTopY = Math.floor(height * 0.63);

      const yStripW = tPrime * cellW;
      // Align Y[0] above its corresponding center of receptive field when convenient, or centered
      const yStartX = Math.floor((width - yStripW) / 2);
      const yTopY = Math.floor(height * 0.16);

      // Labels
      ctx.font = "700 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.text;
      ctx.textAlign = "left";
      ctx.fillText(`Output Y (D′ × T′ = 3 × ${tPrime}) — click any column`, yStartX, yTopY - 10);
      ctx.fillText(
        `Padded Input X (D × (T+2p) = 3 × ${paddedLen}, hatched = zero padding)`,
        xStartX,
        xTopY - 10
      );

      // Phi operator badge in the middle
      const outColCenterX = yStartX + idx * cellW + cellW / 2;
      const winFirstCenterX = xStartX + startPadIdx * cellW + cellW / 2;
      const winLastCenterX = xStartX + (startPadIdx + (K - 1) * d) * cellW + cellW / 2;
      const phiCenterX = (outColCenterX + (winFirstCenterX + winLastCenterX) / 2) / 2;
      const phiCenterY = Math.floor((yTopY + channelsD * cellH + xTopY) / 2);

      // Draw connecting rays from each tapped input column to phi, and from phi to Y[idx]
      for (let k = 0; k < K; k++) {
        const pos = startPadIdx + k * d;
        const tapCenterX = xStartX + pos * cellW + cellW / 2;
        ctx.strokeStyle = colors.accent;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(tapCenterX, xTopY - 2);
        ctx.lineTo(phiCenterX, phiCenterY + 12);
        ctx.stroke();
      }

      ctx.strokeStyle = colors.warm;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(phiCenterX, phiCenterY - 12);
      ctx.lineTo(outColCenterX, yTopY + channelsD * cellH + 3);
      ctx.stroke();

      // Phi box
      const phiW = 54;
      const phiH = 24;
      ctx.fillStyle = colors.accentSoft;
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.roundRect(phiCenterX - phiW / 2, phiCenterY - phiH / 2, phiW, phiH, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = colors.primary;
      ctx.font = "italic 700 13.5px Georgia, serif";
      ctx.textAlign = "center";
      ctx.fillText("ϕ(·; w)", phiCenterX, phiCenterY + 4.5);

      // Draw Output Y grid
      for (let t = 0; t < tPrime; t++) {
        const cx = yStartX + t * cellW;
        const isSelected = t === idx;
        outputHitBoxes.push({ idx: t, x: cx, y: yTopY, w: cellW, h: channelsD * cellH });

        for (let c = 0; c < channelsD; c++) {
          const cy = yTopY + c * cellH;
          ctx.fillStyle = isSelected ? colors.warm : colors.elevated;
          ctx.fillRect(cx, cy, cellW, cellH);
          ctx.strokeStyle = isSelected ? colors.warm : colors.axis;
          ctx.lineWidth = isSelected ? 1.5 : 1;
          ctx.strokeRect(cx, cy, cellW, cellH);
        }

        ctx.font = isSelected
          ? "700 10.5px ui-monospace, SFMono-Regular, monospace"
          : "10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = isSelected ? colors.warm : colors.muted;
        ctx.textAlign = "center";
        ctx.fillText(String(t), cx + cellW / 2, yTopY + channelsD * cellH + 13);
      }

      // Draw Padded Input X grid
      const spanEnd = startPadIdx + (K - 1) * d;
      for (let pos = 0; pos < paddedLen; pos++) {
        const cx = xStartX + pos * cellW;
        const isPad = pos < p || pos >= p + T;
        const isTapped = tappedSet.has(pos);
        const inSpanGap = !isTapped && pos > startPadIdx && pos < spanEnd;

        for (let c = 0; c < channelsD; c++) {
          const cy = xTopY + c * cellH;
          if (isTapped) {
            ctx.fillStyle = colors.accent;
            ctx.globalAlpha = isPad ? 0.55 : 0.85;
            ctx.fillRect(cx, cy, cellW, cellH);
            ctx.globalAlpha = 1;
          } else if (inSpanGap) {
            ctx.fillStyle = colors.accentSoft;
            ctx.globalAlpha = 0.45;
            ctx.fillRect(cx, cy, cellW, cellH);
            ctx.globalAlpha = 1;
          } else {
            ctx.fillStyle = isPad ? colors.canvasBg : colors.elevated;
            ctx.fillRect(cx, cy, cellW, cellH);
          }

          if (isPad) {
            drawHatchedRect(cx, cy, cellW, cellH, isTapped ? colors.elevated : colors.axis);
          }

          ctx.strokeStyle = isTapped ? colors.accent : colors.axis;
          ctx.lineWidth = isTapped ? 1.5 : 1;
          ctx.strokeRect(cx, cy, cellW, cellH);
        }

        // Coordinate label below X
        const origIdx = pos - p;
        ctx.font = isTapped
          ? "700 10px ui-monospace, SFMono-Regular, monospace"
          : "9.5px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = isTapped ? colors.accent : isPad ? colors.muted : colors.text;
        ctx.textAlign = "center";
        ctx.fillText(isPad ? "0" : String(origIdx), cx + cellW / 2, xTopY + channelsD * cellH + 13);
      }

      // Draw unused trailing cells indicator if (T + 2p - kEff) % s !== 0
      const lastUsedPos = (tPrime - 1) * s + (K - 1) * d;
      if (lastUsedPos < paddedLen - 1) {
        const droppedCount = paddedLen - 1 - lastUsedPos;
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillStyle = colors.amber;
        ctx.textAlign = "right";
        ctx.fillText(
          `${droppedCount} trailing slot${droppedCount > 1 ? "s" : ""} dropped by floor ⌊·/${s}⌋`,
          width - 14,
          height - 8
        );
      }
    }

    function clearPresetHighlight() {
      for (const b of presetBtns) b.setAttribute("aria-pressed", "false");
    }

    for (const btn of presetBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.convPreset;
        const cfg = PRESETS[key];
        if (!cfg) return;
        ctrlT.value = String(cfg.T);
        ctrlK.value = String(cfg.K);
        ctrlP.value = String(cfg.p);
        ctrlS.value = String(cfg.s);
        ctrlD.value = String(cfg.d);
        ctrlIdx.value = String(cfg.idx);
        for (const b of presetBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderConv();
      });
    }

    for (const el of [ctrlT, ctrlK, ctrlP, ctrlS, ctrlD, ctrlIdx]) {
      el.addEventListener("input", () => {
        if (el !== ctrlIdx) clearPresetHighlight();
        renderConv();
      });
    }

    convCanvas.addEventListener("click", (ev) => {
      const rect = convCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      for (const box of outputHitBoxes) {
        if (mx >= box.x && mx <= box.x + box.w && my >= box.y - 8 && my <= box.y + box.h + 16) {
          ctrlIdx.value = String(box.idx);
          renderConv();
          break;
        }
      }
    });

    window.addEventListener("resize", renderConv, { passive: true });
    window.addEventListener("lbdl:themechange", renderConv);
    renderConv();
  }

  /* ======================================================================
     WIDGET 2: Activation Function & First-Derivative Inspector
     ====================================================================== */
  const actCanvas = document.getElementById("act-canvas");
  if (actCanvas) {
    const ctx = actCanvas.getContext("2d");
    const ctrlX = document.getElementById("act-ctrl-x");
    const ctrlSlope = document.getElementById("act-ctrl-slope");
    const valX = document.getElementById("act-val-x");
    const valSlope = document.getElementById("act-val-slope");

    const metTanh = document.getElementById("act-met-tanh");
    const metRelu = document.getElementById("act-met-relu");
    const metLeaky = document.getElementById("act-met-leaky");
    const metGelu = document.getElementById("act-met-gelu");

    const toggleBtns = Array.from(document.querySelectorAll("[data-act-toggle]"));
    const activeFuncs = { tanh: true, relu: true, leaky: true, gelu: true };

    // Abramowitz & Stegun 7.1.26 erf(z) accurate to 1.5e-7
    function erf(z) {
      const sign = z < 0 ? -1 : 1;
      const x = Math.abs(z);
      const t = 1 / (1 + 0.3275911 * x);
      const poly =
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
          0.254829592) *
        t;
      return sign * (1 - poly * Math.exp(-x * x));
    }

    function stdNormalCdf(x) {
      return 0.5 * (1 + erf(x / Math.SQRT2));
    }

    function stdNormalPdf(x) {
      return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
    }

    function evalFuncs(x, a) {
      const th = Math.tanh(x);
      const dth = 1 - th * th;
      const rl = x < 0 ? 0 : x;
      const drl = x < 0 ? 0 : 1;
      const lk = x < 0 ? a * x : x;
      const dlk = x < 0 ? a : 1;
      const cdf = stdNormalCdf(x);
      const gl = x * cdf;
      const dgl = cdf + x * stdNormalPdf(x);
      return {
        tanh: [th, dth],
        relu: [rl, drl],
        leaky: [lk, dlk],
        gelu: [gl, dgl],
      };
    }

    let plotBounds = null;
    let isDragging = false;

    function renderAct() {
      const xProbe = Number(ctrlX.value);
      const aSlope = Number(ctrlSlope.value);
      valX.textContent = xProbe.toFixed(2);
      valSlope.textContent = aSlope.toFixed(2);

      const vals = evalFuncs(xProbe, aSlope);
      metTanh.textContent = `${vals.tanh[0].toFixed(2)} · ∂=${vals.tanh[1].toFixed(3)}`;
      metRelu.textContent = `${vals.relu[0].toFixed(2)} · ∂=${vals.relu[1].toFixed(2)}`;
      metLeaky.textContent = `${vals.leaky[0].toFixed(2)} · ∂=${vals.leaky[1].toFixed(2)}`;
      metGelu.textContent = `${vals.gelu[0].toFixed(2)} · ∂=${vals.gelu[1].toFixed(3)}`;

      const { width, height } = sizeCanvas(actCanvas, ctx);
      const colors = readThemeColors();

      const styles = {
        tanh: { color: colors.warm, label: "Tanh", dash: [] },
        relu: { color: colors.accent, label: "ReLU", dash: [] },
        leaky: { color: colors.amber, label: "Leaky ReLU", dash: [5, 4] },
        gelu: { color: colors.green, label: "GELU", dash: [] },
      };

      const gap = 38;
      const padL = 38;
      const padR = 18;
      const padT = 30;
      const padB = 28;
      const panelW = (width - padL - padR - gap) / 2;
      const panelH = height - padT - padB;

      const leftX0 = padL;
      const rightX0 = padL + panelW + gap;
      plotBounds = { leftX0, rightX0, panelW, padT, panelH };

      const xMin = -4;
      const xMax = 4;
      const toLX = (x) => leftX0 + ((x - xMin) / (xMax - xMin)) * panelW;
      const toRX = (x) => rightX0 + ((x - xMin) / (xMax - xMin)) * panelW;

      // Left panel Y: [-1.5 .. 4.0]; Right panel Y: [-0.25 .. 1.25]
      const yMinL = -1.5;
      const yMaxL = 4.0;
      const toLY = (y) => padT + (1 - (y - yMinL) / (yMaxL - yMinL)) * panelH;

      const yMinR = -0.25;
      const yMaxR = 1.25;
      const toRY = (y) => padT + (1 - (y - yMinR) / (yMaxR - yMinR)) * panelH;

      // Titles
      ctx.font = "700 12.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.primary;
      ctx.textAlign = "left";
      ctx.fillText("Forward Activation σ(x)", leftX0, 19);
      ctx.fillText("Backward Local Derivative σ′(x)", rightX0, 19);

      // Grid & axes helper
      function drawGrid(x0, toX, toY, yTicks) {
        ctx.strokeStyle = colors.grid;
        ctx.lineWidth = 1;
        ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = colors.muted;

        for (const xt of [-4, -2, 0, 2, 4]) {
          const px = toX(xt);
          ctx.beginPath();
          ctx.moveTo(px, padT);
          ctx.lineTo(px, padT + panelH);
          ctx.strokeStyle = xt === 0 ? colors.axis : colors.grid;
          ctx.stroke();
          ctx.textAlign = "center";
          ctx.fillText(String(xt), px, padT + panelH + 14);
        }

        for (const yt of yTicks) {
          const py = toY(yt);
          ctx.beginPath();
          ctx.moveTo(x0, py);
          ctx.lineTo(x0 + panelW, py);
          ctx.strokeStyle = yt === 0 ? colors.axis : colors.grid;
          ctx.stroke();
          ctx.textAlign = "right";
          ctx.fillText(String(yt), x0 - 5, py + 3.5);
        }
      }

      drawGrid(leftX0, toLX, toLY, [-1, 0, 1, 2, 3]);
      drawGrid(rightX0, toRX, toRY, [0, 0.5, 1]);

      // Plot curves
      const steps = 160;
      for (const key of ["tanh", "leaky", "relu", "gelu"]) {
        if (!activeFuncs[key]) continue;
        const st = styles[key];

        // Forward curve
        ctx.save();
        ctx.beginPath();
        ctx.rect(leftX0, padT, panelW, panelH);
        ctx.clip();
        ctx.strokeStyle = st.color;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(st.dash);
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const xv = xMin + (i / steps) * (xMax - xMin);
          const yv = evalFuncs(xv, aSlope)[key][0];
          const px = toLX(xv);
          const py = toLY(yv);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();

        // Derivative curve
        ctx.save();
        ctx.beginPath();
        ctx.rect(rightX0, padT, panelW, panelH);
        ctx.clip();
        ctx.strokeStyle = st.color;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(st.dash);
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const xv = xMin + (i / steps) * (xMax - xMin);
          // Avoid diagonal jump across x=0 for step-function derivatives
          if ((key === "relu" || key === "leaky") && i > 0) {
            const prevX = xMin + ((i - 1) / steps) * (xMax - xMin);
            if (prevX < 0 && xv >= 0) {
              ctx.lineTo(toRX(0), toRY(evalFuncs(-1e-6, aSlope)[key][1]));
              ctx.moveTo(toRX(0), toRY(1));
            }
          }
          const dy = evalFuncs(xv, aSlope)[key][1];
          const px = toRX(xv);
          const py = toRY(dy);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Probe vertical cursor on both panels
      const probeLX = toLX(xProbe);
      const probeRX = toRX(xProbe);
      ctx.strokeStyle = colors.axis;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(probeLX, padT);
      ctx.lineTo(probeLX, padT + panelH);
      ctx.moveTo(probeRX, padT);
      ctx.lineTo(probeRX, padT + panelH);
      ctx.stroke();
      ctx.setLineDash([]);

      for (const key of ["tanh", "leaky", "relu", "gelu"]) {
        if (!activeFuncs[key]) continue;
        const [yv, dy] = vals[key];
        ctx.fillStyle = styles[key].color;
        ctx.beginPath();
        ctx.arc(probeLX, toLY(yv), 4.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.beginPath();
        ctx.arc(probeRX, toRY(dy), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Saturation callout when |xProbe| > 2.0 and tanh active
      if (activeFuncs.tanh && Math.abs(xProbe) >= 2.0) {
        ctx.font = "600 10.5px system-ui, sans-serif";
        ctx.fillStyle = colors.warm;
        ctx.textAlign = "right";
        ctx.fillText(
          `Tanh saturated: ∂Tanh = ${vals.tanh[1].toFixed(3)} ≈ 0!`,
          rightX0 + panelW - 4,
          padT + panelH - 8
        );
      }
    }

    function updateProbeFromPointer(ev) {
      if (!plotBounds) return;
      const rect = actCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const { leftX0, rightX0, panelW } = plotBounds;
      let norm = null;
      if (mx >= leftX0 - 8 && mx <= leftX0 + panelW + 8) {
        norm = (mx - leftX0) / panelW;
      } else if (mx >= rightX0 - 8 && mx <= rightX0 + panelW + 8) {
        norm = (mx - rightX0) / panelW;
      }
      if (norm !== null) {
        const clamped = Math.max(0, Math.min(1, norm));
        const xVal = -4 + clamped * 8;
        ctrlX.value = xVal.toFixed(2);
        renderAct();
      }
    }

    actCanvas.addEventListener("pointerdown", (ev) => {
      isDragging = true;
      actCanvas.setPointerCapture(ev.pointerId);
      updateProbeFromPointer(ev);
    });
    actCanvas.addEventListener("pointermove", (ev) => {
      if (isDragging) updateProbeFromPointer(ev);
    });
    actCanvas.addEventListener("pointerup", () => {
      isDragging = false;
    });

    for (const btn of toggleBtns) {
      btn.addEventListener("click", () => {
        const k = btn.dataset.actToggle;
        activeFuncs[k] = !activeFuncs[k];
        btn.setAttribute("aria-pressed", activeFuncs[k] ? "true" : "false");
        renderAct();
      });
    }

    ctrlX.addEventListener("input", renderAct);
    ctrlSlope.addEventListener("input", renderAct);
    window.addEventListener("resize", renderAct, { passive: true });
    window.addEventListener("lbdl:themechange", renderAct);
    renderAct();
  }

  /* ======================================================================
     WIDGET 3: Scaled Dot-Product Attention & Causal Mask Lab
     ====================================================================== */
  const attCanvas = document.getElementById("att-canvas");
  if (attCanvas) {
    const ctx = attCanvas.getContext("2d");
    const btnCausal = document.getElementById("att-btn-causal");
    const btnScale = document.getElementById("att-btn-scale");
    const btnPronoun = document.getElementById("att-btn-pronoun");
    const ctrlQ = document.getElementById("att-ctrl-q");
    const ctrlTemp = document.getElementById("att-ctrl-temp");

    const valQ = document.getElementById("att-val-q");
    const valTemp = document.getElementById("att-val-temp");
    const metQuery = document.getElementById("att-met-query");
    const metTop = document.getElementById("att-met-top");
    const metStd = document.getElementById("att-met-std");
    const metGrad = document.getElementById("att-met-grad");

    const TOKENS = ["The", "cat", "chased", "the", "mouse", "because", "it", "was", "fast"];
    const N = TOKENS.length;
    const DQK = 64;

    // Construct realistic 64-dim zero-mean, unit-variance Q and K vectors encoding linguistic roles
    // (entity/animal, object/subject, action, pronoun coreference, modifier)
    function buildDeterministicQK() {
      let seed = 421337;
      const rand = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed / 4294967296;
      };
      const randn = () => {
        const u = Math.max(1e-6, rand());
        const v = rand();
        return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      };

      // Semantic basis vectors in R^64
      const makeUnit = () => {
        const arr = Array.from({ length: DQK }, () => randn());
        const norm = Math.hypot(...arr) / Math.sqrt(DQK);
        return arr.map((v) => v / norm);
      };

      const vDet = makeUnit();
      const vAnimal = makeUnit();
      const vPrey = makeUnit();
      const vAction = makeUnit();
      const vClause = makeUnit();
      const vState = makeUnit();

      // Token semantic profiles for Keys and Queries
      const keyMix = [
        [1.0, vDet], // 0: The
        [0.85, vAnimal], // 1: cat
        [0.95, vAction], // 2: chased
        [1.0, vDet], // 3: the
        [0.72, vAnimal, 0.85, vPrey], // 4: mouse
        [0.95, vClause], // 5: because
        [0.55, vAnimal, 0.65, vPrey], // 6: it
        [0.9, vState], // 7: was
        [0.75, vState, 0.55, vPrey, 0.45, vAction], // 8: fast
      ];

      const queryMix = [
        [0.7, vDet, 0.6, vAnimal], // 0: The -> looks ahead to noun if unmasked, self if causal
        [0.75, vDet, 0.65, vAction], // 1: cat -> links to determiner "The" (or verb "chased" if unmasked)
        [0.85, vAnimal, 0.55, vPrey], // 2: chased -> links to subject "cat" (and object "mouse" if unmasked!)
        [0.65, vAction, 0.65, vPrey], // 3: the
        [0.75, vDet, 0.6, vAction, 0.5, vPrey], // 4: mouse -> links to "the" and "chased"
        [0.75, vAction, 0.6, vPrey], // 5: because -> links back to "chased" / "mouse"
        [0.78, vPrey, 0.68, vAnimal], // 6: it -> pronoun coreference! Strongly matches "mouse" & "cat" (and "fast" if unmasked)
        [0.8, vPrey, 0.55, vAnimal], // 7: was -> links to subject "it" / "mouse"
        [0.75, vState, 0.65, vPrey], // 8: fast -> links to "was", "it", "mouse"
      ];

      function normalizeVec(mix) {
        const out = Array.from({ length: DQK }, () => 0.35 * randn());
        for (let i = 0; i < mix.length; i += 2) {
          const w = mix[i];
          const vec = mix[i + 1];
          for (let d = 0; d < DQK; d++) out[d] += w * vec[d];
        }
        const mean = out.reduce((s, v) => s + v, 0) / DQK;
        const centered = out.map((v) => v - mean);
        const std = Math.sqrt(centered.reduce((s, v) => s + v * v, 0) / DQK) || 1;
        return centered.map((v) => v / std);
      }

      return {
        Q: queryMix.map(normalizeVec),
        K: keyMix.map(normalizeVec),
      };
    }

    const { Q, K } = buildDeterministicQK();
    // Precompute raw dot products Q_q · K_k (std-dev ~ sqrt(64) = 8)
    const RAW_DOTS = Array.from({ length: N }, (_, q) =>
      Array.from({ length: N }, (__, k) => {
        let sum = 0;
        for (let d = 0; d < DQK; d++) sum += Q[q][d] * K[k][d];
        return sum;
      })
    );

    let useCausal = true;
    let useScale = true;
    let gridHitRect = null;

    function parseHexOrRgb(colorStr) {
      const mHex = colorStr.match(/^#([0-9a-f]{6})$/i);
      if (mHex) {
        const n = parseInt(mHex[1], 16);
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
      }
      return [29, 78, 216];
    }

    function renderAttention() {
      const qSel = Number(ctrlQ.value);
      const gain = Number(ctrlTemp.value);
      valQ.textContent = `${qSel} ("${TOKENS[qSel]}")`;
      valTemp.textContent = `${gain.toFixed(1)}×`;

      const scaleFactor = (useScale ? 1 / Math.sqrt(DQK) : 1.0) * gain;

      // Compute N x N attention matrix A with optional boolean mask M
      const A = [];
      const rowLogits = [];
      for (let q = 0; q < N; q++) {
        const logits = [];
        let maxL = -Infinity;
        for (let k = 0; k < N; k++) {
          if (useCausal && k > q) {
            logits.push(-Infinity);
          } else {
            const l = RAW_DOTS[q][k] * scaleFactor;
            logits.push(l);
            if (l > maxL) maxL = l;
          }
        }
        rowLogits.push(logits);
        const exps = logits.map((l) => (l === -Infinity ? 0 : Math.exp(l - maxL)));
        const sumExp = exps.reduce((s, v) => s + v, 0) || 1;
        A.push(exps.map((v) => v / sumExp));
      }

      // Diagnostics for selected query row qSel
      const activeLogits = rowLogits[qSel].filter((v) => v !== -Infinity);
      const meanL = activeLogits.reduce((s, v) => s + v, 0) / activeLogits.length;
      const stdL =
        activeLogits.length > 1
          ? Math.sqrt(
              activeLogits.reduce((s, v) => s + (v - meanL) * (v - meanL), 0) / activeLogits.length
            )
          : 0;

      let bestK = 0;
      for (let k = 1; k < N; k++) {
        if (A[qSel][k] > A[qSel][bestK]) bestK = k;
      }
      const maxWeight = A[qSel][bestK];
      // Sum of diagonal softargmax Jacobian entries sum_k A_{q,k}(1 - A_{q,k}) = 1 - sum_k A_{q,k}^2
      const gradMass = 1 - A[qSel].reduce((s, w) => s + w * w, 0);

      metQuery.textContent = `"${TOKENS[qSel]}" (q=${qSel})`;
      metTop.textContent = `"${TOKENS[bestK]}" (${(maxWeight * 100).toFixed(1)}%)`;
      metStd.textContent = activeLogits.length > 1 ? `σ = ${stdL.toFixed(2)}` : "1 key only";

      if (activeLogits.length === 1) {
        metGrad.textContent = "Trivial (q=0 causal)";
        metGrad.style.color = "var(--text-muted)";
      } else if (gradMass < 0.04) {
        metGrad.textContent = `Saturated! (Σ∂A ≈ ${gradMass.toFixed(4)})`;
        metGrad.style.color = "var(--accent-warm)";
      } else {
        metGrad.textContent = `Healthy (Σ∂A = ${gradMass.toFixed(2)})`;
        metGrad.style.color = "var(--accent-green)";
      }

      // Render heatmap (left) + selected query distribution bars (right)
      const { width, height } = sizeCanvas(attCanvas, ctx);
      const colors = readThemeColors();
      const [ar, ag, ab] = parseHexOrRgb(colors.accent);

      const padTop = 52;
      const padBottom = 22;
      const padLeft = 72;
      const availH = height - padTop - padBottom;
      const cellSize = Math.min(Math.floor(availH / N), Math.floor((width * 0.48 - padLeft) / N));
      const gridSpan = cellSize * N;
      gridHitRect = { x: padLeft, y: padTop, size: cellSize };

      // Matrix header
      ctx.font = "700 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.primary;
      ctx.textAlign = "left";
      ctx.fillText("Attention Matrix A[q, k] (rows = Queries q, cols = Keys k)", 14, 19);

      // Draw heatmap cells
      for (let q = 0; q < N; q++) {
        const ry = padTop + q * cellSize;
        // Row token label
        ctx.font =
          q === qSel
            ? "700 11px ui-monospace, SFMono-Regular, monospace"
            : "10.5px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = q === qSel ? colors.warm : colors.text;
        ctx.textAlign = "right";
        ctx.fillText(TOKENS[q], padLeft - 7, ry + cellSize * 0.66);

        for (let k = 0; k < N; k++) {
          const cx = padLeft + k * cellSize;
          const isMasked = useCausal && k > q;
          const weight = A[q][k];

          if (isMasked) {
            ctx.fillStyle = colors.surface;
            ctx.fillRect(cx, ry, cellSize, cellSize);
            ctx.fillStyle = colors.muted;
            ctx.font = "9px ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.fillText("0", cx + cellSize / 2, ry + cellSize * 0.64);
          } else {
            ctx.fillStyle = colors.elevated;
            ctx.fillRect(cx, ry, cellSize, cellSize);
            ctx.fillStyle = `rgba(${ar}, ${ag}, ${ab}, ${(0.06 + 0.88 * weight).toFixed(3)})`;
            ctx.fillRect(cx, ry, cellSize, cellSize);
          }

          ctx.strokeStyle = colors.grid;
          ctx.lineWidth = 1;
          ctx.strokeRect(cx, ry, cellSize, cellSize);
        }
      }

      // Highlight selected query row outline
      ctx.strokeStyle = colors.warm;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(padLeft - 1, padTop + qSel * cellSize - 1, gridSpan + 2, cellSize + 2);

      // Rotated column key labels
      for (let k = 0; k < N; k++) {
        const cx = padLeft + k * cellSize + cellSize / 2;
        ctx.save();
        ctx.translate(cx, padTop - 6);
        ctx.rotate(-Math.PI / 5);
        ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = colors.text;
        ctx.textAlign = "left";
        ctx.fillText(TOKENS[k], 0, 0);
        ctx.restore();
      }

      // Right Panel: Horizontal bar chart of A[qSel, 0..N-1]
      const rightX = padLeft + gridSpan + 36;
      const rightW = width - rightX - 18;
      if (rightW > 110) {
        ctx.font = "700 12px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = colors.warm;
        ctx.textAlign = "left";
        ctx.fillText(
          `Query "${TOKENS[qSel]}" (q=${qSel}) Attention Weights`,
          rightX,
          padTop - 12
        );

        const labelColW = 58;
        const barMaxW = Math.max(40, rightW - labelColW - 48);
        const rowH = gridSpan / N;

        for (let k = 0; k < N; k++) {
          const by = padTop + k * rowH;
          const isMasked = useCausal && k > qSel;
          const wVal = A[qSel][k];

          ctx.font = "10.5px ui-monospace, SFMono-Regular, monospace";
          ctx.fillStyle = isMasked ? colors.muted : k === bestK ? colors.primary : colors.text;
          ctx.textAlign = "right";
          ctx.fillText(TOKENS[k], rightX + labelColW - 6, by + rowH * 0.66);

          const bx = rightX + labelColW;
          const bh = Math.max(8, rowH - 6);
          const barY = by + (rowH - bh) / 2;

          ctx.fillStyle = colors.surface;
          ctx.fillRect(bx, barY, barMaxW, bh);

          if (!isMasked) {
            ctx.fillStyle = k === bestK ? colors.warm : colors.accent;
            ctx.fillRect(bx, barY, Math.max(2, wVal * barMaxW), bh);
          }

          ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
          ctx.fillStyle = isMasked ? colors.muted : colors.primary;
          ctx.textAlign = "left";
          ctx.fillText(
            isMasked ? "masked" : wVal.toFixed(2),
            bx + barMaxW + 6,
            by + rowH * 0.66
          );
        }
      }
    }

    btnCausal.addEventListener("click", () => {
      useCausal = !useCausal;
      btnCausal.setAttribute("aria-pressed", useCausal ? "true" : "false");
      renderAttention();
    });

    btnScale.addEventListener("click", () => {
      useScale = !useScale;
      btnScale.setAttribute("aria-pressed", useScale ? "true" : "false");
      renderAttention();
    });

    btnPronoun.addEventListener("click", () => {
      ctrlQ.value = "6";
      renderAttention();
    });

    attCanvas.addEventListener("click", (ev) => {
      if (!gridHitRect) return;
      const rect = attCanvas.getBoundingClientRect();
      const my = ev.clientY - rect.top;
      const row = Math.floor((my - gridHitRect.y) / gridHitRect.size);
      if (row >= 0 && row < N) {
        ctrlQ.value = String(row);
        renderAttention();
      }
    });

    ctrlQ.addEventListener("input", renderAttention);
    ctrlTemp.addEventListener("input", renderAttention);
    window.addEventListener("resize", renderAttention, { passive: true });
    window.addEventListener("lbdl:themechange", renderAttention);
    renderAttention();
  }
})();
