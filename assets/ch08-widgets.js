(() => {
  function readThemeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      canvas: cs.getPropertyValue("--bg-canvas").trim() || "#fcfbf9",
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
      greenSoft: cs.getPropertyValue("--accent-green-soft").trim() || "#dcfce7",
      amber: cs.getPropertyValue("--accent-amber").trim() || "#b45309",
      amberSoft: cs.getPropertyValue("--accent-amber-soft").trim() || "#fef3c7",
    };
  }

  // Deterministic PRNG (Mulberry32) so presets and resamples are crisp & reproducible
  function createRng(seed) {
    let s = seed >>> 0;
    return () => {
      s += 0x6d2b79f5;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  // Emulate IEEE-754 FP16 rounding for scale d and bias m (just like llama.cpp Q4_1!)
  const f16Buf = typeof Float16Array !== "undefined" ? new Float16Array(1) : null;
  function roundFp16(val) {
    if (f16Buf) {
      f16Buf[0] = val;
      return f16Buf[0];
    }
    // Software IEEE-754 binary16 mantissa rounding (10 fraction bits)
    if (val === 0 || !Number.isFinite(val)) return val;
    const sign = val < 0 ? -1 : 1;
    const abs = Math.abs(val);
    const exp = Math.floor(Math.log2(abs));
    if (exp < -14) return Math.round(val / Math.pow(2, -24)) * Math.pow(2, -24);
    const step = Math.pow(2, exp - 10);
    return sign * Math.round(abs / step) * step;
  }

  /* ======================================================================
     WIDGET 1: Interactive Q4_1 32-Weight Sub-Block Quantizer
     ====================================================================== */
  const q41Canvas = document.getElementById("q41-canvas");
  if (q41Canvas) {
    const ctx = q41Canvas.getContext("2d");
    const bitBtns = Array.from(document.querySelectorAll("[data-qbits]"));
    const btnResample = document.getElementById("btn-resample-act");
    const ctrlWidx = document.getElementById("ctrl-widx");
    const ctrlOutlier = document.getElementById("ctrl-outlier");

    const valWidx = document.getElementById("val-widx");
    const valOutlier = document.getElementById("val-outlier");

    const metBytes = document.getElementById("q41-bytes");
    const metDm = document.getElementById("q41-dm");
    const metDot32 = document.getElementById("q41-dot32");
    const metDot4096 = document.getElementById("q41-dot4096");
    const formulaEl = document.getElementById("q41-formula");

    // Generate a realistic 4096-dim Transformer row (128 sub-blocks of 32 weights)
    // Sub-block 0 is displayed in detail on the canvas; all 128 sub-blocks demonstrate D=4096 error cancellation!
    const wRng = createRng(20240802);
    const FULL_DIM = 4096;
    const BLOCK_SIZE = 32;
    const BASE_WEIGHTS = new Float64Array(FULL_DIM);
    for (let i = 0; i < FULL_DIM; i++) {
      BASE_WEIGHTS[i] = roundFp16(randNormal(wRng) * 0.085 - 0.008);
    }
    // Ensure w[22] has a clear positive baseline so the outlier multiplier is unmistakable
    BASE_WEIGHTS[22] = 0.145;

    let actSeed = 1337;
    let actVec = new Float64Array(FULL_DIM);
    function rebuildActivations() {
      const aRng = createRng(actSeed);
      for (let i = 0; i < FULL_DIM; i++) {
        actVec[i] = randNormal(aRng) * 0.65 + 0.1;
      }
    }
    rebuildActivations();

    let currentBits = 4; // 8, 4 (Q4_1), or 2

    function quantizeBlock(arr, offset, bits) {
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (let i = 0; i < BLOCK_SIZE; i++) {
        const v = arr[offset + i];
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      const maxQ = (1 << bits) - 1;
      const m = roundFp16(minVal);
      const d = roundFp16((maxVal - minVal) / maxQ);

      const q = new Int32Array(BLOCK_SIZE);
      const recon = new Float64Array(BLOCK_SIZE);
      for (let i = 0; i < BLOCK_SIZE; i++) {
        const v = arr[offset + i];
        const qi = d > 0 ? Math.min(maxQ, Math.max(0, Math.round((v - m) / d))) : 0;
        q[i] = qi;
        recon[i] = d * qi + m;
      }
      return { d, m, maxQ, q, recon, minVal, maxVal };
    }

    function renderQ41() {
      const selIdx = Number(ctrlWidx.value);
      const outlierMult = Number(ctrlOutlier.value);

      valWidx.textContent = `i = ${selIdx}`;
      valOutlier.textContent =
        outlierMult === 1 ? "1.0× (normal)" : `${outlierMult.toFixed(2)}× spike`;

      // Build current 4096-weight row with optional outlier spike at index 22 of block 0
      const workingW = new Float64Array(BASE_WEIGHTS);
      workingW[22] = roundFp16(BASE_WEIGHTS[22] * outlierMult);

      const blk0 = quantizeBlock(workingW, 0, currentBits);

      // Compute 32-dim dot product on sub-block 0
      let dot32Exact = 0;
      let dot32Quant = 0;
      for (let i = 0; i < BLOCK_SIZE; i++) {
        dot32Exact += workingW[i] * actVec[i];
        dot32Quant += blk0.recon[i] * actVec[i];
      }

      // Compute full 4096-dim row dot product across all 128 sub-blocks
      let dot4096Exact = dot32Exact;
      let dot4096Quant = dot32Quant;
      for (let b = 1; b < FULL_DIM / BLOCK_SIZE; b++) {
        const off = b * BLOCK_SIZE;
        const blk = quantizeBlock(workingW, off, currentBits);
        for (let i = 0; i < BLOCK_SIZE; i++) {
          dot4096Exact += workingW[off + i] * actVec[off + i];
          dot4096Quant += blk.recon[i] * actVec[off + i];
        }
      }

      const payloadBytes = (BLOCK_SIZE * currentBits) / 8;
      const totalBytes = 4 + payloadBytes; // 4 bytes (FP16 d + FP16 m) + packed q
      const effBits = (totalBytes * 8) / BLOCK_SIZE;

      metBytes.textContent = `${totalBytes} B (${effBits.toFixed(1)} bits/w)`;
      metDm.textContent = `d=${blk0.d.toFixed(4)}, m=${blk0.m.toFixed(3)}`;

      const relErr32 = (Math.abs(dot32Quant - dot32Exact) / Math.max(0.05, Math.abs(dot32Exact))) * 100;
      metDot32.textContent = `${dot32Quant.toFixed(3)} vs ${dot32Exact.toFixed(3)} (${relErr32.toFixed(1)}%)`;

      const relErr4096 =
        (Math.abs(dot4096Quant - dot4096Exact) / Math.max(0.1, Math.abs(dot4096Exact))) * 100;
      metDot4096.textContent = `${relErr4096.toFixed(2)}% rel. err`;
      metDot4096.style.color =
        relErr4096 < 1.5
          ? "var(--accent-green)"
          : relErr4096 < 4.5
            ? "var(--accent-amber)"
            : "var(--accent-warm)";

      // Exact bit readout for selected weight i
      const wi = workingW[selIdx];
      const qi = blk0.q[selIdx];
      const rwi = blk0.recon[selIdx];
      const errI = rwi - wi;
      const binStr = qi.toString(2).padStart(currentBits, "0");
      const fmtName = currentBits === 4 ? "Q4_1" : currentBits === 8 ? "Q8_1" : "Q2_1";
      formulaEl.textContent =
        `[${fmtName} · index i=${selIdx}]  w[${selIdx}] = ${wi >= 0 ? "+" : ""}${wi.toFixed(4)}  →  ` +
        `q = round((${wi.toFixed(4)} − (${blk0.m.toFixed(4)})) / ${blk0.d.toFixed(4)}) = ${qi} (0b${binStr})  →  ` +
        `w̃ = d·q + m = ${rwi >= 0 ? "+" : ""}${rwi.toFixed(4)}  (residual ε = ${errI >= 0 ? "+" : ""}${errI.toFixed(4)})`;

      // Canvas setup with DPR scaling
      const rect = q41Canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(185, Math.floor(rect.height));
      if (
        q41Canvas.width !== Math.floor(width * dpr) ||
        q41Canvas.height !== Math.floor(height * dpr)
      ) {
        q41Canvas.width = Math.floor(width * dpr);
        q41Canvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const padL = 56;
      const padR = 24;
      const padT = 26;
      const padB = 34;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      const span = Math.max(0.05, blk0.maxVal - blk0.minVal);
      const yMin = blk0.minVal - span * 0.14;
      const yMax = blk0.maxVal + span * 0.16;

      const toX = (i) => padL + ((i + 0.5) / BLOCK_SIZE) * plotW;
      const toY = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

      // Draw quantization lattice levels (m + k * d)
      if (currentBits <= 4) {
        ctx.lineWidth = 1;
        for (let k = 0; k <= blk0.maxQ; k++) {
          const lvl = blk0.m + k * blk0.d;
          const y = toY(lvl);
          ctx.strokeStyle = k === 0 || k === blk0.maxQ ? colors.axis : colors.grid;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(width - padR, y);
          ctx.stroke();

          if (currentBits === 2 || k % 5 === 0) {
            ctx.fillStyle = colors.muted;
            ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.textAlign = "right";
            ctx.fillText(`q=${k}`, padL - 6, y + 3.5);
          }
        }
      } else {
        // 8-bit dense lattice band
        const yTop = toY(blk0.m + blk0.maxQ * blk0.d);
        const yBot = toY(blk0.m);
        ctx.fillStyle = colors.surface;
        ctx.fillRect(padL, yTop, plotW, yBot - yTop);
        for (const k of [0, 64, 128, 192, 255]) {
          const y = toY(blk0.m + k * blk0.d);
          ctx.strokeStyle = k === 0 || k === 255 ? colors.axis : colors.grid;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(width - padR, y);
          ctx.stroke();
          ctx.fillStyle = colors.muted;
          ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.textAlign = "right";
          ctx.fillText(`q=${k}`, padL - 6, y + 3.5);
        }
      }

      // Zero reference line if within plot bounds
      if (yMin < 0 && yMax > 0) {
        const y0 = toY(0);
        ctx.strokeStyle = colors.axis;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, y0);
        ctx.lineTo(width - padR, y0);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Highlight vertical column of selected weight index i
      const selX = toX(selIdx);
      ctx.fillStyle = colors.accentSoft;
      ctx.globalAlpha = 0.42;
      ctx.fillRect(selX - plotW / 64, padT, plotW / 32, plotH);
      ctx.globalAlpha = 1.0;

      // Draw all 32 weight pairs: error stem + original hollow/muted circle + quantized dot
      for (let i = 0; i < BLOCK_SIZE; i++) {
        const x = toX(i);
        const yOrig = toY(workingW[i]);
        const yRec = toY(blk0.recon[i]);
        const isSel = i === selIdx;

        // Error stem
        ctx.strokeStyle = colors.warm;
        ctx.lineWidth = isSel ? 2.4 : 1.5;
        ctx.beginPath();
        ctx.moveTo(x, yOrig);
        ctx.lineTo(x, yRec);
        ctx.stroke();

        // Original FP16 weight circle
        ctx.fillStyle = colors.canvas;
        ctx.strokeStyle = isSel ? colors.primary : colors.muted;
        ctx.lineWidth = isSel ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.arc(x, yOrig, isSel ? 5.2 : 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Reconstructed w̃ = d*q + m dot
        ctx.fillStyle = isSel ? colors.warm : colors.accent;
        ctx.beginPath();
        ctx.arc(x, yRec, isSel ? 5.6 : 4.0, 0, Math.PI * 2);
        ctx.fill();

        // X-axis tick labels every 4 indices
        if (i % 4 === 0 || i === 31) {
          ctx.fillStyle = isSel ? colors.primary : colors.muted;
          ctx.font = isSel
            ? "700 11px ui-monospace, SFMono-Regular, monospace"
            : "10.5px ui-monospace, SFMono-Regular, monospace";
          ctx.textAlign = "center";
          ctx.fillText(String(i), x, height - padB + 15);
        }
      }

      // Callout badge on selected weight
      const badgeText = `i=${selIdx}: q=${qi}`;
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const bw = ctx.measureText(badgeText).width + 12;
      const bx = Math.min(width - padR - bw, Math.max(padL, selX - bw / 2));
      ctx.fillStyle = colors.elevated;
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(bx, 4, bw, 19, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = colors.accent;
      ctx.textAlign = "center";
      ctx.fillText(badgeText, bx + bw / 2, 17);

      ctx.fillStyle = colors.text;
      ctx.font = "11px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Sub-block entry index i ∈ {0, …, 31}  (grid spacing d = (max − min) / (2ᵇ − 1))",
        padL + plotW / 2,
        height - 4
      );
    }

    for (const btn of bitBtns) {
      btn.addEventListener("click", () => {
        currentBits = Number(btn.dataset.qbits);
        for (const b of bitBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderQ41();
      });
    }

    if (btnResample) {
      btnResample.addEventListener("click", () => {
        actSeed = (actSeed * 1664525 + 1013904223) >>> 0;
        rebuildActivations();
        renderQ41();
      });
    }

    // Pointer hover/drag on canvas selects nearest weight i in {0..31}
    function pickWeightFromPointer(ev) {
      const rect = q41Canvas.getBoundingClientRect();
      const padL = 56;
      const padR = 24;
      const plotW = Math.max(1, rect.width - padL - padR);
      const relX = ev.clientX - rect.left - padL;
      const idx = Math.min(31, Math.max(0, Math.floor((relX / plotW) * 32)));
      if (Number(ctrlWidx.value) !== idx) {
        ctrlWidx.value = String(idx);
        renderQ41();
      }
    }

    let pointerDown = false;
    q41Canvas.addEventListener("pointerdown", (ev) => {
      pointerDown = true;
      pickWeightFromPointer(ev);
    });
    window.addEventListener("pointerup", () => {
      pointerDown = false;
    });
    q41Canvas.addEventListener("pointermove", (ev) => {
      if (pointerDown || ev.pointerType === "mouse") {
        pickWeightFromPointer(ev);
      }
    });

    ctrlWidx.addEventListener("input", renderQ41);
    ctrlOutlier.addEventListener("input", renderQ41);
    window.addEventListener("resize", renderQ41, { passive: true });
    window.addEventListener("lbdl:themechange", renderQ41);
    renderQ41();
  }

  /* ======================================================================
     WIDGET 2: Local LLM Deployment & Fine-Tuning VRAM Planner
     ====================================================================== */
  const vramCanvas = document.getElementById("vram-canvas");
  if (vramCanvas) {
    const ctx = vramCanvas.getContext("2d");
    const scaleBtns = Array.from(document.querySelectorAll("[data-scale]"));
    const ctrlRank = document.getElementById("ctrl-rank");
    const ctrlCtx = document.getElementById("ctrl-ctx");

    const valRank = document.getElementById("val-rank");
    const valCtx = document.getElementById("val-ctx");

    const metLoraParams = document.getElementById("vram-lora-params");
    const metAbMb = document.getElementById("vram-ab-mb");
    const metQloraGb = document.getElementById("vram-qlora-gb");
    const metHwFit = document.getElementById("vram-hw-fit");

    const RANKS = [4, 8, 16, 32, 64];

    // Real Llama-family architectural specs (parameters in decimal GB = 10^9 bytes for clean matching with Fig 8.2)
    const MODELS = {
      7: {
        label: "7B",
        params: 6.74e9,
        layers: 32,
        dim: 4096,
        kvHeads: 32, // Classic Llama-1/2 7B MHA
        axisMaxGb: 72,
      },
      13: {
        label: "13B",
        params: 13.02e9,
        layers: 40,
        dim: 5120,
        kvHeads: 40,
        axisMaxGb: 72,
      },
      70: {
        label: "70B",
        params: 68.98e9,
        layers: 80,
        dim: 8192,
        kvHeads: 8, // GQA (8 KV heads) in Llama-2/3 70B
        axisMaxGb: 165,
      },
    };

    let currentScale = 13;

    function computeRegimes(spec, R, seqLen) {
      const P = spec.params;
      // Fleuret §8.3: standard Transformer LoRA adapts the attention weight matrices (WQ, WK, WV, WO)
      // Each of the 4 matrices has shape D x D -> LoRA adds A (R x D) + B (D x R) = 2 * D * R params per matrix
      const headDim = 128;
      const kvDim = spec.kvHeads * headDim;
      // Exact Q, K, V, O shapes (supports both MHA where kvDim=D and GQA in 70B):
      // WQ (D x D), WK (kvDim x D), WV (kvDim x D), WO (D x D)
      const loraParams =
        spec.layers * R * ((spec.dim + spec.dim) * 2 + (spec.dim + kvDim) * 2);

      // KV cache in FP16 (B=1): 2 (K & V) * layers * seqLen * kvDim * 2 bytes + runtime workspace (~0.45 GB)
      const kvBytes = 2 * spec.layers * seqLen * kvDim * 2 + 0.45e9;
      // Gradient-checkpointed activation memory for B=1 training pass over seqLen tokens
      const trainActBytes = kvBytes + spec.layers * seqLen * spec.dim * 2 * 1.35;

      const fp16WeightBytes = P * 2;
      // Q4_1 = 20 bytes per 32 weights = 0.625 bytes/weight (5 bits/weight)
      const q41WeightBytes = P * (20 / 32);

      // Mixed-precision Adam breakdown per trainable parameter:
      // 2 B (16-bit weight) + 2 B (16-bit grad) + 12 B (FP32 master copy + FP32 m_t + FP32 v_t)
      const toGb = (bytes) => bytes / 1e9;

      return {
        loraParams,
        loraPct: (loraParams / P) * 100,
        abFileMb: (loraParams * 2) / 1e6, // FP16 AB pair on disk
        bars: [
          {
            name: "Full Fine-Tune",
            sub: "FP16 + Adam",
            weightsGb: toGb(fp16WeightBytes),
            gradsGb: toGb(P * 2),
            adamGb: toGb(P * 12),
            actGb: toGb(trainActBytes),
          },
          {
            name: "LoRA Fine-Tune",
            sub: "FP16 Base + AB",
            weightsGb: toGb(fp16WeightBytes + loraParams * 2),
            gradsGb: toGb(loraParams * 2),
            adamGb: toGb(loraParams * 12),
            actGb: toGb(trainActBytes),
          },
          {
            name: "FP16 Inference",
            sub: "16-bit weights",
            weightsGb: toGb(fp16WeightBytes),
            gradsGb: 0,
            adamGb: 0,
            actGb: toGb(kvBytes),
          },
          {
            name: "QLoRA Fine-Tune",
            sub: "4-bit Base + AB",
            weightsGb: toGb(q41WeightBytes + loraParams * 2),
            gradsGb: toGb(loraParams * 2),
            adamGb: toGb(loraParams * 12),
            actGb: toGb(trainActBytes),
          },
          {
            name: "Q4_1 Inference",
            sub: "20 B / 32 block",
            weightsGb: toGb(q41WeightBytes),
            gradsGb: 0,
            adamGb: 0,
            actGb: toGb(kvBytes),
          },
        ],
      };
    }

    function renderVramPlanner() {
      const spec = MODELS[currentScale];
      const R = RANKS[Number(ctrlRank.value)] || 16;
      const seqLen = Number(ctrlCtx.value);

      valRank.textContent = `R = ${R}`;
      valCtx.textContent = `${seqLen} tokens`;

      const res = computeRegimes(spec, R, seqLen);
      const qloraBar = res.bars[3];
      const qloraTotal =
        qloraBar.weightsGb + qloraBar.gradsGb + qloraBar.adamGb + qloraBar.actGb;

      metLoraParams.textContent = `${(res.loraParams / 1e6).toFixed(1)}M (${res.loraPct.toFixed(2)}%)`;
      metAbMb.textContent = `${res.abFileMb.toFixed(0)} MB`;
      metQloraGb.textContent = `${qloraTotal.toFixed(1)} GB`;

      if (qloraTotal <= 15.5) {
        metHwFit.textContent = "✓ 16 GB Laptop GPU";
        metHwFit.style.color = "var(--accent-green)";
      } else if (qloraTotal <= 23.5) {
        metHwFit.textContent = "✓ 24 GB Consumer GPU";
        metHwFit.style.color = "var(--accent-green)";
      } else if (qloraTotal <= 62.5) {
        metHwFit.textContent = "✓ 64 GB Unified RAM";
        metHwFit.style.color = "var(--accent-amber)";
      } else {
        metHwFit.textContent = "Multi-GPU Cluster";
        metHwFit.style.color = "var(--accent-warm)";
      }

      // Setup canvas
      const rect = vramCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(310, Math.floor(rect.width));
      const height = Math.max(195, Math.floor(rect.height));
      if (
        vramCanvas.width !== Math.floor(width * dpr) ||
        vramCanvas.height !== Math.floor(height * dpr)
      ) {
        vramCanvas.width = Math.floor(width * dpr);
        vramCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const compact = width < 480;
      const padL = compact ? 108 : 138;
      const padR = 26;
      const padT = 26;
      const padB = 30;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      const maxGb = spec.axisMaxGb;
      const toX = (gb) => padL + Math.min(1, gb / maxGb) * plotW;

      // Subtle background grid ticks
      const gridStep = maxGb > 100 ? 32 : 16;
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;
      for (let g = 0; g <= maxGb; g += gridStep) {
        const x = toX(g);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, height - padB);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(`${g}G`, x, height - padB + 15);
      }

      // Draw stacked horizontal bars for the 5 regimes
      const rowCount = res.bars.length;
      const rowH = plotH / rowCount;
      const barH = Math.min(26, Math.max(14, rowH * 0.56));

      for (let idx = 0; idx < rowCount; idx++) {
        const b = res.bars[idx];
        const total = b.weightsGb + b.gradsGb + b.adamGb + b.actGb;
        const yCenter = padT + (idx + 0.5) * rowH;
        const yTop = yCenter - barH / 2;

        // Left row labels
        ctx.textAlign = "right";
        ctx.fillStyle = idx === 3 || idx === 4 ? colors.primary : colors.text;
        ctx.font =
          idx === 3 || idx === 4
            ? "700 11.5px system-ui, -apple-system, sans-serif"
            : "600 11.5px system-ui, -apple-system, sans-serif";
        ctx.fillText(b.name, padL - 10, compact ? yCenter + 4 : yCenter - 1);
        if (!compact) {
          ctx.fillStyle = colors.muted;
          ctx.font = "10px ui-monospace, SFMono-Regular, monospace";
          ctx.fillText(b.sub, padL - 10, yCenter + 11);
        }

        // Stacked segments (clipped to maxGb with broken-bar indicator if exceeding chart)
        const segs = [
          { val: b.weightsGb, col: colors.accent },
          { val: b.gradsGb, col: colors.amber },
          { val: b.adamGb, col: colors.warm },
          { val: b.actGb, col: colors.green },
        ];

        let curGb = 0;
        for (const seg of segs) {
          if (seg.val <= 0 || curGb >= maxGb) continue;
          const nextGb = Math.min(maxGb, curGb + seg.val);
          const x0 = toX(curGb);
          const wSeg = Math.max(1.2, toX(nextGb) - x0);
          ctx.fillStyle = seg.col;
          ctx.fillRect(x0, yTop, wSeg, barH);
          curGb = nextGb;
        }

        // Outline bar
        const barTotalW = toX(Math.min(maxGb, total)) - padL;
        ctx.strokeStyle = colors.axis;
        ctx.lineWidth = 1;
        ctx.strokeRect(padL, yTop, Math.max(2, barTotalW), barH);

        // Total GB readout (either right of bar, or overlaid badge if truncated off-scale)
        ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        if (total > maxGb) {
          // Draw diagonal break slash at right end
          const xEnd = padL + plotW;
          ctx.fillStyle = colors.canvas;
          ctx.fillRect(xEnd - 9, yTop - 1, 4, barH + 2);

          const label = `▸ ${total.toFixed(0)} GB (off-scale!)`;
          const tw = ctx.measureText(label).width + 12;
          ctx.fillStyle = colors.elevated;
          ctx.strokeStyle = colors.warm;
          ctx.beginPath();
          ctx.roundRect(xEnd - tw - 12, yCenter - 9.5, tw, 19, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = colors.warm;
          ctx.textAlign = "center";
          ctx.fillText(label, xEnd - 12 - tw / 2, yCenter + 4);
        } else {
          const xLabel = padL + barTotalW + 6;
          const label = `${total.toFixed(1)} GB`;
          const fitsInside = xLabel + ctx.measureText(label).width > width - 6;
          ctx.fillStyle = fitsInside ? colors.elevated : colors.primary;
          ctx.textAlign = fitsInside ? "right" : "left";
          ctx.fillText(label, fitsInside ? padL + barTotalW - 6 : xLabel, yCenter + 4);
        }
      }

      // Consumer hardware ceiling lines (16 GB, 24 GB, 64 GB) drawn cleanly on top
      const hwLines = [
        { gb: 16, label: compact ? "16G" : "16 GB Laptop", col: colors.green },
        { gb: 24, label: compact ? "24G" : "24 GB GPU", col: colors.accent },
        { gb: 64, label: compact ? "64G" : "64 GB Unified", col: colors.amber },
      ];

      for (const hw of hwLines) {
        if (hw.gb > maxGb) continue;
        const x = toX(hw.gb);
        ctx.strokeStyle = hw.col;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(x, padT - 4);
        ctx.lineTo(x, height - padB);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = hw.col;
        ctx.font = "700 10.5px system-ui, -apple-system, sans-serif";
        ctx.textAlign = hw.gb === 16 ? "right" : "left";
        const dx = hw.gb === 16 ? -4 : 4;
        ctx.fillText(hw.label, x + dx, padT - 7);
      }
    }

    for (const btn of scaleBtns) {
      btn.addEventListener("click", () => {
        currentScale = Number(btn.dataset.scale);
        for (const b of scaleBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderVramPlanner();
      });
    }

    ctrlRank.addEventListener("input", renderVramPlanner);
    ctrlCtx.addEventListener("input", renderVramPlanner);
    window.addEventListener("resize", renderVramPlanner, { passive: true });
    window.addEventListener("lbdl:themechange", renderVramPlanner);
    renderVramPlanner();
  }
})();
