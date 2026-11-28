(() => {
  function readThemeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      canvas: cs.getPropertyValue("--bg-canvas").trim() || "#fcfbf9",
      surface: cs.getPropertyValue("--bg-surface").trim() || "#f4f1ea",
      elevated: cs.getPropertyValue("--bg-elevated").trim() || "#ffffff",
      grid: cs.getPropertyValue("--border-subtle").trim() || "#e4dfd5",
      border: cs.getPropertyValue("--border-strong").trim() || "#cbc4b5",
      primary: cs.getPropertyValue("--text-primary").trim() || "#1c1b18",
      secondary: cs.getPropertyValue("--text-secondary").trim() || "#57534a",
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

  function fmtCount(n) {
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
    return Math.round(n).toLocaleString();
  }

  function fmtFlops(f) {
    if (f >= 1e12) return `${(f / 1e12).toFixed(2)} TFLOPs`;
    if (f >= 1e9) return `${(f / 1e9).toFixed(2)} GFLOPs`;
    if (f >= 1e6) return `${(f / 1e6).toFixed(1)} MFLOPs`;
    return `${Math.round(f).toLocaleString()} FLOPs`;
  }

  /* ======================================================================
     WIDGET 1: Bottleneck vs. Standard Conv Parameter & FLOP Calculator
     ====================================================================== */
  const bnCanvas = document.getElementById("bottleneck-canvas");
  if (bnCanvas) {
    const ctx = bnCanvas.getContext("2d");
    const ctrlC = document.getElementById("bn-ctrl-c");
    const ctrlHW = document.getElementById("bn-ctrl-hw");
    const ctrlR = document.getElementById("bn-ctrl-r");

    const valC = document.getElementById("bn-val-c");
    const valHW = document.getElementById("bn-val-hw");
    const valR = document.getElementById("bn-val-r");

    const metBasic = document.getElementById("bn-met-basic");
    const metSingle = document.getElementById("bn-met-single");
    const metBottle = document.getElementById("bn-met-bottle");
    const metSaving = document.getElementById("bn-met-saving");
    const formulaEl = document.getElementById("bn-formula");

    const HW_STEPS = [7, 14, 28, 56, 112];
    const R_STEPS = [2, 4, 8];
    const presetBtns = Array.from(document.querySelectorAll("[data-bpreset]"));

    const PRESETS = {
      s1: { c: 256, hwIdx: 3, rIdx: 1 },
      s3: { c: 1024, hwIdx: 1, rIdx: 1 },
      s4: { c: 2048, hwIdx: 0, rIdx: 1 },
      fig53: { c: 512, hwIdx: 2, rIdx: 0 },
    };

    function renderBottleneck() {
      const C = Number(ctrlC.value);
      const hw = HW_STEPS[Number(ctrlHW.value)] || 14;
      const r = R_STEPS[Number(ctrlR.value) - 1] || 4;
      const Cmid = Math.max(8, Math.round(C / r));

      valC.textContent = String(C);
      valHW.textContent = `${hw} × ${hw}`;
      valR.textContent = `C / ${r} (${Cmid} ch)`;

      // Conv + BatchNorm parameter counts (BN adds 2 * out_channels)
      const pSingle = 9 * C * C + 2 * C;
      const pBasic = 2 * pSingle;

      const p1x1Down = C * Cmid + 2 * Cmid;
      const p3x3Mid = 9 * Cmid * Cmid + 2 * Cmid;
      const p1x1Up = Cmid * C + 2 * C;
      const pBottle = p1x1Down + p3x3Mid + p1x1Up;

      // Forward FLOPs (~ 2 * MACs * H * W)
      const area = hw * hw;
      const fSingle = 2 * 9 * C * C * area;
      const fBasic = 2 * fSingle;
      const fBottle = 2 * (C * Cmid + 9 * Cmid * Cmid + Cmid * C) * area;

      const ratioVsBasic = pBasic / pBottle;
      const ratioVsSingle = pSingle / pBottle;

      metBasic.textContent = `${fmtCount(pBasic)} (${fmtFlops(fBasic)})`;
      metSingle.textContent = `${fmtCount(pSingle)} (${fmtFlops(fSingle)})`;
      metBottle.textContent = `${fmtCount(pBottle)} (${fmtFlops(fBottle)})`;
      metSaving.textContent = `${ratioVsBasic.toFixed(1)}× vs 2-layer (${ratioVsSingle.toFixed(1)}× vs 1-layer)`;

      formulaEl.textContent =
        `Bottleneck (${C} → ${Cmid} → ${Cmid} → ${C} @ ${hw}×${hw}): ` +
        `1×1 squeeze = ${fmtCount(p1x1Down)}  +  3×3 spatial = ${fmtCount(p3x3Mid)}  +  1×1 expand = ${fmtCount(p1x1Up)}  ` +
        `⇒  ${fmtCount(pBottle)} params & ${fmtFlops(fBottle)} (vs ${fmtCount(pBasic)} & ${fmtFlops(fBasic)} for two full ${C}-ch 3×3 convs)`;

      // Canvas drawing
      const rect = bnCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(200, Math.floor(rect.height));
      if (bnCanvas.width !== Math.floor(width * dpr) || bnCanvas.height !== Math.floor(height * dpr)) {
        bnCanvas.width = Math.floor(width * dpr);
        bnCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const padL = Math.min(185, Math.max(135, Math.floor(width * 0.28)));
      const padR = 95;
      const padT = 36;
      const padB = 42;
      const barAreaW = Math.max(80, width - padL - padR);
      const plotH = height - padT - padB;

      // Title banner
      ctx.font = "600 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.secondary;
      ctx.textAlign = "left";
      ctx.fillText(
        `Proportional Cost Comparison at C = ${C}, Spatial = ${hw}×${hw} (100% = Two 3×3 Convs)`,
        16,
        21
      );

      const rows = [
        {
          label: "2 × (3×3 conv)",
          sub: `${C} → ${C} → ${C}`,
          total: pBasic,
          flops: fBasic,
          segs: [{ val: pBasic, color: colors.warm, name: "3×3 full" }],
        },
        {
          label: "1 × (3×3 conv)",
          sub: `${C} → ${C}`,
          total: pSingle,
          flops: fSingle,
          segs: [{ val: pSingle, color: colors.amber, name: "3×3 full" }],
        },
        {
          label: "ResNet Bottleneck",
          sub: `${C} → ${Cmid} → ${C}`,
          total: pBottle,
          flops: fBottle,
          segs: [
            { val: p1x1Down, color: colors.accent, name: "1×1 ↓" },
            { val: p3x3Mid, color: colors.green, name: "3×3 mid" },
            { val: p1x1Up, color: colors.accent, name: "1×1 ↑" },
          ],
        },
      ];

      // Vertical grid ticks (0%, 25%, 50%, 75%, 100% of pBasic)
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;
      for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
        const x = padL + frac * barAreaW;
        ctx.beginPath();
        ctx.moveTo(x, padT - 4);
        ctx.lineTo(x, height - padB + 4);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(fmtCount(pBasic * frac), x, height - padB + 18);
      }

      const rowGap = plotH / rows.length;
      const barH = Math.min(34, Math.max(20, rowGap * 0.52));

      rows.forEach((row, idx) => {
        const centerY = padT + rowGap * (idx + 0.5);
        const y0 = centerY - barH / 2;

        // Left label
        ctx.textAlign = "right";
        ctx.font = "700 12px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = colors.primary;
        ctx.fillText(row.label, padL - 12, centerY - 2);
        ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = colors.muted;
        ctx.fillText(row.sub, padL - 12, centerY + 13);

        // Background track
        ctx.fillStyle = colors.surface;
        ctx.fillRect(padL, y0, barAreaW, barH);

        // Stacked segments
        let curX = padL;
        row.segs.forEach((seg) => {
          const w = Math.max(2, (seg.val / pBasic) * barAreaW);
          ctx.fillStyle = seg.color;
          ctx.fillRect(curX, y0, w, barH);
          if (w > 42) {
            ctx.fillStyle = "#ffffff";
            ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.textAlign = "center";
            ctx.fillText(seg.name, curX + w / 2, centerY + 3.5);
          }
          curX += w;
        });

        // Value readout on right of bar
        ctx.textAlign = "left";
        ctx.font = "700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = idx === 2 ? colors.green : colors.primary;
        ctx.fillText(fmtCount(row.total), Math.min(width - padR + 6, curX + 8), centerY + 4);
      });

      // Legend at bottom
      ctx.font = "11px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = colors.accent;
      ctx.fillRect(padL, height - 14, 10, 8);
      ctx.fillStyle = colors.secondary;
      ctx.fillText("1×1 squeeze & expand", padL + 14, height - 6);

      ctx.fillStyle = colors.green;
      ctx.fillRect(padL + 148, height - 14, 10, 8);
      ctx.fillStyle = colors.secondary;
      ctx.fillText(`3×3 on ${Cmid} bottleneck channels`, padL + 162, height - 6);
    }

    function clearPresetButtons() {
      for (const b of presetBtns) b.setAttribute("aria-pressed", "false");
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.bpreset];
        if (!p) return;
        ctrlC.value = String(p.c);
        ctrlHW.value = String(p.hwIdx);
        ctrlR.value = String(p.rIdx + 1);
        for (const b of presetBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderBottleneck();
      });
    });

    [ctrlC, ctrlHW, ctrlR].forEach((el) => {
      el.addEventListener("input", () => {
        clearPresetButtons();
        renderBottleneck();
      });
    });

    window.addEventListener("resize", renderBottleneck, { passive: true });
    window.addEventListener("lbdl:themechange", renderBottleneck);
    renderBottleneck();
  }

  /* ======================================================================
     WIDGET 2: Interactive Architecture Tensor-Shape & Parameter Walkthrough
     ====================================================================== */
  const wkCanvas = document.getElementById("walkthrough-canvas");
  const stageStrip = document.getElementById("arch-stage-strip");
  if (wkCanvas && stageStrip) {
    const ctx = wkCanvas.getContext("2d");
    const archBtns = Array.from(document.querySelectorAll("[data-arch]"));

    const ctrl1 = document.getElementById("wk-ctrl-1");
    const ctrl2 = document.getElementById("wk-ctrl-2");
    const ctrl3 = document.getElementById("wk-ctrl-3");
    const lbl1 = document.getElementById("wk-lbl-1");
    const lbl2 = document.getElementById("wk-lbl-2");
    const lbl3 = document.getElementById("wk-lbl-3");
    const val1 = document.getElementById("wk-val-1");
    const val2 = document.getElementById("wk-val-2");
    const val3 = document.getElementById("wk-val-3");

    const metShape = document.getElementById("wk-met-shape");
    const metStageP = document.getElementById("wk-met-stage-p");
    const metTotalP = document.getElementById("wk-met-total-p");
    const metFlops = document.getElementById("wk-met-flops");
    const wkFormula = document.getElementById("wk-formula");

    let currentArch = "vit";
    let selectedStageIdx = 0;

    const CONFIGS = {
      resnet50: {
        c1: { label: "Input resolution (H = W)", opts: [112, 224, 384], def: 1, fmt: (v) => `${v}×${v}` },
        c2: { label: "Stem channels (C₀)", opts: [32, 64, 96], def: 1, fmt: (v) => `${v} ch` },
        c3: { label: "Output classes", opts: [10, 100, 1000], def: 2, fmt: (v) => `${v}` },
      },
      gpt: {
        c1: { label: "Context length (T tokens)", opts: [256, 1024, 2048, 4096], def: 1, fmt: (v) => `${v}` },
        c2: { label: "Model width (D)", opts: [768, 1024, 1536, 2048], def: 0, fmt: (v) => `D = ${v}` },
        c3: { label: "Depth (N causal blocks)", opts: [6, 12, 24, 36], def: 1, fmt: (v) => `N = ${v}` },
      },
      vit: {
        c1: { label: "Image size (H = W)", opts: [224, 336, 384], def: 0, fmt: (v) => `${v}×${v}` },
        c2: { label: "Patch size (P × P)", opts: [8, 14, 16, 32], def: 2, fmt: (v) => `${v}×${v}` },
        c3: {
          label: "Backbone tier (D, N)",
          opts: [
            { D: 384, N: 12, name: "ViT-Small (D=384, N=12)" },
            { D: 768, N: 12, name: "ViT-Base (D=768, N=12)" },
            { D: 1024, N: 24, name: "ViT-Large (D=1024, N=24)" },
          ],
          def: 1,
          fmt: (v) => v.name,
        },
      },
    };

    function buildResNetStages(imgSize, c0, numClasses) {
      const h1 = Math.floor(imgSize / 2);
      const h2 = Math.floor(h1 / 2);
      const h3 = Math.floor(h2 / 2);
      const h4 = Math.floor(h3 / 2);
      const h5 = Math.max(1, Math.floor(h4 / 2));

      function stageCost(inC, midC, outC, numBlocks, outH) {
        // First block is dresblock (includes 1x1 shortcut inC -> outC)
        const dresP = inC * midC + 9 * midC * midC + midC * outC + inC * outC + 2 * (midC + midC + 2 * outC);
        const resP = (numBlocks - 1) * (outC * midC + 9 * midC * midC + midC * outC + 2 * (2 * midC + outC));
        const params = dresP + resP;
        // Approximate MACs * 2
        const inH = outH === h2 ? h2 : outH * 2;
        const dresFlops =
          2 * (inC * midC * inH * inH + (9 * midC * midC + midC * outC + inC * outC) * outH * outH);
        const resFlops = (numBlocks - 1) * 2 * (2 * outC * midC + 9 * midC * midC) * outH * outH;
        return { params, flops: dresFlops + resFlops };
      }

      const stemP = 3 * c0 * 49 + 2 * c0;
      const stemF = 2 * 3 * c0 * 49 * h1 * h1;
      const s1 = stageCost(c0, c0, 4 * c0, 3, h2);
      const s2 = stageCost(4 * c0, 2 * c0, 8 * c0, 4, h3);
      const s3 = stageCost(8 * c0, 4 * c0, 16 * c0, 6, h4);
      const s4 = stageCost(16 * c0, 8 * c0, 32 * c0, 3, h5);
      const fcP = 32 * c0 * numClasses + numClasses;
      const fcF = 2 * 32 * c0 * numClasses;

      return [
        {
          name: "Stem (7×7 + Pool)",
          short: "Stem",
          shape: `${c0} × ${h2} × ${h2}`,
          params: stemP,
          flops: stemF,
          formula: `conv-2d(3→${c0}, k=7, s=2, p=3) + BN + ReLU + maxpool(k=3, s=2, p=1): cuts spatial area 16× right away!`,
        },
        {
          name: "Stage 1 (S=1, ×3)",
          short: "Stage 1",
          shape: `${4 * c0} × ${h2} × ${h2}`,
          params: s1.params,
          flops: s1.flops,
          formula: `1× dresblock(S=1, ${c0}→${c0}→${4 * c0} + 1×1 shortcut) + 2× resblock(${4 * c0}→${c0}→${4 * c0}) at ${h2}×${h2}`,
        },
        {
          name: "Stage 2 (S=2, ×4)",
          short: "Stage 2",
          shape: `${8 * c0} × ${h3} × ${h3}`,
          params: s2.params,
          flops: s2.flops,
          formula: `1× dresblock(S=2) + 3× resblock(${8 * c0}→${2 * c0}→${8 * c0}): spatial halves to ${h3}×${h3}, channels double`,
        },
        {
          name: "Stage 3 (S=2, ×6)",
          short: "Stage 3",
          shape: `${16 * c0} × ${h4} × ${h4}`,
          params: s3.params,
          flops: s3.flops,
          formula: `1× dresblock(S=2) + 5× resblock(${16 * c0}→${4 * c0}→${16 * c0}): deepest stage (18 conv layers) at ${h4}×${h4}`,
        },
        {
          name: "Stage 4 (S=2, ×3)",
          short: "Stage 4",
          shape: `${32 * c0} × ${h5} × ${h5}`,
          params: s4.params,
          flops: s4.flops,
          formula: `1× dresblock(S=2) + 2× resblock(${32 * c0}→${8 * c0}→${32 * c0}): parameter hotspot (${32 * c0} channels!), compact ${h5}×${h5} map`,
        },
        {
          name: "AvgPool + FC Head",
          short: "Readout",
          shape: `${numClasses}`,
          params: fcP,
          flops: fcF,
          formula: `avgpool(k=${h5}) → reshape(${32 * c0}) → FC(${32 * c0}→${numClasses}): zero-parameter spatial pooling avoids VGG's giant MLP!`,
        },
      ];
    }

    function buildGptStages(T, D, N) {
      const V = 50257;
      const embedP = V * D + T * D;
      const embedF = 2 * T * D; // pos-enc add

      // Across all N blocks: Causal Self-Attention vs FFW
      const attnProjP = N * (4 * D * D + 4 * D + 2 * D);
      const attnProjF = N * (2 * 4 * T * D * D);
      const attnMatrixF = N * (4 * T * T * D); // QK^T + AV across heads (HD_v = D)

      const ffwP = N * (8 * D * D + 5 * D + 2 * D);
      const ffwF = N * (2 * 8 * T * D * D);

      const headP = D * V; // untied readout (note weight tying option in formula)
      const headF = 2 * T * D * V;

      return [
        {
          name: "Embed + Pos-Enc",
          short: "Embed",
          shape: `${T} × ${D}`,
          params: embedP,
          flops: embedF,
          formula: `Token table (${V}×${D}) + learned pos-enc (${T}×${D}): lookup is O(1) FLOPs, large parameter table at small N`,
        },
        {
          name: `N× Causal QKV/Out`,
          short: "MHA Proj",
          shape: `${T} × ${D}`,
          params: attnProjP,
          flops: attnProjF,
          formula: `${N} blocks × 4D² (${D}×${D} each for W^Q, W^K, W^V, W^O): linear in T (${fmtFlops(attnProjF)})`,
        },
        {
          name: `N× Causal QKᵀ·V`,
          short: "Attn O(T²)",
          shape: `${T} × ${T} scores`,
          params: 0,
          flops: attnMatrixF,
          formula: `Parameter-free attention operator across ${N} layers: 4·N·T²·D = ${fmtFlops(attnMatrixF)} — grows QUADRATICALLY with context T!`,
        },
        {
          name: `N× Feed-Forward`,
          short: "FFW (8D²)",
          shape: `${T} × ${D}`,
          params: ffwP,
          flops: ffwF,
          formula: `${N} blocks × [FC(${D}→${4 * D}) → GELU → FC(${4 * D}→${D})]: 8·N·D² = ${fmtCount(ffwP)} params (~2/3 of Transformer trunk!)`,
        },
        {
          name: "Vocab FC Readout",
          short: "Logits",
          shape: `${T} × ${V}`,
          params: headP,
          flops: headF,
          formula: `FC(${D}→${V}) across all ${T} steps simultaneously during training (often weight-tied with input token embedding matrix)`,
        },
      ];
    }

    function buildVitStages(imgSize, P, tier) {
      const { D, N } = tier;
      const grid = Math.max(1, Math.floor(imgSize / P));
      const M = grid * grid;
      const seqLen = M + 1;
      const patchDim = 3 * P * P;
      const C = 1000;

      const patchProjP = patchDim * D + D + D + seqLen * D; // W^E + bias + E_0 + pos-enc
      const patchProjF = 2 * M * patchDim * D;

      const attnProjP = N * (4 * D * D + 6 * D);
      const attnProjF = N * (2 * 4 * seqLen * D * D);
      const attnMatrixF = N * (4 * seqLen * seqLen * D);

      const ffwP = N * (8 * D * D + 7 * D);
      const ffwF = N * (2 * 8 * seqLen * D * D);

      // 2-hidden-layer GELU MLP readout on Z_0 alone (Fig. 5.9: D -> D -> D -> C)
      const headP = D * D + D + D * D + D + D * C + C;
      const headF = 2 * (D * D + D * D + D * C);

      return [
        {
          name: `Patchify + E₀ + Pos`,
          short: "Patch+CLS",
          shape: `${seqLen} × ${D}`,
          params: patchProjP,
          flops: patchProjF,
          formula: `M = (${imgSize}/${P})² = ${M} patches of 3P²=${patchDim} → ×W^E(${patchDim}×${D}) + E₀ [CLS] + trainable pos-enc(${seqLen}×${D})`,
        },
        {
          name: `N× Self-Attn Proj`,
          short: "MHA Proj",
          shape: `${seqLen} × ${D}`,
          params: attnProjP,
          flops: attnProjF,
          formula: `${N} encoder blocks × 4D² linear Q,K,V,O projections over M+1 = ${seqLen} tokens`,
        },
        {
          name: `N× Global QKᵀ·V`,
          short: "Attn O(M²)",
          shape: `${seqLen} × ${seqLen} scores`,
          params: 0,
          flops: attnMatrixF,
          formula: `Bidirectional patch-to-patch attention (${seqLen}² = ${(seqLen * seqLen).toLocaleString()} pairs/head): shrink P and watch this bar explode!`,
        },
        {
          name: `N× Feed-Forward`,
          short: "FFW (8D²)",
          shape: `${seqLen} × ${D}`,
          params: ffwP,
          flops: ffwF,
          formula: `${N} position-wise GELU MLPs (${D}→${4 * D}→${D}) applied independently to all ${seqLen} tokens`,
        },
        {
          name: "Z₀ MLP Readout",
          short: "Z₀ Head",
          shape: `${C}`,
          params: headP,
          flops: headF,
          formula: `Slices ONLY Z₀ ∈ ℝ^${D} (the [CLS] output) → 2-hidden-layer GELU MLP (${D}→${D}→${D}→${C}) for ${C} class logits`,
        },
      ];
    }

    function syncControlsForArch() {
      const cfg = CONFIGS[currentArch];
      lbl1.textContent = cfg.c1.label;
      lbl2.textContent = cfg.c2.label;
      lbl3.textContent = cfg.c3.label;

      ctrl1.max = String(cfg.c1.opts.length - 1);
      ctrl1.value = String(cfg.c1.def);
      ctrl2.max = String(cfg.c2.opts.length - 1);
      ctrl2.value = String(cfg.c2.def);
      ctrl3.max = String(cfg.c3.opts.length - 1);
      ctrl3.value = String(cfg.c3.def);

      selectedStageIdx = 0;
    }

    function getActiveStages() {
      const cfg = CONFIGS[currentArch];
      const o1 = cfg.c1.opts[Number(ctrl1.value)] ?? cfg.c1.opts[0];
      const o2 = cfg.c2.opts[Number(ctrl2.value)] ?? cfg.c2.opts[0];
      const o3 = cfg.c3.opts[Number(ctrl3.value)] ?? cfg.c3.opts[0];

      val1.textContent = cfg.c1.fmt(o1);
      val2.textContent = cfg.c2.fmt(o2);
      val3.textContent = cfg.c3.fmt(o3);

      if (currentArch === "resnet50") return buildResNetStages(o1, o2, o3);
      if (currentArch === "gpt") return buildGptStages(o1, o2, o3);
      return buildVitStages(o1, o2, o3);
    }

    let cachedBarRects = [];

    function renderWalkthrough() {
      const stages = getActiveStages();
      if (selectedStageIdx >= stages.length) selectedStageIdx = stages.length - 1;

      // Render clickable stage buttons
      stageStrip.replaceChildren();
      stages.forEach((st, idx) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "preset-btn";
        b.style.fontSize = "0.75rem";
        b.setAttribute("aria-pressed", idx === selectedStageIdx ? "true" : "false");
        b.textContent = `${idx + 1}. ${st.short}`;
        b.addEventListener("click", () => {
          selectedStageIdx = idx;
          renderWalkthrough();
        });
        stageStrip.appendChild(b);
      });

      const totalP = stages.reduce((acc, s) => acc + s.params, 0);
      const totalF = stages.reduce((acc, s) => acc + s.flops, 0);
      const sel = stages[selectedStageIdx];

      const pPct = totalP > 0 ? ((sel.params / totalP) * 100).toFixed(1) : "0.0";
      const fPct = totalF > 0 ? ((sel.flops / totalF) * 100).toFixed(1) : "0.0";

      metShape.textContent = sel.shape;
      metStageP.textContent = `${fmtCount(sel.params)} (${pPct}%)`;
      metTotalP.textContent = fmtCount(totalP);
      metFlops.textContent = `${fmtFlops(sel.flops)} (${fPct}% of ${fmtFlops(totalF)})`;
      wkFormula.textContent = `[${sel.name}] Output: ${sel.shape}  |  ${sel.formula}`;

      // Draw Dual Share Chart (Parameters % vs FLOPs % per stage)
      const rect = wkCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(200, Math.floor(rect.height));
      if (wkCanvas.width !== Math.floor(width * dpr) || wkCanvas.height !== Math.floor(height * dpr)) {
        wkCanvas.width = Math.floor(width * dpr);
        wkCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const padL = 48;
      const padR = 20;
      const padT = 36;
      const padB = 48;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      ctx.font = "600 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.secondary;
      ctx.textAlign = "left";
      ctx.fillText("Share of Model Parameters (blue) vs. Share of Forward FLOPs (amber) by Stage", 16, 20);

      // Horizontal percentage gridlines (0%, 25%, 50%, 75%, 100%)
      const maxShare = Math.max(
        0.4,
        ...stages.map((s) => Math.max(s.params / Math.max(1, totalP), s.flops / Math.max(1, totalF)))
      );
      const yCeil = Math.min(1.0, Math.ceil(maxShare * 10) / 10 + 0.08);

      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;
      for (let pct = 0; pct <= yCeil + 0.001; pct += 0.2) {
        const y = padT + (1 - pct / yCeil) * plotH;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(width - padR, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(`${Math.round(pct * 100)}%`, padL - 6, y + 4);
      }

      const groupW = plotW / stages.length;
      const barW = Math.min(28, Math.max(10, groupW * 0.28));
      cachedBarRects = [];

      stages.forEach((st, idx) => {
        const gx = padL + idx * groupW;
        const cx = gx + groupW / 2;

        if (idx === selectedStageIdx) {
          ctx.fillStyle = colors.surface;
          ctx.fillRect(gx + 3, padT, groupW - 6, plotH);
          ctx.strokeStyle = colors.accent;
          ctx.lineWidth = 1.3;
          ctx.strokeRect(gx + 3, padT, groupW - 6, plotH);
        }

        const pShare = st.params / Math.max(1, totalP);
        const fShare = st.flops / Math.max(1, totalF);

        const pH = Math.max(2, (pShare / yCeil) * plotH);
        const fH = Math.max(2, (fShare / yCeil) * plotH);

        // Parameter bar
        ctx.fillStyle = colors.accent;
        ctx.fillRect(cx - barW - 2, padT + plotH - pH, barW, pH);

        // FLOP bar
        ctx.fillStyle = colors.amber;
        ctx.fillRect(cx + 2, padT + plotH - fH, barW, fH);

        // Stage label + shape
        ctx.textAlign = "center";
        ctx.font = idx === selectedStageIdx ? "700 11px system-ui, sans-serif" : "600 11px system-ui, sans-serif";
        ctx.fillStyle = idx === selectedStageIdx ? colors.accent : colors.primary;
        ctx.fillText(st.short, cx, height - padB + 16);

        ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = colors.muted;
        ctx.fillText(st.shape, cx, height - padB + 31);

        cachedBarRects.push({ x0: gx, x1: gx + groupW, idx });
      });

      // Legend top-right
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillStyle = colors.amber;
      ctx.fillText("■ Forward FLOPs %", width - padR, 20);
      ctx.fillStyle = colors.accent;
      ctx.fillText("■ Parameters %", width - padR - 118, 20);
    }

    wkCanvas.addEventListener("click", (ev) => {
      const r = wkCanvas.getBoundingClientRect();
      const x = ev.clientX - r.left;
      for (const item of cachedBarRects) {
        if (x >= item.x0 && x <= item.x1) {
          selectedStageIdx = item.idx;
          renderWalkthrough();
          break;
        }
      }
    });

    archBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.arch;
        if (!CONFIGS[key]) return;
        currentArch = key;
        for (const b of archBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        syncControlsForArch();
        renderWalkthrough();
      });
    });

    [ctrl1, ctrl2, ctrl3].forEach((el) => {
      el.addEventListener("input", renderWalkthrough);
    });

    syncControlsForArch();
    window.addEventListener("resize", renderWalkthrough, { passive: true });
    window.addEventListener("lbdl:themechange", renderWalkthrough);
    renderWalkthrough();
  }
})();
