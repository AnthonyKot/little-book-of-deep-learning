(() => {
  /* ======================================================================
     WIDGET 1: GPU Batching & Arithmetic Intensity (Roofline) Simulator
     ====================================================================== */
  const roofCanvas = document.getElementById("roofline-canvas");
  if (roofCanvas) {
    const ctx = roofCanvas.getContext("2d");
    const ctrlB = document.getElementById("ctrl-batch");
    const ctrlDim = document.getElementById("ctrl-dim");
    const btnFp32 = document.getElementById("btn-fp32");
    const btnFp16 = document.getElementById("btn-fp16");

    const valB = document.getElementById("val-batch");
    const valDim = document.getElementById("val-dim");

    const metIntensity = document.getElementById("met-intensity");
    const metTime = document.getElementById("met-time");
    const metThroughput = document.getElementById("met-throughput");
    const metBound = document.getElementById("met-bound");

    // Representative data-center GPU profile (A100-class):
    // HBM bandwidth ~ 1.6 TB/s; Peak FP32 ~ 20 TFLOP/s (non-tensor) / Tensor FP16 ~ 160 TFLOP/s effective
    const HBM_BW_BYTES_PER_SEC = 1.6e12; // 1.6 TB/s
    let bytesPerElem = 2; // Default FP16 (2 bytes)

    function getPeakFlops() {
      return bytesPerElem === 2 ? 1.5e14 : 3.0e13; // 150 TFLOP/s FP16 vs 30 TFLOP/s FP32
    }

    function computeStats(B, D) {
      // Linear layer Y = X W^T with W in R^{D x D}, X in R^{B x D}, Y in R^{B x D}
      const flops = 2 * B * D * D;
      const weightBytes = D * D * bytesPerElem;
      const actBytes = 2 * B * D * bytesPerElem; // read X + write Y
      const totalBytes = weightBytes + actBytes;
      const intensity = flops / totalBytes; // FLOPs / byte

      const peakFlops = getPeakFlops();
      const ridgePoint = peakFlops / HBM_BW_BYTES_PER_SEC;
      const attainableFlopsPerSec = Math.min(peakFlops, intensity * HBM_BW_BYTES_PER_SEC);

      // Fixed kernel launch latency ~ 8 microseconds + max(memory time, compute time)
      const launchOverheadSec = 8e-6;
      const memoryTimeSec = totalBytes / HBM_BW_BYTES_PER_SEC;
      const computeTimeSec = flops / peakFlops;
      const wallTimeSec = launchOverheadSec + Math.max(memoryTimeSec, computeTimeSec);

      return {
        flops,
        totalBytes,
        weightBytes,
        actBytes,
        intensity,
        ridgePoint,
        peakFlops,
        attainableFlopsPerSec,
        wallTimeMs: wallTimeSec * 1000,
        samplesPerSec: B / wallTimeSec,
        utilizationPct: (attainableFlopsPerSec / peakFlops) * 100,
      };
    }

    function readColors() {
      const cs = getComputedStyle(document.documentElement);
      return {
        grid: cs.getPropertyValue("--border-subtle").trim() || "#e4dfd5",
        axis: cs.getPropertyValue("--border-strong").trim() || "#cbc4b5",
        text: cs.getPropertyValue("--text-secondary").trim() || "#57534a",
        muted: cs.getPropertyValue("--text-muted").trim() || "#787368",
        accent: cs.getPropertyValue("--accent").trim() || "#1d4ed8",
        warm: cs.getPropertyValue("--accent-warm").trim() || "#b91c1c",
        green: cs.getPropertyValue("--accent-green").trim() || "#15803d",
      };
    }

    function renderRoofline() {
      const B = Number(ctrlB.value);
      const D = Number(ctrlDim.value);
      valB.textContent = String(B);
      valDim.textContent = `${D} × ${D}`;

      const cur = computeStats(B, D);
      const single = computeStats(1, D);

      metIntensity.textContent = `${cur.intensity.toFixed(1)} FLOP/B`;
      metTime.textContent = `${cur.wallTimeMs.toFixed(3)} ms (${(cur.wallTimeMs / single.wallTimeMs).toFixed(1)}× B=1)`;
      metThroughput.textContent =
        cur.samplesPerSec >= 1e6
          ? `${(cur.samplesPerSec / 1e6).toFixed(2)}M / s`
          : `${Math.round(cur.samplesPerSec).toLocaleString()} / s`;

      if (cur.intensity < cur.ridgePoint * 0.92) {
        metBound.textContent = `Memory-Bound (${cur.utilizationPct.toFixed(0)}% ALU)`;
        metBound.style.color = "var(--accent-amber)";
      } else {
        metBound.textContent = `Compute-Bound (${cur.utilizationPct.toFixed(0)}% ALU)`;
        metBound.style.color = "var(--accent-green)";
      }

      // Draw log-log Roofline plot
      const rect = roofCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(180, Math.floor(rect.height));
      if (roofCanvas.width !== Math.floor(width * dpr) || roofCanvas.height !== Math.floor(height * dpr)) {
        roofCanvas.width = Math.floor(width * dpr);
        roofCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readColors();
      const padL = 56;
      const padR = 24;
      const padT = 24;
      const padB = 34;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      // Log10 ranges: x = Arithmetic Intensity [0.25 .. 1000] FLOP/B, y = Perf [0.3 .. 300] TFLOP/s
      const logXMin = Math.log10(0.25);
      const logXMax = Math.log10(800);
      const logYMin = Math.log10(0.3);
      const logYMax = Math.log10(260);

      const toX = (ai) => padL + ((Math.log10(Math.max(0.25, ai)) - logXMin) / (logXMax - logXMin)) * plotW;
      const toY = (tflops) =>
        padT + (1 - (Math.log10(Math.max(0.3, tflops)) - logYMin) / (logYMax - logYMin)) * plotH;

      // Grid lines
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;

      for (const xTick of [0.5, 1, 5, 10, 50, 100, 500]) {
        const x = toX(xTick);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, height - padB);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(String(xTick), x, height - padB + 15);
      }

      for (const yTick of [1, 5, 10, 50, 150]) {
        const y = toY(yTick);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(width - padR, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(`${yTick}T`, padL - 7, y + 4);
      }

      ctx.textAlign = "center";
      ctx.fillStyle = colors.text;
      ctx.fillText("Arithmetic Intensity (FLOPs per Byte moved from GPU VRAM)", padL + plotW / 2, height - 4);

      // Ridge vertical dashed line
      const peakT = cur.peakFlops / 1e12;
      const ridgeX = toX(cur.ridgePoint);
      const ridgeY = toY(peakT);

      ctx.strokeStyle = colors.axis;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ridgeX, ridgeY);
      ctx.lineTo(ridgeX, height - padB);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw Roofline ceiling (Memory bandwidth slope -> Peak compute ceiling)
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      const startAI = 0.25;
      const startT = (startAI * HBM_BW_BYTES_PER_SEC) / 1e12;
      ctx.moveTo(toX(startAI), toY(startT));
      ctx.lineTo(ridgeX, ridgeY);
      ctx.lineTo(toX(800), ridgeY);
      ctx.stroke();

      // Labels for the two regimes
      ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.accent;
      ctx.textAlign = "left";
      ctx.fillText("Memory-Bandwidth Ceiling (1.6 TB/s)", padL + 10, padT + 16);
      ctx.textAlign = "right";
      ctx.fillText(`Peak Compute Ceiling (${peakT.toFixed(0)} TFLOP/s)`, width - padR - 6, ridgeY - 8);

      // Reference dot for B = 1
      const b1T = single.attainableFlopsPerSec / 1e12;
      ctx.fillStyle = colors.muted;
      ctx.beginPath();
      ctx.arc(toX(single.intensity), toY(b1T), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.textAlign = "left";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText("B=1", toX(single.intensity) + 7, toY(b1T) + 4);

      // Current operating dot for selected B
      const curT = cur.attainableFlopsPerSec / 1e12;
      ctx.fillStyle = colors.warm;
      ctx.beginPath();
      ctx.arc(toX(cur.intensity), toY(curT), 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "700 12px system-ui, sans-serif";
      ctx.fillText(`B=${B}`, toX(cur.intensity) + 9, toY(curT) + 4);
    }

    btnFp16.addEventListener("click", () => {
      bytesPerElem = 2;
      btnFp16.setAttribute("aria-pressed", "true");
      btnFp32.setAttribute("aria-pressed", "false");
      renderRoofline();
    });

    btnFp32.addEventListener("click", () => {
      bytesPerElem = 4;
      btnFp32.setAttribute("aria-pressed", "true");
      btnFp16.setAttribute("aria-pressed", "false");
      renderRoofline();
    });

    ctrlB.addEventListener("input", renderRoofline);
    ctrlDim.addEventListener("input", renderRoofline);
    window.addEventListener("resize", renderRoofline, { passive: true });
    window.addEventListener("lbdl:themechange", renderRoofline);
    renderRoofline();
  }

  /* ======================================================================
     WIDGET 2: Zero-Copy Tensor View & Stride Inspector
     ====================================================================== */
  const gridEl = document.getElementById("tensor-2d-grid");
  const memStripEl = document.getElementById("memory-strip");
  const formulaEl = document.getElementById("stride-formula");
  const metaShape = document.getElementById("meta-shape");
  const metaStrides = document.getElementById("meta-strides");
  const metaOffset = document.getElementById("meta-offset");
  const metaContig = document.getElementById("meta-contig");

  if (gridEl && memStripEl) {
    // Physical 1D storage buffer (never copied or mutated by view operations!)
    const STORAGE = ["a₀", "a₁", "a₂", "a₃", "b₀", "b₁", "b₂", "b₃", "c₀", "c₁", "c₂", "c₃"];

    const VIEWS = {
      base: {
        shape: [3, 4],
        strides: [4, 1],
        offset: 0,
        contiguous: "Yes (row-major)",
        desc: "Base 3×4 tensor X",
      },
      transpose: {
        shape: [4, 3],
        strides: [1, 4],
        offset: 0,
        contiguous: "No (strides swapped, 0 copies!)",
        desc: "X.transpose(0, 1)",
      },
      reshape: {
        shape: [2, 6],
        strides: [6, 1],
        offset: 0,
        contiguous: "Yes (0 copies!)",
        desc: "X.reshape(2, 6)",
      },
      slice: {
        shape: [2, 2],
        strides: [4, 1],
        offset: 5,
        contiguous: "No (row jump = 4, 0 copies!)",
        desc: "X[1:3, 1:3] window",
      },
      broadcast: {
        shape: [3, 4],
        strides: [0, 1],
        offset: 0,
        contiguous: "Virtual (stride₀ = 0 reuses row 0!)",
        desc: "X[0:1, :].expand(3, 4)",
      },
    };

    let currentViewKey = "base";
    let activeCoord = [0, 0];

    const viewBtns = Array.from(document.querySelectorAll("[data-view]"));

    function renderStrideExplorer() {
      const view = VIEWS[currentViewKey];
      const [rows, cols] = view.shape;
      const [s0, s1] = view.strides;

      // Clamp activeCoord if shape shrunk
      const r = Math.min(activeCoord[0], rows - 1);
      const c = Math.min(activeCoord[1], cols - 1);
      activeCoord = [r, c];

      const activeAddr = view.offset + r * s0 + c * s1;

      metaShape.textContent = `[${rows}, ${cols}]`;
      metaStrides.textContent = `(${s0}, ${s1})`;
      metaOffset.textContent = String(view.offset);
      metaContig.textContent = view.contiguous;

      // Collect all physical addresses touched by this view
      const touched = new Set();
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          touched.add(view.offset + i * s0 + j * s1);
        }
      }

      // Render 2D logical tensor cells
      gridEl.style.gridTemplateColumns = `repeat(${cols}, minmax(3.1rem, auto))`;
      gridEl.replaceChildren();

      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const addr = view.offset + i * s0 + j * s1;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "tensor-cell";
          if (i === r && j === c) btn.dataset.active = "true";

          const valSpan = document.createElement("span");
          valSpan.textContent = STORAGE[addr];

          const coordSpan = document.createElement("span");
          coordSpan.className = "tensor-cell__coord";
          coordSpan.textContent = `[${i},${j}]`;

          btn.append(valSpan, coordSpan);
          btn.addEventListener("mouseenter", () => {
            activeCoord = [i, j];
            renderStrideExplorer();
          });
          btn.addEventListener("click", () => {
            activeCoord = [i, j];
            renderStrideExplorer();
          });
          gridEl.appendChild(btn);
        }
      }

      // Render 1D flat physical storage strip
      memStripEl.replaceChildren();
      for (let addr = 0; addr < STORAGE.length; addr++) {
        const slot = document.createElement("div");
        slot.className = "mem-slot";
        if (touched.has(addr)) slot.dataset.inView = "true";
        if (addr === activeAddr) slot.dataset.active = "true";

        const addrSpan = document.createElement("span");
        addrSpan.className = "mem-slot__addr";
        addrSpan.textContent = `@${addr}`;

        const valSpan = document.createElement("span");
        valSpan.textContent = STORAGE[addr];

        slot.append(addrSpan, valSpan);
        memStripEl.appendChild(slot);
      }

      formulaEl.textContent = `${view.desc}[${r}, ${c}]  →  storage[offset + ${r}·stride₀ + ${c}·stride₁] = storage[${view.offset} + ${r}×${s0} + ${c}×${s1}] = storage[@${activeAddr}] = "${STORAGE[activeAddr]}"`;
    }

    for (const btn of viewBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.view;
        if (VIEWS[key]) {
          currentViewKey = key;
          for (const b of viewBtns) {
            b.setAttribute("aria-pressed", b.dataset.view === key ? "true" : "false");
          }
          renderStrideExplorer();
        }
      });
    }

    renderStrideExplorer();
  }
})();
