(() => {
  function readThemePalette() {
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
    };
  }

  /* ======================================================================
     WIDGET 1: Sequential O(T) Recurrence vs. Parallel O(log T) Prefix Scan
     ====================================================================== */
  const scanCanvas = document.getElementById("scan-canvas");
  if (scanCanvas) {
    const ctx = scanCanvas.getContext("2d");
    const modeBtns = Array.from(document.querySelectorAll("[data-scan-mode]"));
    const playBtn = document.getElementById("btn-scan-play");
    const ctrlSeqLen = document.getElementById("ctrl-seq-len");
    const ctrlStep = document.getElementById("ctrl-scan-step");
    const valSeqLen = document.getElementById("val-seq-len");
    const valStep = document.getElementById("val-scan-step");

    const metDepth = document.getElementById("met-scan-depth");
    const metSpeedup = document.getElementById("met-scan-speedup");
    const metProgress = document.getElementById("met-scan-progress");
    const metInspected = document.getElementById("met-scan-inspected");

    const SEQ_SIZES = [8, 16, 32];
    let mode = "scan"; // "scan" | "rnn" | "conv"
    let T = 16;
    let currentStep = 4;
    let animTimer = null;
    let hitNodes = [];
    let hoveredNode = null;

    function getMaxSteps(m, len) {
      if (m === "rnn") return len;
      if (m === "conv") return 1;
      return Math.round(Math.log2(len));
    }

    function syncControls(resetToFull = false) {
      T = SEQ_SIZES[Number(ctrlSeqLen.value)] || 16;
      const maxSteps = getMaxSteps(mode, T);
      ctrlStep.max = String(maxSteps);
      if (resetToFull || currentStep > maxSteps) {
        currentStep = maxSteps;
      }
      ctrlStep.value = String(currentStep);
      valSeqLen.textContent = `T = ${T}`;
      valStep.textContent = `Cycle ${currentStep} / ${maxSteps}`;

      if (mode === "rnn") {
        metDepth.textContent = `${T} serial steps`;
        metSpeedup.textContent = `1.0× baseline (O(T) bottleneck)`;
      } else if (mode === "scan") {
        metDepth.textContent = `${maxSteps} parallel stages`;
        const ratio = (T / maxSteps).toFixed(1);
        metSpeedup.textContent = `${ratio}× (at T=1024 → 102.4×)`;
      } else {
        metDepth.textContent = `1 parallel stage`;
        metSpeedup.textContent = `${T}.0× (FFT / parallel conv)`;
      }
      metProgress.textContent = `${currentStep} / ${maxSteps} cycles`;
    }

    function stopAnim() {
      if (animTimer !== null) {
        clearInterval(animTimer);
        animTimer = null;
        if (playBtn) playBtn.textContent = "▶ Animate Clock Cycles";
      }
    }

    function renderScan() {
      const rect = scanCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(210, Math.floor(rect.height));
      if (
        scanCanvas.width !== Math.floor(width * dpr) ||
        scanCanvas.height !== Math.floor(height * dpr)
      ) {
        scanCanvas.width = Math.floor(width * dpr);
        scanCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const c = readThemePalette();
      const maxSteps = getMaxSteps(mode, T);
      const padL = 76;
      const padR = 22;
      const padT = 30;
      const padB = 28;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      const colX = (idx) => padL + ((idx + 0.5) / T) * plotW;
      const nodeR = T === 32 ? 5.2 : T === 16 ? 7.5 : 9.5;
      hitNodes = [];

      // Header row: Input tokens (A_t, b_t) or x_t
      ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = c.muted;
      ctx.textAlign = "right";
      ctx.fillText("Inputs", padL - 10, padT + 4);

      for (let i = 0; i < T; i++) {
        const x = colX(i);
        ctx.fillStyle = c.surface;
        ctx.strokeStyle = c.border;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(x, padT, nodeR * 0.85, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        if (T <= 16 || i % 2 === 0) {
          ctx.fillStyle = c.secondary;
          ctx.textAlign = "center";
          ctx.font = T === 32 ? "9px ui-monospace, monospace" : "10px ui-monospace, monospace";
          ctx.fillText(`x${i + 1}`, x, padT - 11);
        }
      }

      if (mode === "scan") {
        // Hillis-Steele Parallel Associative Prefix Scan: log2(T) levels
        const levels = maxSteps;
        const rowY = (lvl) => padT + ((lvl + 0.35) / (levels + 0.65)) * plotH;

        for (let lvl = 1; lvl <= levels; lvl++) {
          const y = rowY(lvl);
          const prevY = lvl === 1 ? padT : rowY(lvl - 1);
          const stride = 1 << (lvl - 1);
          const isDone = lvl < currentStep;
          const isCurrent = lvl === currentStep;

          // Row band & label
          if (isCurrent) {
            ctx.fillStyle = c.accentSoft;
            ctx.globalAlpha = 0.35;
            ctx.fillRect(8, y - 14, width - 16, 28);
            ctx.globalAlpha = 1;
          }

          ctx.textAlign = "right";
          ctx.font = isCurrent
            ? "700 11px system-ui, -apple-system, sans-serif"
            : "500 10.5px system-ui, -apple-system, sans-serif";
          ctx.fillStyle = isCurrent ? c.accent : isDone ? c.secondary : c.muted;
          ctx.fillText(`Cycle ${lvl}`, padL - 10, y + 4);

          for (let i = 0; i < T; i++) {
            const x = colX(i);
            const combinesLeft = i >= stride;
            const activeEdge = lvl <= currentStep;

            // Vertical pass-through wire
            ctx.strokeStyle = activeEdge ? (combinesLeft ? c.accent : c.green) : c.grid;
            ctx.lineWidth = isCurrent && combinesLeft ? 1.8 : 1.15;
            ctx.beginPath();
            ctx.moveTo(x, prevY + nodeR * 0.8);
            ctx.lineTo(x, y - nodeR * 0.8);
            ctx.stroke();

            // Associative partner wire from i - stride
            if (combinesLeft) {
              const partnerX = colX(i - stride);
              ctx.strokeStyle = isCurrent ? c.warm : activeEdge ? c.accent : c.grid;
              ctx.lineWidth = isCurrent ? 1.9 : 1.15;
              ctx.beginPath();
              ctx.moveTo(partnerX, prevY + nodeR * 0.75);
              ctx.bezierCurveTo(
                partnerX,
                (prevY + y) * 0.5,
                x,
                (prevY + y) * 0.5,
                x,
                y - nodeR * 0.8
              );
              ctx.stroke();
            }

            const spanLen = Math.min(i + 1, 1 << lvl);
            const spanStart = i + 1 - spanLen + 1;
            const spanEnd = i + 1;

            ctx.beginPath();
            ctx.arc(x, y, nodeR, 0, Math.PI * 2);
            if (isCurrent && combinesLeft) {
              ctx.fillStyle = c.warm;
              ctx.strokeStyle = c.warm;
            } else if (activeEdge) {
              ctx.fillStyle = spanStart === 1 ? c.green : c.accent;
              ctx.strokeStyle = spanStart === 1 ? c.green : c.accent;
            } else {
              ctx.fillStyle = c.elevated;
              ctx.strokeStyle = c.border;
            }
            ctx.lineWidth = 1.4;
            ctx.fill();
            ctx.stroke();

            hitNodes.push({
              x,
              y,
              r: nodeR + 4,
              label:
                spanStart === spanEnd
                  ? `Cycle ${lvl}, pos ${spanEnd}: single step (A_${spanEnd}, b_${spanEnd})`
                  : `Cycle ${lvl}, pos ${spanEnd}: composed (A_${spanEnd}:${spanStart}, b_${spanEnd}:${spanStart}) ${
                      spanStart === 1 ? "✓ exact h_" + spanEnd : ""
                    }`,
            });
          }
        }
      } else if (mode === "rnn") {
        // Sequential O(T) staircase: one step per clock cycle!
        const rowY = (step) => padT + ((step + 0.3) / (T + 0.6)) * plotH;

        ctx.fillStyle = c.muted;
        ctx.font = "10.5px system-ui, sans-serif";
        ctx.textAlign = "right";
        ctx.fillText("Cycle 1", padL - 10, rowY(1) + 4);
        ctx.fillText(`Cycle ${Math.ceil(T / 2)}`, padL - 10, rowY(Math.ceil(T / 2)) + 4);
        ctx.fillText(`Cycle ${T}`, padL - 10, rowY(T) + 4);

        for (let s = 1; s <= T; s++) {
          const i = s - 1;
          const x = colX(i);
          const y = rowY(s);
          const active = s <= currentStep;
          const isCurrent = s === currentStep;

          if (isCurrent) {
            ctx.fillStyle = c.warmSoft;
            ctx.globalAlpha = 0.45;
            ctx.fillRect(8, y - 9, width - 16, 18);
            ctx.globalAlpha = 1;
          }

          // Vertical input drop from x_s
          ctx.strokeStyle = active ? c.border : c.grid;
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x, padT + nodeR * 0.85);
          ctx.lineTo(x, y - nodeR * 0.85);
          ctx.stroke();
          ctx.setLineDash([]);

          // Serial dependency arrow from h_{s-1} -> h_s
          if (s > 1) {
            const prevX = colX(i - 1);
            const prevY = rowY(s - 1);
            ctx.strokeStyle = isCurrent ? c.warm : active ? c.accent : c.grid;
            ctx.lineWidth = isCurrent ? 2.2 : 1.5;
            ctx.beginPath();
            ctx.moveTo(prevX + nodeR * 0.7, prevY + nodeR * 0.5);
            ctx.lineTo(x - nodeR * 0.7, y - nodeR * 0.5);
            ctx.stroke();
          }

          const r = Math.max(4.2, nodeR * 0.82);
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fillStyle = isCurrent ? c.warm : active ? c.accent : c.elevated;
          ctx.strokeStyle = isCurrent ? c.warm : active ? c.accent : c.border;
          ctx.lineWidth = 1.3;
          ctx.fill();
          ctx.stroke();

          hitNodes.push({
            x,
            y,
            r: r + 5,
            label: `Cycle ${s}/${T}: h_${s} = tanh(W_h h_${s - 1} + W_x x_${s}) — ${
              T - 1
            } other token slots wait!`,
          });
        }
      } else {
        // Time-invariant S4 / Global Convolution: O(1) parallel depth
        const midY = padT + plotH * 0.42;
        const outY = padT + plotH * 0.82;
        const active = currentStep >= 1;

        if (active) {
          ctx.fillStyle = c.greenSoft;
          ctx.globalAlpha = 0.35;
          ctx.fillRect(8, outY - 18, width - 16, 36);
          ctx.globalAlpha = 1;
        }

        ctx.textAlign = "right";
        ctx.font = "700 11px system-ui, sans-serif";
        ctx.fillStyle = active ? c.green : c.muted;
        ctx.fillText("Cycle 1", padL - 10, outY + 4);

        // Kernel banner in middle
        ctx.fillStyle = c.surface;
        ctx.strokeStyle = active ? c.accent : c.border;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.roundRect(padL, midY - 16, plotW, 32, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = c.primary;
        ctx.font = "600 11.5px ui-monospace, SFMono-Regular, monospace";
        ctx.textAlign = "center";
        ctx.fillText(
          `Precomputed Time-Invariant Kernel K = (B, AB, A²B, …, A^(${T - 1})B)  →  Parallel FFT / GEMM`,
          padL + plotW / 2,
          midY + 4
        );

        for (let i = 0; i < T; i++) {
          const x = colX(i);
          ctx.strokeStyle = active ? c.green : c.grid;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(x, padT + nodeR * 0.85);
          ctx.lineTo(x, midY - 16);
          ctx.moveTo(x, midY + 16);
          ctx.lineTo(x, outY - nodeR);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(x, outY, nodeR, 0, Math.PI * 2);
          ctx.fillStyle = active ? c.green : c.elevated;
          ctx.strokeStyle = active ? c.green : c.border;
          ctx.fill();
          ctx.stroke();

          hitNodes.push({
            x,
            y: outY,
            r: nodeR + 5,
            label: `Cycle 1/1: h_${i + 1} = Σ_{k=0..${i}} A^k B x_${i + 1 - k} computed in parallel`,
          });
        }
      }

      // Highlight hovered node ring if present
      if (hoveredNode) {
        ctx.strokeStyle = c.amber;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(hoveredNode.x, hoveredNode.y, hoveredNode.r, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Footer caption inside canvas
      ctx.fillStyle = c.muted;
      ctx.font = "11px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      const footerMsg =
        mode === "scan"
          ? "Green = complete prefix from x₁; Red = parallel associative merges executing on the active clock cycle"
          : mode === "rnn"
            ? "Non-linear tanh blocks associative pairing: GPU must step 1 → 2 → … → T sequentially"
            : "Fixed (A, B) reduces recurrence to causal 1D convolution across all T tokens at once";
      ctx.fillText(footerMsg, padL + plotW / 2, height - 7);
    }

    for (const btn of modeBtns) {
      btn.addEventListener("click", () => {
        stopAnim();
        mode = btn.dataset.scanMode;
        for (const b of modeBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        hoveredNode = null;
        metInspected.textContent = "Hover a node to inspect";
        syncControls(true);
        renderScan();
      });
    }

    ctrlSeqLen.addEventListener("input", () => {
      stopAnim();
      hoveredNode = null;
      syncControls(true);
      renderScan();
    });

    ctrlStep.addEventListener("input", () => {
      stopAnim();
      currentStep = Number(ctrlStep.value);
      syncControls(false);
      renderScan();
    });

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (animTimer !== null) {
          stopAnim();
          return;
        }
        const maxSteps = getMaxSteps(mode, T);
        currentStep = 0;
        syncControls(false);
        renderScan();
        playBtn.textContent = "⏸ Pause";

        const intervalMs = mode === "rnn" && T === 32 ? 130 : 380;
        animTimer = setInterval(() => {
          const limit = getMaxSteps(mode, T);
          if (currentStep < limit) {
            currentStep += 1;
            syncControls(false);
            renderScan();
          } else {
            stopAnim();
          }
        }, intervalMs);
      });
    }

    scanCanvas.addEventListener("mousemove", (ev) => {
      const rect = scanCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let found = null;
      for (const n of hitNodes) {
        const dx = mx - n.x;
        const dy = my - n.y;
        if (dx * dx + dy * dy <= n.r * n.r) {
          found = n;
          break;
        }
      }
      if (found !== hoveredNode) {
        hoveredNode = found;
        metInspected.textContent = found ? found.label : "Hover a node to inspect";
        renderScan();
      }
    });

    scanCanvas.addEventListener("mouseleave", () => {
      if (hoveredNode) {
        hoveredNode = null;
        metInspected.textContent = "Hover a node to inspect";
        renderScan();
      }
    });

    window.addEventListener("resize", renderScan, { passive: true });
    window.addEventListener("lbdl:themechange", renderScan);
    syncControls(true);
    renderScan();
  }

  /* ======================================================================
     WIDGET 2: Graph Neural Network Message-Passing & Over-Smoothing Lab
     ====================================================================== */
  const gnnCanvas = document.getElementById("gnn-canvas");
  if (gnnCanvas) {
    const ctx = gnnCanvas.getContext("2d");
    const graphBtns = Array.from(document.querySelectorAll("[data-gnn-graph]"));
    const opBtns = Array.from(document.querySelectorAll("[data-gnn-op]"));
    const btnSignal = document.getElementById("btn-gnn-signal");
    const btnStep = document.getElementById("btn-gnn-step");
    const ctrlDepth = document.getElementById("ctrl-gnn-depth");
    const valDepth = document.getElementById("val-gnn-depth");

    const metNode = document.getElementById("met-gnn-node");
    const metReach = document.getElementById("met-gnn-reach");
    const metStd = document.getElementById("met-gnn-std");
    const metRegime = document.getElementById("met-gnn-regime");

    const GRAPHS = {
      barbell: {
        nodes: [
          { x: 0.14, y: 0.28, label: "v₀", group: 0 },
          { x: 0.28, y: 0.18, label: "v₁", group: 0 },
          { x: 0.12, y: 0.64, label: "v₂", group: 0 },
          { x: 0.28, y: 0.76, label: "v₃", group: 0 },
          { x: 0.37, y: 0.48, label: "v₄", group: 0 },
          { x: 0.63, y: 0.48, label: "v₅", group: 1 },
          { x: 0.72, y: 0.18, label: "v₆", group: 1 },
          { x: 0.88, y: 0.28, label: "v₇", group: 1 },
          { x: 0.72, y: 0.76, label: "v₈", group: 1 },
          { x: 0.88, y: 0.64, label: "v₉", group: 1 },
        ],
        edges: [
          [0, 1], [0, 2], [0, 4], [1, 4], [2, 3], [2, 4], [3, 4], [1, 3],
          [4, 5], // Bridge between the two communities
          [5, 6], [5, 8], [5, 7], [6, 7], [7, 9], [8, 9], [5, 9], [6, 8],
        ],
      },
      molecule: {
        nodes: [
          // 6-membered aromatic ring + 4-atom sidechain (10 vertices)
          { x: 0.16, y: 0.50, label: "C₀", group: 0 },
          { x: 0.26, y: 0.24, label: "C₁", group: 0 },
          { x: 0.44, y: 0.24, label: "C₂", group: 0 },
          { x: 0.54, y: 0.50, label: "C₃", group: 0 },
          { x: 0.44, y: 0.76, label: "C₄", group: 0 },
          { x: 0.26, y: 0.76, label: "C₅", group: 0 },
          { x: 0.70, y: 0.50, label: "C₆", group: 1 },
          { x: 0.80, y: 0.27, label: "O₇", group: 1 },
          { x: 0.82, y: 0.72, label: "N₈", group: 1 },
          { x: 0.93, y: 0.52, label: "C₉", group: 1 },
        ],
        edges: [
          [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
          [3, 6], [6, 7], [6, 8], [8, 9],
        ],
      },
      mesh: {
        nodes: [
          { x: 0.15, y: 0.24, label: "m₀", group: 0 },
          { x: 0.42, y: 0.20, label: "m₁", group: 0 },
          { x: 0.70, y: 0.23, label: "m₂", group: 1 },
          { x: 0.26, y: 0.50, label: "m₃", group: 0 },
          { x: 0.54, y: 0.48, label: "m₄", group: 0 },
          { x: 0.84, y: 0.48, label: "m₅", group: 1 },
          { x: 0.15, y: 0.77, label: "m₆", group: 0 },
          { x: 0.43, y: 0.78, label: "m₇", group: 1 },
          { x: 0.72, y: 0.77, label: "m₈", group: 1 },
          { x: 0.91, y: 0.75, label: "m₉", group: 1 },
        ],
        edges: [
          [0, 1], [1, 2], [0, 3], [1, 3], [1, 4], [2, 4], [2, 5],
          [3, 4], [4, 5], [3, 6], [3, 7], [4, 7], [4, 8], [5, 8], [5, 9],
          [6, 7], [7, 8], [8, 9],
        ],
      },
    };

    let currentGraphKey = "barbell";
    let opMode = "mean"; // "mean" | "sym" | "res"
    let bipolarSignal = false; // false = single impulse at selectedNode; true = +1/-1 communities
    let selectedNode = 0;
    const MAX_DEPTH = 16;
    let renderedPositions = [];

    function buildAdj(graph) {
      const N = graph.nodes.length;
      const adj = Array.from({ length: N }, () => []);
      for (const [u, v] of graph.edges) {
        adj[u].push(v);
        adj[v].push(u);
      }
      return adj;
    }

    function shortestHops(adj, src) {
      const dist = Array(adj.length).fill(Infinity);
      dist[src] = 0;
      const q = [src];
      while (q.length > 0) {
        const u = q.shift();
        for (const v of adj[u]) {
          if (dist[v] === Infinity) {
            dist[v] = dist[u] + 1;
            q.push(v);
          }
        }
      }
      return dist;
    }

    function simulateLayers(graph, adj) {
      const N = graph.nodes.length;
      let h0 = Array(N).fill(0);
      if (bipolarSignal) {
        h0 = graph.nodes.map((n) => (n.group === 0 ? 1.0 : -1.0));
      } else {
        h0[selectedNode] = 1.0;
      }

      const history = [h0.slice()];
      // Self-loop degree deg_tilde = deg(v) + 1
      const degTilde = adj.map((nb) => nb.length + 1);

      let cur = h0.slice();
      for (let d = 1; d <= MAX_DEPTH; d++) {
        const next = Array(N).fill(0);
        for (let v = 0; v < N; v++) {
          if (opMode === "mean") {
            let sum = cur[v];
            for (const u of adj[v]) sum += cur[u];
            next[v] = sum / degTilde[v];
          } else if (opMode === "sym") {
            let sum = cur[v] / degTilde[v];
            for (const u of adj[v]) {
              sum += cur[u] / Math.sqrt(degTilde[v] * degTilde[u]);
            }
            next[v] = sum;
          } else {
            // Residual skip with initial features h^(0): (1 - alpha) MP(h^(d)) + alpha h^(0)
            const alpha = 0.22;
            let mp = cur[v];
            for (const u of adj[v]) mp += cur[u];
            mp /= degTilde[v];
            next[v] = (1 - alpha) * mp + alpha * h0[v];
          }
        }
        cur = next;
        history.push(cur);
      }
      return history;
    }

    function computeStd(arr) {
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const variance = arr.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / arr.length;
      return Math.sqrt(variance);
    }

    function renderGNN() {
      const depth = Number(ctrlDepth.value);
      valDepth.textContent = depth === 0 ? "d = 0 (raw input)" : `d = ${depth} ${depth === 1 ? "layer" : "layers"}`;

      const graph = GRAPHS[currentGraphKey];
      const N = graph.nodes.length;
      if (selectedNode >= N) selectedNode = 0;

      const adj = buildAdj(graph);
      const hops = shortestHops(adj, selectedNode);
      const history = simulateLayers(graph, adj);
      const curH = history[depth];
      const stdSeries = history.map(computeStd);
      const curStd = stdSeries[depth];
      const initStd = Math.max(1e-6, stdSeries[0]);

      // Update metrics
      const reachedCount = bipolarSignal
        ? N
        : hops.filter((dist) => dist <= depth).length;
      metNode.textContent = bipolarSignal
        ? "Two Communities (+1 / −1)"
        : `${graph.nodes[selectedNode].label} (deg = ${adj[selectedNode].length})`;
      metReach.textContent = bipolarSignal
        ? `All ${N} vertices active`
        : `${reachedCount} / ${N} vertices (${depth}-hop ball)`;
      metStd.textContent = `σ = ${curStd.toFixed(3)} (${((curStd / initStd) * 100).toFixed(0)}% of d=0)`;

      const relStd = curStd / initStd;
      if (depth === 0) {
        metRegime.textContent = "Isolated Vertex Features (0-hop)";
        metRegime.style.color = "var(--text-primary)";
      } else if (relStd < 0.14) {
        metRegime.textContent = "Over-Smoothed! Nodes indistinguishable";
        metRegime.style.color = "var(--accent-warm)";
      } else if (depth <= 3) {
        metRegime.textContent = `${depth}-Hop Local Structural Context`;
        metRegime.style.color = "var(--accent-green)";
      } else {
        metRegime.textContent = opMode === "res" ? "Anchored Deep Context (Skip Active)" : "Global Diffusion Mixing";
        metRegime.style.color = "var(--accent)";
      }

      // Setup canvas
      const rect = gnnCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(220, Math.floor(rect.height));
      if (
        gnnCanvas.width !== Math.floor(width * dpr) ||
        gnnCanvas.height !== Math.floor(height * dpr)
      ) {
        gnnCanvas.width = Math.floor(width * dpr);
        gnnCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const c = readThemePalette();
      const splitX = Math.floor(width * 0.6);

      // Divider between graph pane (left) and over-smoothing chart (right)
      ctx.strokeStyle = c.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(splitX, 14);
      ctx.lineTo(splitX, height - 14);
      ctx.stroke();

      // LEFT PANE: Graph visualization
      const gPadX = 24;
      const gPadY = 28;
      const gW = splitX - gPadX * 2;
      const gH = height - gPadY * 2 - 10;

      renderedPositions = graph.nodes.map((n) => ({
        x: gPadX + n.x * gW,
        y: gPadY + n.y * gH,
      }));

      ctx.font = "600 11px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = c.secondary;
      ctx.textAlign = "left";
      ctx.fillText("Click any vertex to move signal source", 14, 18);

      // Draw edges
      for (const [u, v] of graph.edges) {
        const pu = renderedPositions[u];
        const pv = renderedPositions[v];
        const activeEdge =
          bipolarSignal
            ? depth >= 1
            : Math.min(hops[u], hops[v]) < depth && Math.max(hops[u], hops[v]) <= depth;

        ctx.strokeStyle = activeEdge ? c.accent : c.border;
        ctx.globalAlpha = activeEdge ? 0.85 : 0.45;
        ctx.lineWidth = activeEdge ? 2.3 : 1.3;
        ctx.beginPath();
        ctx.moveTo(pu.x, pu.y);
        ctx.lineTo(pv.x, pv.y);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      // Draw vertices
      const maxAbs = Math.max(0.25, ...curH.map((v) => Math.abs(v)));
      const nodeRadius = Math.max(13, Math.min(18, Math.floor(width / 42)));

      for (let i = 0; i < N; i++) {
        const pos = renderedPositions[i];
        const val = curH[i];
        const norm = Math.min(1, Math.abs(val) / maxAbs);

        // Selected halo
        if (!bipolarSignal && i === selectedNode) {
          ctx.strokeStyle = c.amber;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, nodeRadius + 4.5, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Base fill
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
        ctx.fillStyle = c.elevated;
        ctx.fill();

        // Activation overlay
        if (Math.abs(val) > 0.002) {
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
          ctx.fillStyle = val >= 0 ? c.accent : c.warm;
          ctx.globalAlpha = 0.14 + 0.72 * norm;
          ctx.fill();
          ctx.globalAlpha = 1;
        }

        ctx.strokeStyle =
          Math.abs(val) > 0.005 ? (val >= 0 ? c.accent : c.warm) : c.border;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
        ctx.stroke();

        // Numeric feature value inside vertex
        ctx.font = "700 9.5px ui-monospace, SFMono-Regular, monospace";
        ctx.fillStyle = norm > 0.58 ? "#ffffff" : c.primary;
        ctx.textAlign = "center";
        ctx.fillText(val.toFixed(2), pos.x, pos.y + 3.5);

        // Vertex label + hop badge below
        ctx.font = "600 10px system-ui, sans-serif";
        ctx.fillStyle = c.secondary;
        const hopTag = !bipolarSignal && hops[i] <= depth ? ` (${hops[i]}h)` : "";
        ctx.fillText(`${graph.nodes[i].label}${hopTag}`, pos.x, pos.y + nodeRadius + 12);
      }

      // RIGHT PANE: Top = Node Feature Bars, Bottom = Over-Smoothing Curve vs Depth
      const rPadL = splitX + 18;
      const rPadR = width - 16;
      const rW = rPadR - rPadL;

      // Top mini-chart: Current vertex activations h_v^(d)
      const barTop = 30;
      const barH = Math.floor(height * 0.34);
      const barZeroY = bipolarSignal ? barTop + barH * 0.5 : barTop + barH;

      ctx.font = "600 11px system-ui, sans-serif";
      ctx.fillStyle = c.secondary;
      ctx.textAlign = "left";
      ctx.fillText(`Vertex Activations h^(d=${depth})`, rPadL, 18);

      ctx.strokeStyle = c.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rPadL, barZeroY);
      ctx.lineTo(rPadR, barZeroY);
      ctx.stroke();

      const slotW = rW / N;
      for (let i = 0; i < N; i++) {
        const val = curH[i];
        const scale = bipolarSignal ? barH * 0.44 : barH * 0.88;
        const hPx = Math.max(1.5, Math.abs(val) * scale);
        const bx = rPadL + i * slotW + slotW * 0.16;
        const bw = Math.max(4, slotW * 0.68);
        const by = val >= 0 ? barZeroY - hPx : barZeroY;

        ctx.fillStyle = val >= 0 ? c.accent : c.warm;
        ctx.fillRect(bx, by, bw, hPx);
      }

      // Bottom mini-chart: Feature Spread (StdDev) across d = 0..16
      const curveTop = barTop + barH + 34;
      const curveBot = height - 24;
      const curveH = Math.max(45, curveBot - curveTop);

      ctx.font = "600 11px system-ui, sans-serif";
      ctx.fillStyle = c.secondary;
      ctx.textAlign = "left";
      ctx.fillText("Node Diversity σ(h^(d)) vs. Depth", rPadL, curveTop - 10);

      // Axes
      ctx.strokeStyle = c.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rPadL, curveTop);
      ctx.lineTo(rPadL, curveBot);
      ctx.lineTo(rPadR, curveBot);
      ctx.stroke();

      const maxStd = Math.max(0.05, ...stdSeries);
      const toCX = (d) => rPadL + (d / MAX_DEPTH) * rW;
      const toCY = (s) => curveBot - (s / maxStd) * (curveH - 4);

      // Curve line
      ctx.strokeStyle = opMode === "res" ? c.green : c.accent;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let d = 0; d <= MAX_DEPTH; d++) {
        const x = toCX(d);
        const y = toCY(stdSeries[d]);
        if (d === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Current depth marker
      const curX = toCX(depth);
      const curY = toCY(curStd);
      ctx.strokeStyle = c.warm;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, curveTop);
      ctx.lineTo(curX, curveBot);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = c.warm;
      ctx.beginPath();
      ctx.arc(curX, curY, 4.8, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = "10px ui-monospace, monospace";
      ctx.fillStyle = c.muted;
      ctx.textAlign = "left";
      ctx.fillText("d=0", rPadL, height - 8);
      ctx.textAlign = "center";
      ctx.fillText("d=8", toCX(8), height - 8);
      ctx.textAlign = "right";
      ctx.fillText("d=16", rPadR, height - 8);
    }

    gnnCanvas.addEventListener("click", (ev) => {
      const rect = gnnCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      for (let i = 0; i < renderedPositions.length; i++) {
        const dx = mx - renderedPositions[i].x;
        const dy = my - renderedPositions[i].y;
        if (dx * dx + dy * dy <= 24 * 24) {
          selectedNode = i;
          if (bipolarSignal) {
            bipolarSignal = false;
            if (btnSignal) {
              btnSignal.textContent = "Signal: Single Impulse";
              btnSignal.setAttribute("aria-pressed", "false");
            }
          }
          renderGNN();
          break;
        }
      }
    });

    for (const btn of graphBtns) {
      btn.addEventListener("click", () => {
        currentGraphKey = btn.dataset.gnnGraph;
        selectedNode = 0;
        for (const b of graphBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderGNN();
      });
    }

    for (const btn of opBtns) {
      btn.addEventListener("click", () => {
        opMode = btn.dataset.gnnOp;
        for (const b of opBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderGNN();
      });
    }

    if (btnSignal) {
      btnSignal.addEventListener("click", () => {
        bipolarSignal = !bipolarSignal;
        btnSignal.setAttribute("aria-pressed", bipolarSignal ? "true" : "false");
        btnSignal.textContent = bipolarSignal
          ? "Signal: Two Communities (+1/−1)"
          : "Signal: Single Impulse";
        renderGNN();
      });
    }

    if (btnStep) {
      btnStep.addEventListener("click", () => {
        const next = (Number(ctrlDepth.value) + 1) % (MAX_DEPTH + 1);
        ctrlDepth.value = String(next);
        renderGNN();
      });
    }

    ctrlDepth.addEventListener("input", renderGNN);
    window.addEventListener("resize", renderGNN, { passive: true });
    window.addEventListener("lbdl:themechange", renderGNN);
    renderGNN();
  }

  /* ======================================================================
     WIDGET 3: Searchable & Filterable Landmark Bibliography (78 Papers)
     ====================================================================== */
  const bibSearch = document.getElementById("bib-search");
  const bibSortBtn = document.getElementById("bib-sort-btn");
  const bibList = document.getElementById("bib-list");
  const bibCount = document.getElementById("bib-count");
  const bibCatBtns = Array.from(document.querySelectorAll("[data-bib-cat]"));

  if (bibList && bibSearch) {
    const items = Array.from(bibList.querySelectorAll(".bib-item")).map((el, idx) => ({
      el,
      origIdx: idx,
      cat: el.dataset.cat || "all",
      year: Number(el.dataset.year) || 2000,
      text: el.textContent.toLowerCase(),
    }));

    let activeCat = "all";
    let sortChrono = false;

    function updateBibliography() {
      const query = bibSearch.value.trim().toLowerCase();
      const tokens = query ? query.split(/\s+/) : [];

      const ordered = items.slice().sort((a, b) => {
        if (sortChrono) {
          if (a.year !== b.year) return a.year - b.year;
          return a.origIdx - b.origIdx;
        }
        return a.origIdx - b.origIdx;
      });

      let visible = 0;
      const frag = document.createDocumentFragment();
      for (const item of ordered) {
        const catMatch = activeCat === "all" || item.cat === activeCat;
        const textMatch =
          tokens.length === 0 || tokens.every((tok) => item.text.includes(tok));
        const show = catMatch && textMatch;
        item.el.hidden = !show;
        if (show) visible += 1;
        frag.appendChild(item.el);
      }
      bibList.appendChild(frag);

      if (bibCount) {
        const sortNote = sortChrono
          ? "sorted chronologically 1980 → 2024"
          : "sorted A–Z by first author, matching Fleuret pp. 167–178";
        bibCount.textContent =
          visible === items.length
            ? `Showing all ${items.length} cited works (${sortNote})`
            : `Showing ${visible} of ${items.length} cited works (${sortNote})`;
      }
    }

    bibSearch.addEventListener("input", updateBibliography);

    for (const btn of bibCatBtns) {
      btn.addEventListener("click", () => {
        activeCat = btn.dataset.bibCat;
        for (const b of bibCatBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        updateBibliography();
      });
    }

    if (bibSortBtn) {
      bibSortBtn.addEventListener("click", () => {
        sortChrono = !sortChrono;
        bibSortBtn.setAttribute("aria-pressed", sortChrono ? "true" : "false");
        bibSortBtn.textContent = sortChrono ? "Sort: Chronological (1980→2024)" : "Sort: Chronological ↑";
        updateBibliography();
      });
    }
  }
})();
