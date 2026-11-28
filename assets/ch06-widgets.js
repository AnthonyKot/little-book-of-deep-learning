(() => {
  function readPalette() {
    const cs = getComputedStyle(document.documentElement);
    return {
      canvasBg: cs.getPropertyValue("--bg-canvas").trim() || "#fcfbf9",
      surface: cs.getPropertyValue("--bg-surface").trim() || "#f4f1ea",
      elevated: cs.getPropertyValue("--bg-elevated").trim() || "#ffffff",
      borderSubtle: cs.getPropertyValue("--border-subtle").trim() || "#e4dfd5",
      borderStrong: cs.getPropertyValue("--border-strong").trim() || "#cbc4b5",
      textPrimary: cs.getPropertyValue("--text-primary").trim() || "#1c1b18",
      textSecondary: cs.getPropertyValue("--text-secondary").trim() || "#57534a",
      textMuted: cs.getPropertyValue("--text-muted").trim() || "#787368",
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

  function normVec(v) {
    let s = 0;
    for (let i = 0; i < v.length; i++) s += v[i] * v[i];
    const inv = s > 1e-12 ? 1 / Math.sqrt(s) : 1;
    return v.map((x) => x * inv);
  }

  function dotVec(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function softmax(logits) {
    let maxL = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }
    const exps = logits.map((x) => Math.exp(x - maxL));
    const sum = exps.reduce((acc, v) => acc + v, 0);
    return exps.map((v) => v / sum);
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  /* ======================================================================
     WIDGET 1: CLIP N x N Contrastive Similarity & Zero-Shot Playground
     ====================================================================== */
  const clipCanvas = document.getElementById("clip-canvas");
  if (clipCanvas) {
    const ctx = clipCanvas.getContext("2d");
    const ctrlAlign = document.getElementById("clip-ctrl-align");
    const ctrlTemp = document.getElementById("clip-ctrl-temp");
    const valAlign = document.getElementById("clip-val-align");
    const valTemp = document.getElementById("clip-val-temp");

    const metDiag = document.getElementById("clip-met-diag");
    const metRowLoss = document.getElementById("clip-met-rowloss");
    const metColLoss = document.getElementById("clip-met-colloss");
    const metTotalLoss = document.getElementById("clip-met-totalloss");

    const presetBtns = Array.from(document.querySelectorAll("[data-clip-preset]"));

    const PAIRS = [
      {
        shortImg: "i₁ Sunflower",
        shortTxt: "t₁ \"yellow sunflower\"",
        prompt: "\"a photo of yellow sunflower petals\"",
      },
      {
        shortImg: "i₂ Crosswalk",
        shortTxt: "t₂ \"urban cars\"",
        prompt: "\"cars stopped at an urban crosswalk\"",
      },
      {
        shortImg: "i₃ Roundabout",
        shortTxt: "t₃ \"aerial roundabout\"",
        prompt: "\"satellite imagery of a roundabout\"",
      },
      {
        shortImg: "i₄ Volleyball",
        shortTxt: "t₄ \"volleyball spike\"",
        prompt: "\"a photo of a person volleyball spiking\"",
      },
    ];

    // Target aligned basis vectors in R^6 (with slight semantic affinity between road scenes i2 & i3)
    const TARGET_IMG = [
      normVec([0.96, 0.08, -0.14, -0.10, 0.12, -0.08]),
      normVec([-0.10, 0.90, 0.34, -0.12, -0.08, 0.15]),
      normVec([-0.12, 0.34, 0.90, -0.10, 0.14, -0.06]),
      normVec([-0.08, -0.14, -0.10, 0.95, -0.06, 0.14]),
    ];
    const TARGET_TXT = [
      normVec([0.95, 0.06, -0.12, -0.12, 0.14, -0.06]),
      normVec([-0.08, 0.91, 0.32, -0.10, -0.10, 0.14]),
      normVec([-0.14, 0.32, 0.91, -0.08, 0.12, -0.08]),
      normVec([-0.10, -0.12, -0.12, 0.96, -0.04, 0.12]),
    ];

    // Fixed unaligned random-init embeddings in R^6
    const INIT_IMG = [
      normVec([0.32, -0.45, 0.52, 0.18, -0.58, 0.24]),
      normVec([-0.51, 0.22, 0.44, -0.38, 0.41, 0.43]),
      normVec([0.19, 0.61, -0.28, 0.54, 0.12, -0.45]),
      normVec([-0.42, -0.31, -0.49, 0.25, -0.48, -0.44]),
    ];
    const INIT_TXT = [
      normVec([-0.28, 0.51, 0.39, -0.46, 0.22, -0.49]),
      normVec([0.48, 0.19, 0.35, 0.52, -0.44, 0.38]),
      normVec([0.36, 0.44, -0.51, -0.19, 0.55, 0.28]),
      normVec([-0.55, 0.29, -0.18, 0.41, 0.34, -0.54]),
    ];

    // Shortcut confusion mode boosts shared road feature between pair 2 (index 1) and pair 3 (index 2)
    let roadShortcutBoost = false;
    let selectedCell = [2, 2]; // Default to satellite roundabout (Fleuret Fig. 6.4!)
    let cellRects = [];

    function computeClipMatrix(alpha, tau) {
      const N = 4;
      const imgEmb = [];
      const txtEmb = [];

      for (let k = 0; k < N; k++) {
        let tI = TARGET_IMG[k];
        let tT = TARGET_TXT[k];
        if (roadShortcutBoost && (k === 1 || k === 2)) {
          // Collapse road/asphalt representation so crosswalk and roundabout look nearly identical
          tI = normVec([-0.11, 0.76, 0.63, -0.11, 0.03, 0.05]);
          tT = k === 1
            ? normVec([-0.09, 0.82, 0.55, -0.10, -0.05, 0.08])
            : normVec([-0.12, 0.58, 0.79, -0.09, 0.08, -0.04]);
        }

        const mixedI = [];
        const mixedT = [];
        for (let d = 0; d < 6; d++) {
          mixedI.push((1 - alpha) * INIT_IMG[k][d] + alpha * tI[d]);
          mixedT.push((1 - alpha) * INIT_TXT[k][d] + alpha * tT[d]);
        }
        imgEmb.push(normVec(mixedI));
        txtEmb.push(normVec(mixedT));
      }

      const cosMat = [];
      const rowProbs = [];
      for (let m = 0; m < N; m++) {
        const row = [];
        for (let n = 0; n < N; n++) {
          row.push(dotVec(imgEmb[m], txtEmb[n]));
        }
        cosMat.push(row);
        rowProbs.push(softmax(row.map((c) => c / tau)));
      }

      const colProbs = [];
      for (let n = 0; n < N; n++) {
        const colLogits = [];
        for (let m = 0; m < N; m++) {
          colLogits.push(cosMat[m][n] / tau);
        }
        colProbs.push(softmax(colLogits));
      }

      let rowLoss = 0;
      let colLoss = 0;
      let diagSum = 0;
      for (let n = 0; n < N; n++) {
        diagSum += cosMat[n][n];
        rowLoss += -Math.log(Math.max(1e-12, rowProbs[n][n]));
        colLoss += -Math.log(Math.max(1e-12, colProbs[n][n]));
      }
      rowLoss /= N;
      colLoss /= N;

      return {
        cosMat,
        rowProbs,
        colProbs,
        diagMean: diagSum / N,
        rowLoss,
        colLoss,
        totalLoss: 0.5 * (rowLoss + colLoss),
      };
    }

    function renderClip() {
      const alpha = Number(ctrlAlign.value);
      const tau = Number(ctrlTemp.value);
      valAlign.textContent = alpha.toFixed(2);
      valTemp.textContent = `${tau.toFixed(2)} (×${(1 / tau).toFixed(1)})`;

      const stats = computeClipMatrix(alpha, tau);
      metDiag.textContent = `${stats.diagMean >= 0 ? "+" : ""}${stats.diagMean.toFixed(2)}`;
      metRowLoss.textContent = stats.rowLoss.toFixed(3);
      metColLoss.textContent = stats.colLoss.toFixed(3);
      metTotalLoss.textContent = `${stats.totalLoss.toFixed(3)} (rand 1.386)`;
      metTotalLoss.style.color =
        stats.totalLoss < 0.25 ? "var(--accent-green)" : stats.totalLoss > 0.9 ? "var(--accent-amber)" : "var(--text-primary)";

      const rect = clipCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(240, Math.floor(rect.height));
      if (clipCanvas.width !== Math.floor(width * dpr) || clipCanvas.height !== Math.floor(height * dpr)) {
        clipCanvas.width = Math.floor(width * dpr);
        clipCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const pal = readPalette();
      const stacked = width < 580;

      // Layout coordinates
      const matLeft = stacked ? 86 : 96;
      const matTop = stacked ? 44 : 54;
      const availMatW = stacked ? width - matLeft - 18 : Math.min(width * 0.46, height - 74);
      const availMatH = stacked ? height * 0.46 - matTop : height - matTop - 22;
      const cellSize = Math.max(34, Math.floor(Math.min(availMatW, availMatH) / 4));
      const gridSpan = cellSize * 4;

      // Title above matrix
      ctx.font = "700 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = pal.textPrimary;
      ctx.textAlign = "left";
      ctx.fillText("N×N Cosine Similarity lₘ,ₙ = f(iₘ)·g(tₙ)", 14, 20);

      // Column headers t_1 .. t_4
      ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (let n = 0; n < 4; n++) {
        const cx = matLeft + n * cellSize + cellSize / 2;
        ctx.fillStyle = n === selectedCell[1] ? pal.accent : pal.textSecondary;
        ctx.textAlign = "center";
        ctx.fillText(`t${n + 1}`, cx, matTop - 16);
        ctx.font = "500 9.5px system-ui, sans-serif";
        const shortWord = ["sunflower", "crosswalk", "roundabout", "volleyball"][n];
        ctx.fillText(shortWord, cx, matTop - 5);
        ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      }

      // Draw 4x4 matrix cells
      cellRects = [];
      for (let m = 0; m < 4; m++) {
        const cy = matTop + m * cellSize + cellSize / 2;
        ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = m === selectedCell[0] ? pal.accent : pal.textSecondary;
        ctx.textAlign = "right";
        ctx.fillText(PAIRS[m].shortImg, matLeft - 8, cy + 4);

        for (let n = 0; n < 4; n++) {
          const x = matLeft + n * cellSize + 2;
          const y = matTop + m * cellSize + 2;
          const w = cellSize - 4;
          const h = cellSize - 4;
          cellRects.push({ m, n, x, y, w, h });

          const cosVal = stats.cosMat[m][n];
          const isDiag = m === n;
          const isSel = m === selectedCell[0] && n === selectedCell[1];

          // Color fill proportional to positive/negative cosine
          const posAlpha = Math.max(0, Math.min(0.85, (cosVal + 0.2) / 1.2));
          ctx.save();
          roundRectPath(ctx, x, y, w, h, 5);
          ctx.fillStyle = pal.elevated;
          ctx.fill();
          ctx.fillStyle = isDiag ? pal.green : pal.accent;
          ctx.globalAlpha = isDiag ? 0.12 + 0.55 * posAlpha : 0.05 + 0.42 * posAlpha;
          ctx.fill();
          ctx.restore();

          roundRectPath(ctx, x, y, w, h, 5);
          ctx.lineWidth = isSel ? 2.4 : isDiag ? 1.5 : 1;
          ctx.strokeStyle = isSel ? pal.warm : isDiag ? pal.green : pal.borderStrong;
          ctx.stroke();

          ctx.fillStyle = pal.textPrimary;
          ctx.font = `${isDiag ? "700" : "600"} ${cellSize > 48 ? 11.5 : 10}px ui-monospace, SFMono-Regular, Menlo, monospace`;
          ctx.textAlign = "center";
          ctx.fillText((cosVal >= 0 ? "+" : "") + cosVal.toFixed(2), x + w / 2, y + h / 2 + (cellSize > 48 ? -1 : 3));

          if (cellSize > 48) {
            ctx.font = "500 9px system-ui, sans-serif";
            ctx.fillStyle = pal.textMuted;
            ctx.fillText(`P=${Math.round(stats.rowProbs[m][n] * 100)}%`, x + w / 2, y + h / 2 + 12);
          }
        }
      }

      // Right (or bottom) panel: Row-wise (Image -> Text) & Column-wise (Text -> Image) Softargmax bars
      const [selM, selN] = selectedCell;
      const rightX = stacked ? 16 : matLeft + gridSpan + 24;
      const rightY = stacked ? matTop + gridSpan + 18 : 22;
      const rightW = width - rightX - 16;
      const rightH = height - rightY - 12;

      const blockH = Math.floor((rightH - 12) / 2);

      function drawProbBlock(topY, title, subtitle, probs, trueIdx, highlightIdx) {
        roundRectPath(ctx, rightX, topY, rightW, blockH, 7);
        ctx.fillStyle = pal.surface;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = pal.borderSubtle;
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.font = "700 11px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = pal.textPrimary;
        ctx.fillText(title, rightX + 10, topY + 16);

        ctx.font = "500 10px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = pal.textMuted;
        ctx.fillText(subtitle, rightX + 10, topY + 29);

        const barAreaTop = topY + 36;
        const rowH = Math.max(13, Math.floor((blockH - 42) / 4));
        const labelW = Math.min(108, rightW * 0.38);
        const maxBarW = Math.max(40, rightW - labelW - 54);

        for (let k = 0; k < 4; k++) {
          const y = barAreaTop + k * rowH;
          const p = probs[k];
          const isTrue = k === trueIdx;
          const isFocus = k === highlightIdx;

          ctx.font = `${isTrue || isFocus ? "700" : "500"} 10px system-ui, -apple-system, sans-serif`;
          ctx.fillStyle = isTrue ? pal.green : isFocus ? pal.warm : pal.textSecondary;
          ctx.textAlign = "left";
          const lbl = title.startsWith("Row") ? PAIRS[k].shortTxt : PAIRS[k].shortImg;
          ctx.fillText(lbl, rightX + 10, y + rowH * 0.72);

          const bx = rightX + 12 + labelW;
          const bh = Math.max(7, rowH - 5);
          const by = y + (rowH - bh) / 2;

          roundRectPath(ctx, bx, by, maxBarW, bh, 3);
          ctx.fillStyle = pal.canvasBg;
          ctx.fill();

          const fillW = Math.max(2, p * maxBarW);
          roundRectPath(ctx, bx, by, fillW, bh, 3);
          ctx.fillStyle = isTrue ? pal.green : isFocus ? pal.warm : pal.accent;
          ctx.fill();

          ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = pal.textPrimary;
          ctx.textAlign = "right";
          ctx.fillText(`${(p * 100).toFixed(1)}%`, rightX + rightW - 8, y + rowH * 0.72);
        }
      }

      drawProbBlock(
        rightY,
        `Row ${selM + 1} · Zero-Shot Image → Text P(tₙ | i${selM + 1})`,
        `Query image: ${PAIRS[selM].shortImg}  (ground truth: t${selM + 1})`,
        stats.rowProbs[selM],
        selM,
        selN
      );

      drawProbBlock(
        rightY + blockH + 10,
        `Col ${selN + 1} · Contrastive Text → Image P(iₘ | t${selN + 1})`,
        `Query prompt: ${PAIRS[selN].prompt}`,
        stats.colProbs[selN],
        selN,
        selM
      );
    }

    function pickClipCell(evt) {
      const rect = clipCanvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const y = evt.clientY - rect.top;
      for (const c of cellRects) {
        if (x >= c.x && x <= c.x + c.w && y >= c.y && y <= c.y + c.h) {
          if (selectedCell[0] !== c.m || selectedCell[1] !== c.n) {
            selectedCell = [c.m, c.n];
            renderClip();
          }
          break;
        }
      }
    }

    clipCanvas.addEventListener("mousemove", pickClipCell);
    clipCanvas.addEventListener("click", pickClipCell);

    const PRESETS = {
      trained: { alpha: 0.88, tau: 0.07, shortcut: false, cell: [2, 2] },
      init: { alpha: 0.04, tau: 0.20, shortcut: false, cell: [0, 0] },
      shortcut: { alpha: 0.78, tau: 0.10, shortcut: true, cell: [1, 2] },
      hightemp: { alpha: 0.88, tau: 0.40, shortcut: false, cell: [3, 3] },
    };

    for (const btn of presetBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.clipPreset;
        const cfg = PRESETS[key];
        if (!cfg) return;
        ctrlAlign.value = String(cfg.alpha);
        ctrlTemp.value = String(cfg.tau);
        roadShortcutBoost = cfg.shortcut;
        selectedCell = cfg.cell.slice();
        for (const b of presetBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderClip();
      });
    }

    const clearPresetActive = () => {
      roadShortcutBoost = false;
      for (const b of presetBtns) b.setAttribute("aria-pressed", "false");
      renderClip();
    };

    ctrlAlign.addEventListener("input", clearPresetActive);
    ctrlTemp.addEventListener("input", clearPresetActive);
    window.addEventListener("resize", renderClip, { passive: true });
    window.addEventListener("lbdl:themechange", renderClip);
    renderClip();
  }

  /* ======================================================================
     WIDGET 2: Interactive Bellman Q-Learning Gridworld Lab (5x5 MDP)
     ====================================================================== */
  const rlCanvas = document.getElementById("rl-canvas");
  if (rlCanvas) {
    const ctx = rlCanvas.getContext("2d");
    const btnSweep = document.getElementById("rl-btn-sweep");
    const btnEp1 = document.getElementById("rl-btn-ep1");
    const btnEp30 = document.getElementById("rl-btn-ep30");
    const btnReset = document.getElementById("rl-btn-reset");

    const ctrlGamma = document.getElementById("rl-ctrl-gamma");
    const ctrlEps = document.getElementById("rl-ctrl-eps");
    const valGamma = document.getElementById("rl-val-gamma");
    const valEps = document.getElementById("rl-val-eps");

    const metStart = document.getElementById("rl-met-start");
    const metResid = document.getElementById("rl-met-resid");
    const metSteps = document.getElementById("rl-met-steps");
    const metCell = document.getElementById("rl-met-cell");

    const ROWS = 5;
    const COLS = 5;
    const START = [4, 0];
    const GOAL = [0, 4];
    const HAZARD = [1, 3];
    const WALL_SET = new Set(["1,1", "3,2"]);
    const STEP_COST = -0.1;

    // Actions: 0 = Up, 1 = Right, 2 = Down, 3 = Left
    const ACTIONS = [
      { dr: -1, dc: 0, name: "Up", arrow: "↑" },
      { dr: 0, dc: 1, name: "Right", arrow: "→" },
      { dr: 1, dc: 0, name: "Down", arrow: "↓" },
      { dr: 0, dc: -1, name: "Left", arrow: "←" },
    ];

    // Q[r][c][a]
    let Q = [];
    let sweepsCount = 0;
    let episodesCount = 0;
    let selectedState = [4, 0];
    let lastEpisodePath = [];
    let gridCellRects = [];

    function isWall(r, c) {
      return WALL_SET.has(`${r},${c}`);
    }
    function isGoal(r, c) {
      return r === GOAL[0] && c === GOAL[1];
    }
    function isHazard(r, c) {
      return r === HAZARD[0] && c === HAZARD[1];
    }
    function isTerminal(r, c) {
      return isGoal(r, c) || isHazard(r, c);
    }

    function resetQ() {
      Q = Array.from({ length: ROWS }, () =>
        Array.from({ length: COLS }, () => [0, 0, 0, 0])
      );
      sweepsCount = 0;
      episodesCount = 0;
      lastEpisodePath = [];
    }

    function stepEnv(r, c, aIdx) {
      const act = ACTIONS[aIdx];
      let nr = r + act.dr;
      let nc = c + act.dc;
      if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || isWall(nr, nc)) {
        nr = r;
        nc = c;
      }
      if (isGoal(nr, nc)) {
        return { nr, nc, reward: 10.0, done: true };
      }
      if (isHazard(nr, nc)) {
        return { nr, nc, reward: -10.0, done: true };
      }
      return { nr, nc, reward: STEP_COST, done: false };
    }

    function maxQAt(table, r, c) {
      if (isTerminal(r, c) || isWall(r, c)) return 0;
      const arr = table[r][c];
      return Math.max(arr[0], arr[1], arr[2], arr[3]);
    }

    function bestActionAt(r, c) {
      const arr = Q[r][c];
      let bestVal = -Infinity;
      let minVal = Infinity;
      let bestIdx = 0;
      for (let a = 0; a < 4; a++) {
        if (arr[a] > bestVal) {
          bestVal = arr[a];
          bestIdx = a;
        }
        if (arr[a] < minVal) minVal = arr[a];
      }
      return { bestIdx, bestVal, spread: bestVal - minVal };
    }

    function computeMaxBellmanResidual(gamma) {
      let maxDiff = 0;
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          if (isWall(r, c) || isTerminal(r, c)) continue;
          for (let a = 0; a < 4; a++) {
            const tr = stepEnv(r, c, a);
            const target = tr.done ? tr.reward : tr.reward + gamma * maxQAt(Q, tr.nr, tr.nc);
            const diff = Math.abs(Q[r][c][a] - target);
            if (diff > maxDiff) maxDiff = diff;
          }
        }
      }
      return maxDiff;
    }

    function stepBellmanSweep() {
      const gamma = Number(ctrlGamma.value);
      const prevQ = Q.map((row) => row.map((cell) => cell.slice()));
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          if (isWall(r, c) || isTerminal(r, c)) continue;
          for (let a = 0; a < 4; a++) {
            const tr = stepEnv(r, c, a);
            Q[r][c][a] = tr.done ? tr.reward : tr.reward + gamma * maxQAt(prevQ, tr.nr, tr.nc);
          }
        }
      }
      sweepsCount += 1;
      lastEpisodePath = [];
    }

    function runOneEpisode() {
      const gamma = Number(ctrlGamma.value);
      const eps = Number(ctrlEps.value);
      const lr = 0.45; // Tabular TD step size

      let r = START[0];
      let c = START[1];
      const path = [[r, c]];

      for (let step = 0; step < 45; step++) {
        let a;
        if (Math.random() < eps) {
          a = Math.floor(Math.random() * 4);
        } else {
          // Tie-break randomly among maximal actions so flat Q=0 explores cleanly!
          const arr = Q[r][c];
          const m = Math.max(arr[0], arr[1], arr[2], arr[3]);
          const ties = [];
          for (let k = 0; k < 4; k++) {
            if (Math.abs(arr[k] - m) < 1e-7) ties.push(k);
          }
          a = ties[Math.floor(Math.random() * ties.length)];
        }

        const tr = stepEnv(r, c, a);
        const y = tr.done ? tr.reward : tr.reward + gamma * maxQAt(Q, tr.nr, tr.nc);
        Q[r][c][a] += lr * (y - Q[r][c][a]);

        r = tr.nr;
        c = tr.nc;
        path.push([r, c]);
        if (tr.done) break;
      }

      episodesCount += 1;
      lastEpisodePath = path;
    }

    function renderRL() {
      const gamma = Number(ctrlGamma.value);
      const eps = Number(ctrlEps.value);
      valGamma.textContent = gamma.toFixed(2);
      valEps.textContent = eps.toFixed(2);

      const vStart = maxQAt(Q, START[0], START[1]);
      const resid = computeMaxBellmanResidual(gamma);

      metStart.textContent = (vStart >= 0 ? "+" : "") + vStart.toFixed(2);
      metResid.textContent = resid.toFixed(3);
      metResid.style.color = resid < 0.01 ? "var(--accent-green)" : "var(--text-primary)";
      metSteps.textContent = `${sweepsCount} sweeps · ${episodesCount} eps`;

      const [sr, sc] = selectedState;
      if (isGoal(sr, sc)) {
        metCell.textContent = `(${sr},${sc}) · Goal (+10)`;
      } else if (isHazard(sr, sc)) {
        metCell.textContent = `(${sr},${sc}) · Hazard (−10)`;
      } else if (isWall(sr, sc)) {
        metCell.textContent = `(${sr},${sc}) · Solid Wall`;
      } else {
        const info = bestActionAt(sr, sc);
        if (info.spread < 1e-4) {
          metCell.textContent = `(${sr},${sc}) · Unvisited (Q=${info.bestVal.toFixed(2)})`;
        } else {
          metCell.textContent = `(${sr},${sc}) → ${ACTIONS[info.bestIdx].arrow} ${ACTIONS[info.bestIdx].name} (${info.bestVal >= 0 ? "+" : ""}${info.bestVal.toFixed(2)})`;
        }
      }

      const rect = rlCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(240, Math.floor(rect.height));
      if (rlCanvas.width !== Math.floor(width * dpr) || rlCanvas.height !== Math.floor(height * dpr)) {
        rlCanvas.width = Math.floor(width * dpr);
        rlCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const pal = readPalette();
      const stacked = width < 560;

      const padL = 26;
      const padT = 32;
      const maxGridW = stacked ? width - 44 : width * 0.54;
      const maxGridH = stacked ? height * 0.56 - padT : height - padT - 18;
      const cell = Math.max(32, Math.floor(Math.min(maxGridW / COLS, maxGridH / ROWS)));
      const gridW = cell * COLS;
      const gridH = cell * ROWS;

      ctx.font = "700 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = pal.textPrimary;
      ctx.textAlign = "left";
      ctx.fillText("5×5 MDP Value V(s)=maxₐ Q(s,a) & Optimal Policy π(s)", 14, 19);

      gridCellRects = [];
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const x = padL + c * cell + 2;
          const y = padT + r * cell + 2;
          const w = cell - 4;
          const h = cell - 4;
          gridCellRects.push({ r, c, x, y, w, h });

          const isSel = r === sr && c === sc;

          if (isWall(r, c)) {
            roundRectPath(ctx, x, y, w, h, 5);
            ctx.fillStyle = pal.borderStrong;
            ctx.fill();
            ctx.fillStyle = pal.textSecondary;
            ctx.font = "700 10px ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.fillText("WALL", x + w / 2, y + h / 2 + 3);
            continue;
          }

          if (isGoal(r, c)) {
            roundRectPath(ctx, x, y, w, h, 5);
            ctx.fillStyle = pal.greenSoft;
            ctx.fill();
            ctx.lineWidth = isSel ? 2.5 : 1.6;
            ctx.strokeStyle = pal.green;
            ctx.stroke();
            ctx.fillStyle = pal.green;
            ctx.font = "700 11px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("GOAL", x + w / 2, y + h / 2 - 3);
            ctx.font = "700 11px ui-monospace, monospace";
            ctx.fillText("+10", x + w / 2, y + h / 2 + 12);
            continue;
          }

          if (isHazard(r, c)) {
            roundRectPath(ctx, x, y, w, h, 5);
            ctx.fillStyle = pal.warmSoft;
            ctx.fill();
            ctx.lineWidth = isSel ? 2.5 : 1.6;
            ctx.strokeStyle = pal.warm;
            ctx.stroke();
            ctx.fillStyle = pal.warm;
            ctx.font = "700 10.5px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("PIT", x + w / 2, y + h / 2 - 3);
            ctx.font = "700 11px ui-monospace, monospace";
            ctx.fillText("−10", x + w / 2, y + h / 2 + 12);
            continue;
          }

          const info = bestActionAt(r, c);
          const v = info.bestVal;

          // Shade cell by V(s) in [-10 .. +10]
          ctx.save();
          roundRectPath(ctx, x, y, w, h, 5);
          ctx.fillStyle = pal.elevated;
          ctx.fill();
          if (Math.abs(v) > 0.02) {
            ctx.fillStyle = v > 0 ? pal.green : pal.warm;
            ctx.globalAlpha = Math.min(0.62, (Math.abs(v) / 10) * 0.62);
            ctx.fill();
          }
          ctx.restore();

          roundRectPath(ctx, x, y, w, h, 5);
          ctx.lineWidth = isSel ? 2.4 : 1;
          ctx.strokeStyle = isSel ? pal.accent : pal.borderStrong;
          ctx.stroke();

          if (r === START[0] && c === START[1]) {
            ctx.font = "700 8.5px system-ui, sans-serif";
            ctx.fillStyle = pal.accent;
            ctx.textAlign = "left";
            ctx.fillText("START", x + 4, y + 10);
          }

          // Policy arrow if actions differ
          ctx.textAlign = "center";
          if (info.spread > 1e-4) {
            ctx.font = `700 ${cell > 46 ? 17 : 14}px system-ui, sans-serif`;
            ctx.fillStyle = pal.textPrimary;
            ctx.fillText(ACTIONS[info.bestIdx].arrow, x + w / 2, y + h / 2 + (cell > 46 ? 1 : 3));
          } else {
            ctx.font = "600 11px system-ui, sans-serif";
            ctx.fillStyle = pal.textMuted;
            ctx.fillText("·", x + w / 2, y + h / 2 + 2);
          }

          if (cell > 42) {
            ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.fillStyle = pal.textSecondary;
            ctx.fillText(v.toFixed(2), x + w / 2, y + h - 5);
          }
        }
      }

      // Overlay latest episode trajectory if available
      if (lastEpisodePath.length > 1) {
        ctx.save();
        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 2.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i < lastEpisodePath.length; i++) {
          const [pr, pc] = lastEpisodePath[i];
          const px = padL + pc * cell + cell / 2;
          const py = padT + pr * cell + cell / 2;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Right (or bottom) inspector panel: Q(s, a) 4-action breakdown + Bellman readout
      const rightX = stacked ? 14 : padL + gridW + 22;
      const rightY = stacked ? padT + gridH + 12 : padT;
      const rightW = width - rightX - 14;
      const rightH = height - rightY - 14;

      roundRectPath(ctx, rightX, rightY, rightW, rightH, 8);
      ctx.fillStyle = pal.surface;
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = pal.borderSubtle;
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.font = "700 11.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = pal.textPrimary;
      ctx.fillText(`Action-Value Inspector: State s = (${sr}, ${sc})`, rightX + 12, rightY + 20);

      if (isWall(sr, sc) || isTerminal(sr, sc)) {
        ctx.font = "500 11px system-ui, sans-serif";
        ctx.fillStyle = pal.textSecondary;
        const msg = isGoal(sr, sc)
          ? "Terminal Goal state (+10 reward). Episode ends upon entry."
          : isHazard(sr, sc)
          ? "Terminal Pit state (−10 penalty). Episode ends upon entry."
          : "Impassable Wall. Moving into a wall stays in place (r = −0.1).";
        ctx.fillText(msg, rightX + 12, rightY + 44);
      } else {
        const qVals = Q[sr][sc];
        const info = bestActionAt(sr, sc);

        ctx.font = "500 10px system-ui, sans-serif";
        ctx.fillStyle = pal.textMuted;
        ctx.fillText("DQN outputs all 4 Q(s, a; w) action scores in one forward pass:", rightX + 12, rightY + 35);

        const barTop = rightY + 46;
        const rowH = Math.max(18, Math.min(30, Math.floor((rightH - 96) / 4)));
        const labelW = 68;
        const barTrackW = Math.max(60, rightW - labelW - 76);

        for (let a = 0; a < 4; a++) {
          const y = barTop + a * rowH;
          const q = qVals[a];
          const isBest = info.spread > 1e-4 && a === info.bestIdx;

          ctx.font = `${isBest ? "700" : "600"} 10.5px system-ui, sans-serif`;
          ctx.fillStyle = isBest ? pal.green : pal.textSecondary;
          ctx.textAlign = "left";
          ctx.fillText(`${ACTIONS[a].arrow} ${ACTIONS[a].name}`, rightX + 12, y + rowH * 0.68);

          const bx = rightX + 14 + labelW;
          const bh = Math.max(8, rowH - 7);
          const by = y + (rowH - bh) / 2;
          const midX = bx + barTrackW / 2;

          roundRectPath(ctx, bx, by, barTrackW, bh, 3);
          ctx.fillStyle = pal.canvasBg;
          ctx.fill();

          // Zero centerline
          ctx.strokeStyle = pal.borderStrong;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(midX, by);
          ctx.lineTo(midX, by + bh);
          ctx.stroke();

          const frac = Math.max(-1, Math.min(1, q / 10));
          if (Math.abs(frac) > 0.005) {
            const fw = Math.abs(frac) * (barTrackW / 2);
            const fx = frac >= 0 ? midX : midX - fw;
            roundRectPath(ctx, fx, by, fw, bh, 2);
            ctx.fillStyle = frac >= 0 ? (isBest ? pal.green : pal.accent) : pal.warm;
            ctx.fill();
          }

          ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = pal.textPrimary;
          ctx.textAlign = "right";
          ctx.fillText((q >= 0 ? "+" : "") + q.toFixed(2), rightX + rightW - 12, y + rowH * 0.68);
        }

        // Bottom Bellman target equation readout for best action
        const bestA = info.bestIdx;
        const tr = stepEnv(sr, sc, bestA);
        const nextMax = maxQAt(Q, tr.nr, tr.nc);
        const target = tr.done ? tr.reward : tr.reward + gamma * nextMax;

        const eqY = rightY + rightH - 28;
        ctx.font = "600 9.8px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = pal.textSecondary;
        ctx.textAlign = "left";
        ctx.fillText(
          `Bellman target (${ACTIONS[bestA].arrow}): y = r + γ·max Q(s',a')`,
          rightX + 12,
          eqY
        );
        ctx.fillStyle = pal.accent;
        ctx.fillText(
          tr.done
            ? `= ${tr.reward.toFixed(1)} (terminal at (${tr.nr},${tr.nc}))`
            : `= ${tr.reward.toFixed(1)} + ${gamma.toFixed(2)}×(${nextMax.toFixed(2)}) = ${target.toFixed(2)}`,
          rightX + 12,
          eqY + 15
        );
      }
    }

    function pickRLCell(evt) {
      const rect = rlCanvas.getBoundingClientRect();
      const x = evt.clientX - rect.left;
      const y = evt.clientY - rect.top;
      for (const c of gridCellRects) {
        if (x >= c.x && x <= c.x + c.w && y >= c.y && y <= c.y + c.h) {
          if (selectedState[0] !== c.r || selectedState[1] !== c.c) {
            selectedState = [c.r, c.c];
            renderRL();
          }
          break;
        }
      }
    }

    rlCanvas.addEventListener("click", pickRLCell);
    rlCanvas.addEventListener("mousemove", (evt) => {
      if (evt.buttons === 1) pickRLCell(evt);
    });

    btnSweep.addEventListener("click", () => {
      stepBellmanSweep();
      renderRL();
    });

    btnEp1.addEventListener("click", () => {
      runOneEpisode();
      renderRL();
    });

    btnEp30.addEventListener("click", () => {
      for (let i = 0; i < 30; i++) runOneEpisode();
      renderRL();
    });

    btnReset.addEventListener("click", () => {
      resetQ();
      renderRL();
    });

    ctrlGamma.addEventListener("input", renderRL);
    ctrlEps.addEventListener("input", renderRL);
    window.addEventListener("resize", renderRL, { passive: true });
    window.addEventListener("lbdl:themechange", renderRL);

    resetQ();
    // Perform 2 initial sweeps so the reader immediately sees values emerging near Goal & Pit!
    stepBellmanSweep();
    stepBellmanSweep();
    selectedState = [0, 2];
    renderRL();
  }
})();
