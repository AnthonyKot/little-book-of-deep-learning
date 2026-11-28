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

  /* ======================================================================
     WIDGET 1: Steepest Descent (Vanilla GD) vs. Adam Trajectory Lab
     ====================================================================== */
  const optCanvas = document.getElementById("opt-canvas");
  if (optCanvas) {
    const ctx = optCanvas.getContext("2d");
    const ctrlLr = document.getElementById("ctrl-opt-lr");
    const ctrlSteps = document.getElementById("ctrl-opt-steps");
    const valLr = document.getElementById("val-opt-lr");
    const valSteps = document.getElementById("val-opt-steps");

    const metSgdLoss = document.getElementById("opt-met-sgd-loss");
    const metAdamLoss = document.getElementById("opt-met-adam-loss");
    const metCond = document.getElementById("opt-met-cond");
    const metStart = document.getElementById("opt-met-start");

    const landBtns = Array.from(document.querySelectorAll("[data-landscape]"));

    const LANDSCAPES = {
      ravine: {
        xMin: -4.0,
        xMax: 4.0,
        yMin: -2.1,
        yMax: 2.1,
        defaultStart: [-3.4, 1.45],
        optimum: [0, 0],
        levels: [0.25, 0.8, 2.0, 4.5, 9.0, 16.0, 26.0, 40.0],
        loss(w1, w2) {
          return 0.5 * w1 * w1 + 12.0 * w2 * w2;
        },
        grad(w1, w2) {
          return [w1, 24.0 * w2];
        },
      },
      banana: {
        xMin: -3.6,
        xMax: 3.6,
        yMin: -1.6,
        yMax: 2.6,
        defaultStart: [-2.8, 1.9],
        optimum: [1.3, 0.28 * 1.3 * 1.3 - 0.35],
        levels: [0.15, 0.5, 1.4, 3.2, 6.5, 12.0, 22.0, 38.0],
        loss(w1, w2) {
          const r = w2 - 0.28 * w1 * w1 + 0.35;
          return 0.35 * (w1 - 1.3) * (w1 - 1.3) + 5.2 * r * r;
        },
        grad(w1, w2) {
          const r = w2 - 0.28 * w1 * w1 + 0.35;
          const dw1 = 0.7 * (w1 - 1.3) + 10.4 * r * (-0.56 * w1);
          const dw2 = 10.4 * r;
          return [dw1, dw2];
        },
      },
    };

    let currentLandKey = "ravine";
    let startPt = [...LANDSCAPES.ravine.defaultStart];
    let isDragging = false;

    function runTrajectories(land, w0, lr, steps) {
      // 1. Vanilla GD
      const sgdPath = [[w0[0], w0[1]]];
      let sw1 = w0[0];
      let sw2 = w0[1];
      let sgdDiverged = false;

      for (let i = 1; i <= steps; i++) {
        const [g1, g2] = land.grad(sw1, sw2);
        sw1 -= lr * g1;
        sw2 -= lr * g2;
        if (!Number.isFinite(sw1) || !Number.isFinite(sw2) || Math.hypot(sw1, sw2) > 60) {
          sgdDiverged = true;
          const norm = Math.hypot(sw1, sw2) || 1;
          sw1 = (sw1 / norm) * 60;
          sw2 = (sw2 / norm) * 60;
          sgdPath.push([sw1, sw2]);
          break;
        }
        sgdPath.push([sw1, sw2]);
      }

      // 2. Adam (beta1 = 0.9, beta2 = 0.999, eps = 1e-8)
      const adamPath = [[w0[0], w0[1]]];
      let aw1 = w0[0];
      let aw2 = w0[1];
      let m1 = 0;
      let m2 = 0;
      let v1 = 0;
      let v2 = 0;
      const b1 = 0.9;
      const b2 = 0.999;
      const eps = 1e-8;
      // Scale Adam LR slightly relative to slider so both share an intuitive slider range
      const adamLr = lr * 2.2;

      for (let t = 1; t <= steps; t++) {
        const [g1, g2] = land.grad(aw1, aw2);
        m1 = b1 * m1 + (1 - b1) * g1;
        m2 = b1 * m2 + (1 - b1) * g2;
        v1 = b2 * v1 + (1 - b2) * g1 * g1;
        v2 = b2 * v2 + (1 - b2) * g2 * g2;
        const mh1 = m1 / (1 - Math.pow(b1, t));
        const mh2 = m2 / (1 - Math.pow(b2, t));
        const vh1 = v1 / (1 - Math.pow(b2, t));
        const vh2 = v2 / (1 - Math.pow(b2, t));
        aw1 -= (adamLr * mh1) / (Math.sqrt(vh1) + eps);
        aw2 -= (adamLr * mh2) / (Math.sqrt(vh2) + eps);
        adamPath.push([aw1, aw2]);
      }

      return { sgdPath, adamPath, sgdDiverged };
    }

    // Marching-squares segment extractor for clean iso-contours on any 2D function
    function drawContourLevel(ctx, gridVals, nx, ny, level, toCanvasX, toCanvasY, land) {
      const dx = (land.xMax - land.xMin) / nx;
      const dy = (land.yMax - land.yMin) / ny;

      ctx.beginPath();
      for (let j = 0; j < ny; j++) {
        const y0 = land.yMin + j * dy;
        const y1 = y0 + dy;
        for (let i = 0; i < nx; i++) {
          const x0 = land.xMin + i * dx;
          const x1 = x0 + dx;

          const v00 = gridVals[j * (nx + 1) + i] - level;
          const v10 = gridVals[j * (nx + 1) + (i + 1)] - level;
          const v11 = gridVals[(j + 1) * (nx + 1) + (i + 1)] - level;
          const v01 = gridVals[(j + 1) * (nx + 1) + i] - level;

          const idx =
            (v00 >= 0 ? 1 : 0) |
            (v10 >= 0 ? 2 : 0) |
            (v11 >= 0 ? 4 : 0) |
            (v01 >= 0 ? 8 : 0);
          if (idx === 0 || idx === 15) continue;

          const interp = (a, b, va, vb) => a + (va / (va - vb)) * (b - a);
          const bottom = [interp(x0, x1, v00, v10), y0];
          const right = [x1, interp(y0, y1, v10, v11)];
          const top = [interp(x0, x1, v01, v11), y1];
          const left = [x0, interp(y0, y1, v00, v01)];

          const seg = (pA, pB) => {
            ctx.moveTo(toCanvasX(pA[0]), toCanvasY(pA[1]));
            ctx.lineTo(toCanvasX(pB[0]), toCanvasY(pB[1]));
          };

          switch (idx) {
            case 1:
            case 14:
              seg(left, bottom);
              break;
            case 2:
            case 13:
              seg(bottom, right);
              break;
            case 3:
            case 12:
              seg(left, right);
              break;
            case 4:
            case 11:
              seg(right, top);
              break;
            case 5:
              seg(left, top);
              seg(bottom, right);
              break;
            case 6:
            case 9:
              seg(bottom, top);
              break;
            case 7:
            case 8:
              seg(left, top);
              break;
            case 10:
              seg(left, bottom);
              seg(right, top);
              break;
          }
        }
      }
      ctx.stroke();
    }

    function renderOptimizerLab() {
      const land = LANDSCAPES[currentLandKey];
      const lr = Number(ctrlLr.value);
      const steps = Number(ctrlSteps.value);

      valLr.textContent = lr.toFixed(3);
      valSteps.textContent = String(steps);
      metStart.textContent = `(${startPt[0].toFixed(1)}, ${startPt[1].toFixed(1)})`;

      const { sgdPath, adamPath, sgdDiverged } = runTrajectories(land, startPt, lr, steps);
      const sgdLast = sgdPath[sgdPath.length - 1];
      const adamLast = adamPath[adamPath.length - 1];
      const sgdLoss = land.loss(sgdLast[0], sgdLast[1]);
      const adamLoss = land.loss(adamLast[0], adamLast[1]);

      metSgdLoss.textContent = sgdDiverged || sgdLoss > 999 ? "Diverged!" : sgdLoss.toFixed(4);
      metSgdLoss.style.color = sgdDiverged || sgdLoss > 5 ? "var(--accent-warm)" : "var(--text-primary)";
      metAdamLoss.textContent = adamLoss.toFixed(4);
      metAdamLoss.style.color = "var(--accent)";

      if (sgdDiverged || sgdLoss > land.loss(startPt[0], startPt[1]) * 1.15) {
        metCond.textContent = "Exploding / Diverging";
        metCond.style.color = "var(--accent-warm)";
      } else if (lr >= 0.045) {
        metCond.textContent = "Wall-to-Wall Bouncing";
        metCond.style.color = "var(--accent-amber)";
      } else {
        metCond.textContent = "Slow Crawl (η small)";
        metCond.style.color = "var(--text-secondary)";
      }

      const rect = optCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(180, Math.floor(rect.height));
      if (optCanvas.width !== Math.floor(width * dpr) || optCanvas.height !== Math.floor(height * dpr)) {
        optCanvas.width = Math.floor(width * dpr);
        optCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const padL = 44;
      const padR = 18;
      const padT = 16;
      const padB = 30;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      const toX = (w1) => padL + ((w1 - land.xMin) / (land.xMax - land.xMin)) * plotW;
      const toY = (w2) => padT + (1 - (w2 - land.yMin) / (land.yMax - land.yMin)) * plotH;

      // Sample scalar field for contours
      const nx = 84;
      const ny = 52;
      const gridVals = new Float64Array((nx + 1) * (ny + 1));
      for (let j = 0; j <= ny; j++) {
        const wy = land.yMin + (j / ny) * (land.yMax - land.yMin);
        for (let i = 0; i <= nx; i++) {
          const wx = land.xMin + (i / nx) * (land.xMax - land.xMin);
          gridVals[j * (nx + 1) + i] = land.loss(wx, wy);
        }
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      // Iso-contours
      ctx.strokeStyle = colors.axis;
      ctx.lineWidth = 1.1;
      ctx.globalAlpha = 0.65;
      for (const lv of land.levels) {
        drawContourLevel(ctx, gridVals, nx, ny, lv, toX, toY, land);
      }
      ctx.globalAlpha = 1;

      // Subtle negative-gradient direction field arrows (like Fig 3.2)
      ctx.strokeStyle = colors.muted;
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 1;
      for (let gx = land.xMin + 0.45; gx < land.xMax - 0.2; gx += 0.65) {
        for (let gy = land.yMin + 0.35; gy < land.yMax - 0.2; gy += 0.5) {
          const [g1, g2] = land.grad(gx, gy);
          const mag = Math.hypot(g1, g2);
          if (mag < 1e-4) continue;
          const sx = toX(gx);
          const sy = toY(gy);
          // Point uphill (gradient) or downhill; let's draw short steepest-descent ticks
          const ux = (-g1 / mag) * 9;
          const uy = (g2 / mag) * 9; // canvas y is inverted
          ctx.beginPath();
          ctx.moveTo(sx - ux * 0.4, sy - uy * 0.4);
          ctx.lineTo(sx + ux * 0.6, sy + uy * 0.6);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;

      // Draw trajectory helper
      const drawPath = (pts, color, dotRadius) => {
        if (pts.length === 0) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]));
        for (let k = 1; k < pts.length; k++) {
          ctx.lineTo(toX(pts[k][0]), toY(pts[k][1]));
        }
        ctx.stroke();

        ctx.fillStyle = color;
        for (let k = 1; k < pts.length; k++) {
          ctx.beginPath();
          ctx.arc(toX(pts[k][0]), toY(pts[k][1]), k === pts.length - 1 ? dotRadius + 1.5 : dotRadius, 0, Math.PI * 2);
          ctx.fill();
        }
      };

      drawPath(sgdPath, colors.warm, 2.5);
      drawPath(adamPath, colors.accent, 2.6);

      // Global minimum marker w*
      const ox = toX(land.optimum[0]);
      const oy = toY(land.optimum[1]);
      ctx.fillStyle = colors.green;
      ctx.strokeStyle = colors.canvasBg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ox, oy, 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Start marker w_0
      const sx0 = toX(startPt[0]);
      const sy0 = toY(startPt[1]);
      ctx.fillStyle = colors.primary;
      ctx.strokeStyle = colors.canvasBg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx0, sy0, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = "700 11.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.primary;
      ctx.textAlign = "left";
      ctx.fillText("w₀", sx0 + 8, sy0 - 6);
      ctx.fillStyle = colors.green;
      ctx.fillText("w*", ox + 8, oy - 6);

      ctx.restore();

      // Plot border & axis labels
      ctx.strokeStyle = colors.axis;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, padT, plotW, plotH);

      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;
      ctx.textAlign = "center";
      for (const xt of [-3, -2, -1, 0, 1, 2, 3]) {
        if (xt >= land.xMin && xt <= land.xMax) {
          ctx.fillText(String(xt), toX(xt), height - padB + 15);
        }
      }
      ctx.textAlign = "right";
      for (const yt of [-2, -1, 0, 1, 2]) {
        if (yt >= land.yMin && yt <= land.yMax) {
          ctx.fillText(String(yt), padL - 7, toY(yt) + 4);
        }
      }
      ctx.textAlign = "center";
      ctx.fillStyle = colors.text;
      ctx.fillText("Parameter w₁ (gentle curvature)", padL + plotW / 2, height - 3);
      ctx.save();
      ctx.translate(13, padT + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Parameter w₂ (steep)", 0, 0);
      ctx.restore();
    }

    function updateStartFromPointer(evt) {
      const land = LANDSCAPES[currentLandKey];
      const rect = optCanvas.getBoundingClientRect();
      const padL = 44;
      const padR = 18;
      const padT = 16;
      const padB = 30;
      const plotW = rect.width - padL - padR;
      const plotH = rect.height - padT - padB;
      const px = evt.clientX - rect.left;
      const py = evt.clientY - rect.top;
      if (px < padL || px > rect.width - padR || py < padT || py > rect.height - padB) return;
      const w1 = land.xMin + ((px - padL) / plotW) * (land.xMax - land.xMin);
      const w2 = land.yMin + (1 - (py - padT) / plotH) * (land.yMax - land.yMin);
      startPt = [
        Math.max(land.xMin + 0.1, Math.min(land.xMax - 0.1, w1)),
        Math.max(land.yMin + 0.1, Math.min(land.yMax - 0.1, w2)),
      ];
      renderOptimizerLab();
    }

    optCanvas.addEventListener("pointerdown", (e) => {
      isDragging = true;
      optCanvas.setPointerCapture(e.pointerId);
      updateStartFromPointer(e);
    });
    optCanvas.addEventListener("pointermove", (e) => {
      if (isDragging) updateStartFromPointer(e);
    });
    optCanvas.addEventListener("pointerup", () => {
      isDragging = false;
    });

    for (const btn of landBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.landscape;
        if (LANDSCAPES[key]) {
          currentLandKey = key;
          startPt = [...LANDSCAPES[key].defaultStart];
          for (const b of landBtns) {
            b.setAttribute("aria-pressed", b.dataset.landscape === key ? "true" : "false");
          }
          renderOptimizerLab();
        }
      });
    }

    ctrlLr.addEventListener("input", renderOptimizerLab);
    ctrlSteps.addEventListener("input", renderOptimizerLab);
    window.addEventListener("resize", renderOptimizerLab, { passive: true });
    window.addEventListener("lbdl:themechange", renderOptimizerLab);
    renderOptimizerLab();
  }

  /* ======================================================================
     WIDGET 2: Deep Space-Warping Visualizer (Fleuret Fig. 3.4, d = 0..8)
     ====================================================================== */
  const warpCanvas = document.getElementById("warp-canvas");
  if (warpCanvas) {
    const ctx = warpCanvas.getContext("2d");
    const ctrlDepth = document.getElementById("ctrl-warp-depth");
    const valDepth = document.getElementById("val-warp-depth");
    const btnPlay = document.getElementById("btn-warp-play");
    const layerBtns = Array.from(document.querySelectorAll("[data-warp-d]"));

    const metLayer = document.getElementById("warp-met-layer");
    const metAcc = document.getElementById("warp-met-acc");
    const metLoss = document.getElementById("warp-met-loss");
    const metOp = document.getElementById("warp-met-op");

    // Genuine trained 8-layer R^2 -> R^2 Tanh MLP parameters achieving 100.0% linear separability
    const W = [
      [1.0063, -0.1002, 1.1809, 0.9498],
      [1.0527, -0.0675, 0.7733, 1.4637],
      [1.1641, -0.8663, 0.5484, 1.0494],
      [0.6558, 0.2241, 1.1951, 0.8594],
      [0.2317, 0.5262, 0.7282, 1.4311],
      [-0.2848, -0.9422, 0.4895, 1.3318],
      [0.7084, -1.0620, -0.7374, 1.0963],
      [1.0549, -1.0844, -0.9916, 1.0843],
    ];
    const B = [
      [0.1490, -0.0436],
      [-0.0260, -0.3786],
      [-0.4905, -1.0961],
      [0.0406, 0.7802],
      [0.0845, 0.2320],
      [0.0191, -0.0294],
      [0.0020, -0.0019],
      [-0.0047, 0.0047],
    ];
    const FINAL_HEAD = [-5.06, 4.6526, 0.0136];

    // Generate intertwined 2-spiral binary classification point clouds (180 points)
    const DATASET = (() => {
      const pts = [];
      let seed = 42;
      const rand = () => {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed / 4294967296;
      };
      const N = 90;
      for (let c = 0; c < 2; c++) {
        for (let i = 0; i < N; i++) {
          const t = i / (N - 1);
          const r = 0.14 + 0.62 * t;
          const angle = (c === 0 ? 0.4 : 0.4 + Math.PI) + 3.4 * t;
          const nx = (rand() - 0.5) * 0.05;
          const ny = (rand() - 0.5) * 0.05;
          pts.push({ x: r * Math.cos(angle) + nx, y: r * Math.sin(angle) + ny, label: c });
        }
      }
      return pts;
    })();

    // Precompute activations x^(d) for d = 0..8 for all dataset points and background coordinate mesh
    function forwardAllLayers(x0, y0) {
      const traj = [[x0, y0]];
      let x = x0;
      let y = y0;
      for (let d = 0; d < 8; d++) {
        const w = W[d];
        const b = B[d];
        const nx = Math.tanh(w[0] * x + w[1] * y + b[0]);
        const ny = Math.tanh(w[2] * x + w[3] * y + b[1]);
        x = nx;
        y = ny;
        traj.push([x, y]);
      }
      return traj;
    }

    const pointTrajs = DATASET.map((p) => ({
      label: p.label,
      layers: forwardAllLayers(p.x, p.y),
    }));

    // Build deformed 2D coordinate grid lines in [-0.95, 0.95]^2
    const GRID_LINES = (() => {
      const lines = [];
      const ticks = [-0.95, -0.76, -0.57, -0.38, -0.19, 0, 0.19, 0.38, 0.57, 0.76, 0.95];
      const samples = 48;
      for (const fixed of ticks) {
        const vLine = [];
        const hLine = [];
        for (let s = 0; s <= samples; s++) {
          const u = -0.95 + (1.9 * s) / samples;
          vLine.push(forwardAllLayers(fixed, u));
          hLine.push(forwardAllLayers(u, fixed));
        }
        lines.push(vLine, hLine);
      }
      return lines;
    })();

    // Fit a quick logistic linear probe at each integer depth d = 0..8 for live accuracy/BCE readout
    const PROBES = (() => {
      const out = [];
      for (let d = 0; d <= 8; d++) {
        let hw0 = d === 8 ? FINAL_HEAD[0] : 0;
        let hw1 = d === 8 ? FINAL_HEAD[1] : 0;
        let hb = d === 8 ? FINAL_HEAD[2] : 0;
        if (d < 8) {
          for (let it = 0; it < 120; it++) {
            let g0 = 0;
            let g1 = 0;
            let gb = 0;
            for (const pt of pointTrajs) {
              const [px, py] = pt.layers[d];
              const pr = 1 / (1 + Math.exp(-(hw0 * px + hw1 * py + hb)));
              const diff = (pr - pt.label) / pointTrajs.length;
              g0 += diff * px;
              g1 += diff * py;
              gb += diff;
            }
            hw0 -= 1.2 * g0;
            hw1 -= 1.2 * g1;
            hb -= 1.2 * gb;
          }
        }
        let correct = 0;
        let bce = 0;
        for (const pt of pointTrajs) {
          const [px, py] = pt.layers[d];
          const logit = hw0 * px + hw1 * py + hb;
          const pr = 1 / (1 + Math.exp(-logit));
          if ((logit >= 0 ? 1 : 0) === pt.label) correct++;
          bce += -(pt.label * Math.log(pr + 1e-9) + (1 - pt.label) * Math.log(1 - pr + 1e-9)) / pointTrajs.length;
        }
        out.push({ w0: hw0, w1: hw1, b: hb, acc: (correct / pointTrajs.length) * 100, bce });
      }
      return out;
    })();

    const STAGE_NOTES = [
      "Raw intertwined spirals in ℝ² (non-separable)",
      "Layer 1: Initial shear & vertical elongation",
      "Layer 2: Outer red loop pushed toward tanh boundary",
      "Layer 3: Folding spiral tips along opposite walls",
      "Layer 4: Unrolling inner hook across the square",
      "Layer 5: Compressing classes onto opposing edges",
      "Layer 6: Diagonal lens formation separates branches",
      "Layer 7: Tightening margin between manifolds",
      "Layer 8: 100% linearly separable by final affine line!",
    ];

    function interpLayer(layersArr, dFloat) {
      const d0 = Math.min(8, Math.max(0, Math.floor(dFloat)));
      const d1 = Math.min(8, d0 + 1);
      const alpha = dFloat - d0;
      const p0 = layersArr[d0];
      const p1 = layersArr[d1];
      return [p0[0] * (1 - alpha) + p1[0] * alpha, p0[1] * (1 - alpha) + p1[1] * alpha];
    }

    let animFrame = null;

    function syncLayerButtons(dFloat) {
      const rounded = Math.round(dFloat);
      const isExact = Math.abs(dFloat - rounded) < 0.03;
      for (const b of layerBtns) {
        const target = Number(b.dataset.warpD);
        b.setAttribute("aria-pressed", isExact && target === rounded ? "true" : "false");
      }
    }

    function renderWarping() {
      const dFloat = Number(ctrlDepth.value);
      valDepth.textContent = `d = ${dFloat.toFixed(2)}`;
      syncLayerButtons(dFloat);

      const dNearest = Math.round(dFloat);
      const d0 = Math.floor(dFloat);
      const d1 = Math.min(8, d0 + 1);
      const alpha = dFloat - d0;

      const accInterp = PROBES[d0].acc * (1 - alpha) + PROBES[d1].acc * alpha;
      const bceInterp = PROBES[d0].bce * (1 - alpha) + PROBES[d1].bce * alpha;

      metLayer.textContent =
        Math.abs(dFloat - dNearest) < 0.03
          ? dNearest === 0
            ? "d = 0 (Input)"
            : dNearest === 8
              ? "d = 8 (Output)"
              : `d = ${dNearest}`
          : `d = ${dFloat.toFixed(2)}`;
      metAcc.textContent = `${accInterp.toFixed(1)}%`;
      metAcc.style.color = accInterp > 99 ? "var(--accent-green)" : "var(--text-primary)";
      metLoss.textContent = bceInterp.toFixed(3);
      metOp.textContent = STAGE_NOTES[dNearest];

      const rect = warpCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(180, Math.floor(rect.height));
      if (warpCanvas.width !== Math.floor(width * dpr) || warpCanvas.height !== Math.floor(height * dpr)) {
        warpCanvas.width = Math.floor(width * dpr);
        warpCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();

      // Left main square: live morphed space at dFloat; Right mini strip: 3 reference snapshots (d=0, d=4, d=8) on wide viewports
      const showMiniStrip = width >= 540;
      const mainSize = Math.min(height - 28, showMiniStrip ? width * 0.58 : width - 32);
      const mainX = showMiniStrip ? Math.floor((width * 0.62 - mainSize) / 2) + 8 : Math.floor((width - mainSize) / 2);
      const mainY = Math.floor((height - mainSize) / 2);

      function drawSpacePanel(px, py, size, depthVal, showPointsRadius, labelText) {
        const toSX = (x) => px + ((x + 1.08) / 2.16) * size;
        const toSY = (y) => py + (1 - (y + 1.08) / 2.16) * size;

        // Subtle [-1, 1]^2 tanh asymptotic box
        ctx.strokeStyle = colors.grid;
        ctx.lineWidth = 1;
        ctx.strokeRect(toSX(-1), toSY(1), toSX(1) - toSX(-1), toSY(-1) - toSY(1));

        // Deformed coordinate mesh
        ctx.strokeStyle = colors.axis;
        ctx.lineWidth = showPointsRadius > 2.5 ? 1.05 : 0.75;
        ctx.globalAlpha = 0.62;
        for (const line of GRID_LINES) {
          ctx.beginPath();
          for (let i = 0; i < line.length; i++) {
            const [gx, gy] = interpLayer(line[i], depthVal);
            if (i === 0) ctx.moveTo(toSX(gx), toSY(gy));
            else ctx.lineTo(toSX(gx), toSY(gy));
          }
          ctx.stroke();
        }
        ctx.globalAlpha = 1;

        // If near d >= 7.2, fade in the final oblique linear classifier hyperplane!
        if (depthVal >= 7.1) {
          const fade = Math.min(1, (depthVal - 7.1) / 0.85);
          const [hw0, hw1, hb] = FINAL_HEAD;
          // Line hw0 * x + hw1 * y + hb = 0 -> y = (-hw0 * x - hb) / hw1
          ctx.save();
          ctx.beginPath();
          ctx.rect(px, py, size, size);
          ctx.clip();
          ctx.strokeStyle = colors.primary;
          ctx.globalAlpha = fade;
          ctx.lineWidth = showPointsRadius > 2.5 ? 2.2 : 1.5;
          ctx.beginPath();
          const xA = -1.08;
          const xB = 1.08;
          ctx.moveTo(toSX(xA), toSY((-hw0 * xA - hb) / hw1));
          ctx.lineTo(toSX(xB), toSY((-hw0 * xB - hb) / hw1));
          ctx.stroke();
          ctx.restore();
        }

        // Class 0 (blue) and Class 1 (warm red) transformed samples
        for (const pt of pointTrajs) {
          const [vx, vy] = interpLayer(pt.layers, depthVal);
          ctx.fillStyle = pt.label === 0 ? colors.accent : colors.warm;
          ctx.beginPath();
          ctx.arc(toSX(vx), toSY(vy), showPointsRadius, 0, Math.PI * 2);
          ctx.fill();
        }

        if (labelText) {
          ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
          ctx.fillStyle = colors.text;
          ctx.textAlign = "center";
          ctx.fillText(labelText, px + size / 2, py + size + 13);
        }
      }

      drawSpacePanel(mainX, mainY - 4, mainSize, dFloat, 3.2, `Active Representation (d = ${dFloat.toFixed(2)})`);

      if (showMiniStrip) {
        const stripX = Math.floor(width * 0.65);
        const availH = height - 24;
        const miniSize = Math.min(Math.floor((availH - 36) / 3), width - stripX - 24);
        const snapshots = [
          { d: 0, title: "d = 0 (Input)" },
          { d: 4, title: "d = 4 (Mid)" },
          { d: 8, title: "d = 8 (Linear cut)" },
        ];
        const totalBlockH = snapshots.length * miniSize + (snapshots.length - 1) * 18;
        let curY = Math.floor((height - totalBlockH) / 2) - 4;
        for (const snap of snapshots) {
          drawSpacePanel(stripX + Math.floor((width - stripX - miniSize) / 2) - 6, curY, miniSize, snap.d, 1.7, snap.title);
          curY += miniSize + 19;
        }
      }
    }

    function stopAnimation() {
      if (animFrame !== null) {
        cancelAnimationFrame(animFrame);
        animFrame = null;
      }
      btnPlay.setAttribute("aria-pressed", "false");
      btnPlay.textContent = "▶ Animate d = 0 → 8";
    }

    btnPlay.addEventListener("click", () => {
      if (animFrame !== null) {
        stopAnimation();
        return;
      }
      let cur = Number(ctrlDepth.value);
      if (cur >= 7.95) cur = 0;
      btnPlay.setAttribute("aria-pressed", "true");
      btnPlay.textContent = "⏸ Pause";

      let lastTs = performance.now();
      const tick = (now) => {
        const dt = (now - lastTs) / 1000;
        lastTs = now;
        cur += dt * 1.45; // ~5.5 seconds from d=0 to d=8
        if (cur >= 8) {
          ctrlDepth.value = "8";
          renderWarping();
          stopAnimation();
          return;
        }
        ctrlDepth.value = cur.toFixed(2);
        renderWarping();
        animFrame = requestAnimationFrame(tick);
      };
      animFrame = requestAnimationFrame(tick);
    });

    for (const btn of layerBtns) {
      btn.addEventListener("click", () => {
        stopAnimation();
        ctrlDepth.value = btn.dataset.warpD;
        renderWarping();
      });
    }

    ctrlDepth.addEventListener("input", () => {
      stopAnimation();
      renderWarping();
    });

    window.addEventListener("resize", renderWarping, { passive: true });
    window.addEventListener("lbdl:themechange", renderWarping);
    renderWarping();
  }

  /* ======================================================================
     WIDGET 3: Parallel Training VRAM Calculator (Single vs DDP vs FSDP)
     ====================================================================== */
  const vramBarsEl = document.getElementById("vram-bars");
  if (vramBarsEl) {
    const paramBtns = Array.from(document.querySelectorAll("[data-params]"));
    const gpuBtns = Array.from(document.querySelectorAll("[data-gpus]"));

    const metUnsharded = document.getElementById("vram-met-unsharded");
    const metDdp = document.getElementById("vram-met-ddp");
    const metFsdp = document.getElementById("vram-met-fsdp");
    const metHeadroom = document.getElementById("vram-met-headroom");

    const GPU_CAP_GB = 80.0;
    // Approximate layer counts for realistic single-layer transient FSDP all-gather buffer
    const LAYER_COUNTS = { 1: 22, 7: 32, 30: 60, 70: 80 };

    let selectedParamsB = 7;
    let selectedGpus = 8;

    function buildBarRow(title, subtitle, weightsGb, gradsGb, optGb, fits) {
      const totalGb = weightsGb + gradsGb + optGb;
      const row = document.createElement("div");
      row.className = "bit-row";

      const header = document.createElement("div");
      header.className = "bit-row__header";

      const leftStrong = document.createElement("strong");
      leftStrong.textContent = title;

      const rightSpan = document.createElement("span");
      rightSpan.style.fontFamily = "var(--font-mono)";
      rightSpan.style.fontWeight = "700";
      rightSpan.style.color = fits ? "var(--accent-green)" : "var(--accent-warm)";
      rightSpan.textContent = fits
        ? `${totalGb.toFixed(1)} / 80 GB — FITS (${(GPU_CAP_GB - totalGb).toFixed(1)} GB free for activations)`
        : `${totalGb.toFixed(1)} / 80 GB — OOM (${(totalGb / GPU_CAP_GB).toFixed(1)}× GPU capacity!)`;

      header.append(leftStrong, rightSpan);

      const bar = document.createElement("div");
      bar.className = "bit-bar";
      if (!fits) {
        bar.style.borderColor = "var(--accent-warm)";
      }

      // Scale segments against max(80 GB, totalGb) so OOM bars show exact internal ratio while highlighting overflow
      const scaleDenom = Math.max(GPU_CAP_GB, totalGb);
      const addSeg = (gb, cls, label) => {
        if (gb <= 0.01) return;
        const seg = document.createElement("div");
        seg.className = `bit-seg ${cls}`;
        seg.style.flex = String(gb / scaleDenom);
        seg.title = `${label}: ${gb.toFixed(2)} GB`;
        if (gb / scaleDenom > 0.11) {
          seg.textContent = `${gb.toFixed(1)}G`;
        }
        bar.appendChild(seg);
      };

      addSeg(weightsGb, "bit-seg--exp", "BF16 Weights");
      addSeg(gradsGb, "bit-seg--sign", "BF16 Gradients");
      addSeg(optGb, "bit-seg--man", "FP32 Master + Adam m,v");

      if (fits && GPU_CAP_GB - totalGb > 0.2) {
        const freeGb = GPU_CAP_GB - totalGb;
        const freeSeg = document.createElement("div");
        freeSeg.className = "bit-seg bit-seg--unused";
        freeSeg.style.flex = String(freeGb / GPU_CAP_GB);
        freeSeg.textContent = freeGb > 12 ? `${freeGb.toFixed(1)} GB activation headroom` : `${freeGb.toFixed(0)}G free`;
        bar.appendChild(freeSeg);
      }

      const sub = document.createElement("div");
      sub.style.fontSize = "0.76rem";
      sub.style.color = "var(--text-secondary)";
      sub.textContent = subtitle;

      row.append(header, bar, sub);
      return row;
    }

    function renderVramCalculator() {
      const P = selectedParamsB; // in billions
      const M = selectedGpus;

      // Unsharded mixed-precision Adam state: 2B weights + 2B grads + 12B FP32 master & m,v = 16 GB per 1B params
      const unshardedW = 2 * P;
      const unshardedG = 2 * P;
      const unshardedOpt = 12 * P;
      const unshardedTotal = 16 * P;

      // FSDP shards W, G, Opt across M GPUs + transient all-gather of ~2 layers (prefetch + active) of BF16 weights & grads
      const layers = LAYER_COUNTS[P] || 32;
      const transientGatherGb = M > 1 ? Math.min(unshardedW, (4 * P) / layers) : 0;
      const fsdpW = unshardedW / M + transientGatherGb;
      const fsdpG = unshardedG / M;
      const fsdpOpt = unshardedOpt / M;
      const fsdpTotal = fsdpW + fsdpG + fsdpOpt;

      const ddpFits = unshardedTotal <= GPU_CAP_GB * 0.95;
      const fsdpFits = fsdpTotal <= GPU_CAP_GB * 0.95;

      metUnsharded.textContent = `${unshardedTotal.toFixed(1)} GB`;
      metDdp.textContent = ddpFits ? `${unshardedTotal.toFixed(1)} GB / GPU` : `${unshardedTotal.toFixed(1)} GB (OOM!)`;
      metDdp.style.color = ddpFits ? "var(--text-primary)" : "var(--accent-warm)";

      metFsdp.textContent = fsdpFits ? `${fsdpTotal.toFixed(1)} GB / GPU` : `${fsdpTotal.toFixed(1)} GB (OOM!)`;
      metFsdp.style.color = fsdpFits ? "var(--accent-green)" : "var(--accent-warm)";

      if (fsdpFits) {
        metHeadroom.textContent = `${(GPU_CAP_GB - fsdpTotal).toFixed(1)} GB / GPU`;
        metHeadroom.style.color = "var(--accent-green)";
      } else {
        metHeadroom.textContent = "0 GB (Add more GPUs!)";
        metHeadroom.style.color = "var(--accent-warm)";
      }

      vramBarsEl.replaceChildren(
        buildBarRow(
          `1 · Single GPU (${P}B Model)`,
          `Unsharded: ${unshardedW.toFixed(1)}G BF16 weights + ${unshardedG.toFixed(1)}G BF16 grads + ${unshardedOpt.toFixed(1)}G FP32 master & Adam (m, v)`,
          unshardedW,
          unshardedG,
          unshardedOpt,
          ddpFits
        ),
        buildBarRow(
          `2 · DDP across ${M} × 80 GB GPU${M > 1 ? "s" : ""}`,
          M === 1
            ? "At 1 GPU, DDP is identical to Single GPU."
            : `Splits batch ${M} ways for throughput, but replicates all ${unshardedTotal.toFixed(1)} GB of state on EVERY GPU!`,
          unshardedW,
          unshardedG,
          unshardedOpt,
          ddpFits
        ),
        buildBarRow(
          `3 · FSDP across ${M} × 80 GB GPU${M > 1 ? "s" : ""} (Sharded ÷ ${M})`,
          M === 1
            ? "With 1 GPU there are no peers to shard across—increase N_GPU above!"
            : `Each GPU holds ${(16 * P / M).toFixed(2)}G shard + ~${transientGatherGb.toFixed(2)}G transient layer all-gather buffer (freed right after compute).`,
          fsdpW,
          fsdpG,
          fsdpOpt,
          fsdpFits
        )
      );
    }

    for (const btn of paramBtns) {
      btn.addEventListener("click", () => {
        selectedParamsB = Number(btn.dataset.params);
        for (const b of paramBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderVramCalculator();
      });
    }

    for (const btn of gpuBtns) {
      btn.addEventListener("click", () => {
        selectedGpus = Number(btn.dataset.gpus);
        for (const b of gpuBtns) {
          b.setAttribute("aria-pressed", b === btn ? "true" : "false");
        }
        renderVramCalculator();
      });
    }

    renderVramCalculator();
  }
})();
