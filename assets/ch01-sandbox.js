(() => {
  const canvas = document.getElementById("basis-canvas");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");

  // Controls
  const sliderN = document.getElementById("ctrl-n");
  const sliderK = document.getElementById("ctrl-k");
  const sliderSigma = document.getElementById("ctrl-sigma");
  const sliderLambda = document.getElementById("ctrl-lambda");

  const valN = document.getElementById("val-n");
  const valK = document.getElementById("val-k");
  const valSigma = document.getElementById("val-sigma");
  const valLambda = document.getElementById("val-lambda");

  const metricTrain = document.getElementById("metric-train");
  const metricTest = document.getElementById("metric-test");
  const metricNorm = document.getElementById("metric-norm");
  const metricRegime = document.getElementById("metric-regime");

  const presetButtons = Array.from(document.querySelectorAll("[data-preset]"));
  const btnResample = document.getElementById("btn-resample");

  // Ground-truth dome function inspired by Fleuret Figures 1.1 & 1.2
  function trueTarget(x) {
    if (x <= 0.18 || x >= 0.82) return 0;
    const u = (x - 0.5) / 0.32;
    return Math.max(0, 1 - u * u);
  }

  // Deterministic PRNG so presets reproduce reliably, with seed bump on resample
  let seed = 42;
  function mulberry32(a) {
    return function () {
      let t = (a += 0x6d2b79f5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  let samples = [];

  function generateSamples(n, mode = "random") {
    if (mode === "fig12") {
      // Sparse clustered points leaving a middle gap, matching Figure 1.2's failure mode
      const xs = [0.14, 0.33, 0.42, 0.67, 0.69, 0.73];
      samples = xs.map((x) => ({ x, y: trueTarget(x) }));
      return;
    }
    const rand = mulberry32(seed);
    samples = [];
    for (let i = 0; i < n; i++) {
      const x = 0.05 + 0.9 * rand();
      const noise = (rand() + rand() - 1) * 0.045;
      const y = Math.max(-0.08, trueTarget(x) + noise);
      samples.push({ x, y });
    }
    samples.sort((a, b) => a.x - b.x);
  }

  function gaussianBasis(x, center, sigma) {
    const z = (x - center) / sigma;
    return Math.exp(-0.5 * z * z);
  }

  function getCenters(K) {
    if (K === 1) return [0.5];
    const centers = [];
    const start = 0.16;
    const end = 0.84;
    for (let k = 0; k < K; k++) {
      centers.push(start + ((end - start) * k) / (K - 1));
    }
    return centers;
  }

  // Solve (Phi^T Phi + (lambda + eps) I) w = Phi^T y via Gaussian elimination with partial pivoting
  function solveLinearSystem(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);

    for (let col = 0; col < n; col++) {
      let maxRow = col;
      let maxVal = Math.abs(M[col][col]);
      for (let row = col + 1; row < n; row++) {
        const v = Math.abs(M[row][col]);
        if (v > maxVal) {
          maxVal = v;
          maxRow = row;
        }
      }
      if (maxRow !== col) {
        const tmp = M[col];
        M[col] = M[maxRow];
        M[maxRow] = tmp;
      }

      const pivot = M[col][col] || 1e-12;
      for (let row = col + 1; row < n; row++) {
        const factor = M[row][col] / pivot;
        for (let j = col; j <= n; j++) {
          M[row][j] -= factor * M[col][j];
        }
      }
    }

    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let sum = M[i][n];
      for (let j = i + 1; j < n; j++) {
        sum -= M[i][j] * x[j];
      }
      x[i] = sum / (M[i][i] || 1e-12);
    }
    return x;
  }

  function fitModel(K, sigma, lambda) {
    const centers = getCenters(K);
    const N = Math.max(1, samples.length);

    const AtA = Array.from({ length: K }, () => new Array(K).fill(0));
    const Aty = new Array(K).fill(0);

    for (const pt of samples) {
      const phi = centers.map((c) => gaussianBasis(pt.x, c, sigma));
      for (let i = 0; i < K; i++) {
        Aty[i] += phi[i] * pt.y;
        for (let j = 0; j < K; j++) {
          AtA[i][j] += phi[i] * phi[j];
        }
      }
    }

    // Tiny numerical floor 1e-9 so exact lambda=0 still solves singular matrices cleanly
    const reg = lambda * N + 1e-9;
    for (let i = 0; i < K; i++) {
      AtA[i][i] += reg;
    }

    const weights = solveLinearSystem(AtA, Aty);
    return {
      centers,
      weights,
      predict(x) {
        let s = 0;
        for (let k = 0; k < K; k++) {
          s += weights[k] * gaussianBasis(x, centers[k], sigma);
        }
        return s;
      },
    };
  }

  function readThemeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      bg: cs.getPropertyValue("--bg-canvas").trim() || "#fcfbf9",
      grid: cs.getPropertyValue("--border-subtle").trim() || "#e4dfd5",
      textMuted: cs.getPropertyValue("--text-muted").trim() || "#787368",
      dot: cs.getPropertyValue("--text-primary").trim() || "#1c1b18",
      basis: cs.getPropertyValue("--accent").trim() || "#1d4ed8",
      fit: cs.getPropertyValue("--accent-warm").trim() || "#b91c1c",
      truth: cs.getPropertyValue("--text-secondary").trim() || "#57534a",
    };
  }

  function render() {
    const K = Number(sliderK.value);
    const sigma = Number(sliderSigma.value);
    const lambda = Number(sliderLambda.value);

    valN.textContent = String(samples.length);
    valK.textContent = String(K);
    valSigma.textContent = sigma.toFixed(2);
    valLambda.textContent = lambda === 0 ? "0 (none)" : lambda.toFixed(4);

    const model = fitModel(K, sigma, lambda);

    // Compute metrics
    let trainSq = 0;
    for (const pt of samples) {
      const err = pt.y - model.predict(pt.x);
      trainSq += err * err;
    }
    const trainMSE = samples.length > 0 ? trainSq / samples.length : 0;

    let testSq = 0;
    const gridSteps = 200;
    for (let i = 0; i <= gridSteps; i++) {
      const x = i / gridSteps;
      const err = trueTarget(x) - model.predict(x);
      testSq += err * err;
    }
    const testMSE = testSq / (gridSteps + 1);
    const wNorm = Math.hypot(...model.weights);

    metricTrain.textContent = trainMSE.toFixed(4);
    metricTest.textContent = testMSE.toFixed(4);
    metricNorm.textContent = wNorm > 999 ? wNorm.toExponential(1) : wNorm.toFixed(2);

    if (testMSE > 0.045 && trainMSE > 0.03) {
      metricRegime.textContent = "Underfitting";
      metricRegime.style.color = "var(--accent-amber)";
    } else if (testMSE > Math.max(0.018, trainMSE * 3.2)) {
      metricRegime.textContent = "Overfitting";
      metricRegime.style.color = "var(--accent-warm)";
    } else {
      metricRegime.textContent = "Well-fitted";
      metricRegime.style.color = "var(--accent-green)";
    }

    // Setup high-DPI canvas
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, Math.floor(rect.width));
    const height = Math.max(180, Math.floor(rect.height));
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const colors = readThemeColors();
    ctx.clearRect(0, 0, width, height);

    const padX = 28;
    const padTop = 22;
    const padBottom = 26;
    const plotW = width - padX * 2;
    const plotH = height - padTop - padBottom;

    // Coordinate mapping: x in [0, 1], y in [-0.25, 1.65]
    const yMin = -0.22;
    const yMax = 1.62;
    const toX = (x) => padX + x * plotW;
    const toY = (y) => padTop + (1 - (y - yMin) / (yMax - yMin)) * plotH;

    // Baseline y = 0
    ctx.strokeStyle = colors.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, toY(0));
    ctx.lineTo(width - padX, toY(0));
    ctx.stroke();

    // 1. Draw basis functions f_k(x) (unweighted, height ~0.42 like Fleuret Fig 1.1)
    ctx.strokeStyle = colors.basis;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.5;
    for (const c of model.centers) {
      ctx.beginPath();
      for (let i = 0; i <= 160; i++) {
        const x = i / 160;
        const y = 0.42 * gaussianBasis(x, c, sigma);
        if (i === 0) ctx.moveTo(toX(x), toY(y));
        else ctx.lineTo(toX(x), toY(y));
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // 2. Draw true underlying structure (thin curve)
    ctx.strokeStyle = colors.truth;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = i / 200;
      const y = trueTarget(x);
      if (i === 0) ctx.moveTo(toX(x), toY(y));
      else ctx.lineTo(toX(x), toY(y));
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Draw fitted model f(x; w*) (bold red curve)
    ctx.strokeStyle = colors.fit;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= 240; i++) {
      const x = i / 240;
      const y = Math.max(-0.8, Math.min(2.4, model.predict(x)));
      if (i === 0) ctx.moveTo(toX(x), toY(y));
      else ctx.lineTo(toX(x), toY(y));
    }
    ctx.stroke();

    // 4. Draw training set dots
    ctx.fillStyle = colors.dot;
    for (const pt of samples) {
      ctx.beginPath();
      ctx.arc(toX(pt.x), toY(pt.y), 3.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function setActivePreset(name) {
    for (const btn of presetButtons) {
      btn.setAttribute("aria-pressed", btn.dataset.preset === name ? "true" : "false");
    }
  }

  const presets = {
    fig11() {
      sliderN.value = "40";
      sliderK.value = "6";
      sliderSigma.value = "0.09";
      sliderLambda.value = "0";
      generateSamples(40, "random");
    },
    fig12() {
      sliderN.value = "6";
      sliderK.value = "6";
      sliderSigma.value = "0.09";
      sliderLambda.value = "0";
      generateSamples(6, "fig12");
    },
    underfit() {
      sliderN.value = "40";
      sliderK.value = "2";
      sliderSigma.value = "0.24";
      sliderLambda.value = "0";
      generateSamples(40, "random");
    },
    regularized() {
      sliderN.value = "6";
      sliderK.value = "6";
      sliderSigma.value = "0.09";
      sliderLambda.value = "0.025";
      generateSamples(6, "fig12");
    },
  };

  for (const btn of presetButtons) {
    btn.addEventListener("click", () => {
      const key = btn.dataset.preset;
      if (presets[key]) {
        presets[key]();
        setActivePreset(key);
        render();
      }
    });
  }

  sliderN.addEventListener("input", () => {
    setActivePreset("");
    generateSamples(Number(sliderN.value), "random");
    render();
  });

  for (const el of [sliderK, sliderSigma, sliderLambda]) {
    el.addEventListener("input", () => {
      setActivePreset("");
      render();
    });
  }

  if (btnResample) {
    btnResample.addEventListener("click", () => {
      seed += 17;
      setActivePreset("");
      generateSamples(Number(sliderN.value), "random");
      render();
    });
  }

  // Click on canvas to add a custom sample point!
  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const padX = 28;
    const padTop = 22;
    const padBottom = 26;
    const plotW = rect.width - padX * 2;
    const plotH = rect.height - padTop - padBottom;
    const yMin = -0.22;
    const yMax = 1.62;

    const x = (e.clientX - rect.left - padX) / plotW;
    const y = yMin + (1 - (e.clientY - rect.top - padTop) / plotH) * (yMax - yMin);
    if (x >= 0.01 && x <= 0.99) {
      samples.push({ x, y });
      sliderN.value = String(Math.min(60, samples.length));
      setActivePreset("");
      render();
    }
  });

  window.addEventListener("resize", render, { passive: true });
  window.addEventListener("lbdl:themechange", render);

  // Initialize with Figure 1.1 preset
  presets.fig11();
  setActivePreset("fig11");
  render();
})();
