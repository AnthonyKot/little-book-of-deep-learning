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
      amber: cs.getPropertyValue("--accent-amber").trim() || "#b45309",
    };
  }

  /* ======================================================================
     WIDGET 1: Autoregressive Token Sampling & Temperature / Top-p Lab
     ====================================================================== */
  const sampCanvas = document.getElementById("sampling-canvas");
  if (sampCanvas) {
    const ctx = sampCanvas.getContext("2d");
    const ctrlTemp = document.getElementById("ctrl-temp");
    const ctrlTopP = document.getElementById("ctrl-topp");
    const valTemp = document.getElementById("val-temp");
    const valTopP = document.getElementById("val-topp");

    const metNucleus = document.getElementById("met-nucleus");
    const metTop1 = document.getElementById("met-top1");
    const metEntropy = document.getElementById("met-entropy");
    const metPerplexity = document.getElementById("met-perplexity");
    const readoutEl = document.getElementById("sampling-readout");

    const btnSampleOne = document.getElementById("btn-sample-one");
    const btnSampleBurst = document.getElementById("btn-sample-burst");
    const btnSampleReset = document.getElementById("btn-sample-reset");
    const promptBtns = Array.from(document.querySelectorAll("[data-prompt]"));

    const PROMPTS = {
      puppy: {
        prefix: "Because her puppy was sick, Jane was",
        candidates: [
          { token: "worried", logit: 6.4 },
          { token: "sad", logit: 5.9 },
          { token: "heartbroken", logit: 5.3 },
          { token: "anxious", logit: 4.8 },
          { token: "crying", logit: 4.1 },
          { token: "staying", logit: 3.3 },
          { token: "exhausted", logit: 2.8 },
          { token: "quiet", logit: 2.3 },
          { token: "delighted", logit: 0.4 },
          { token: "bananas", logit: -0.6 },
        ],
      },
      japan: {
        prefix: "The capital of Japan is",
        candidates: [
          { token: "Tokyo", logit: 9.2 },
          { token: "located", logit: 5.6 },
          { token: "home", logit: 5.0 },
          { token: "a", logit: 4.7 },
          { token: "known", logit: 4.3 },
          { token: "one", logit: 3.8 },
          { token: "Kyoto", logit: 2.9 },
          { token: "famous", logit: 2.6 },
          { token: "Osaka", logit: 1.7 },
          { token: "cheese", logit: -1.1 },
        ],
      },
      water: {
        prefix: "If water is heated to 100 degrees Celsius it turns into",
        candidates: [
          { token: "steam", logit: 7.8 },
          { token: "vapor", logit: 6.9 },
          { token: "a", logit: 5.4 },
          { token: "water", logit: 4.8 },
          { token: "gas", logit: 4.6 },
          { token: "boiling", logit: 3.5 },
          { token: "mist", logit: 2.7 },
          { token: "clouds", logit: 1.9 },
          { token: "ice", logit: 0.7 },
          { token: "granite", logit: -0.9 },
        ],
      },
    };

    let activePromptKey = "puppy";
    let empiricalCounts = new Array(10).fill(0);
    let totalDraws = 0;
    let lastSampledIdx = -1;
    let recentTokens = [];

    function computeDistribution() {
      const tau = Number(ctrlTemp.value);
      const topP = Number(ctrlTopP.value);
      const items = PROMPTS[activePromptKey].candidates;

      const maxLogit = Math.max(...items.map((d) => d.logit));
      const rawExps = items.map((d) => Math.exp((d.logit - maxLogit) / tau));
      const sumExp = rawExps.reduce((a, b) => a + b, 0);
      const baseProbs = rawExps.map((e) => e / sumExp);

      // Sort indices descending by probability for Top-p nucleus selection
      const order = items.map((_, i) => i).sort((a, b) => baseProbs[b] - baseProbs[a]);
      const inNucleus = new Array(items.length).fill(false);
      let cum = 0;
      let nucleusCount = 0;
      for (const idx of order) {
        inNucleus[idx] = true;
        cum += baseProbs[idx];
        nucleusCount++;
        if (cum >= topP - 1e-9) break;
      }

      const keptMass = items.reduce((acc, _, i) => acc + (inNucleus[i] ? baseProbs[i] : 0), 0);
      const finalProbs = items.map((_, i) => (inNucleus[i] ? baseProbs[i] / keptMass : 0));

      let entropyBits = 0;
      for (const p of finalProbs) {
        if (p > 1e-12) entropyBits -= p * Math.log2(p);
      }

      return {
        tau,
        topP,
        items,
        baseProbs,
        finalProbs,
        inNucleus,
        nucleusCount,
        entropyBits,
        perplexity: Math.pow(2, entropyBits),
        topIdx: order[0],
      };
    }

    function sampleOnce(probs) {
      const r = Math.random();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i];
        if (r <= acc) return i;
      }
      return probs.findIndex((p) => p > 0);
    }

    function updateReadout(dist) {
      const prefix = PROMPTS[activePromptKey].prefix;
      if (lastSampledIdx < 0) {
        readoutEl.textContent = `Prompt: "${prefix} ___"  →  Click "Sample Next Token" to draw from P̂(X_t | x_<t)`;
      } else {
        const chosen = dist.items[lastSampledIdx].token;
        const histStr = recentTokens.slice(-6).map((t) => `"${t}"`).join(", ");
        readoutEl.textContent = `Completion: "${prefix} ${chosen}"   |   Total draws: ${totalDraws} (recent: ${histStr})`;
      }
    }

    function renderSamplingLab() {
      const dist = computeDistribution();
      valTemp.textContent = dist.tau.toFixed(2);
      valTopP.textContent = dist.topP.toFixed(2);

      metNucleus.textContent = `${dist.nucleusCount} / ${dist.items.length} tokens`;
      metTop1.textContent = `${(dist.finalProbs[dist.topIdx] * 100).toFixed(1)}% ("${dist.items[dist.topIdx].token}")`;
      metEntropy.textContent = `${dist.entropyBits.toFixed(2)} bits`;
      metPerplexity.textContent = `${dist.perplexity.toFixed(2)} choices`;
      updateReadout(dist);

      const rect = sampCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(240, Math.floor(rect.height));
      if (sampCanvas.width !== Math.floor(width * dpr) || sampCanvas.height !== Math.floor(height * dpr)) {
        sampCanvas.width = Math.floor(width * dpr);
        sampCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const padL = Math.min(138, Math.max(102, Math.floor(width * 0.23)));
      const padR = 96;
      const padT = 28;
      const padB = 26;
      const plotW = Math.max(100, width - padL - padR);
      const plotH = height - padT - padB;
      const rowH = plotH / dist.items.length;

      // Grid lines (0%, 25%, 50%, 75%, 100%)
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = colors.muted;

      for (const pct of [0, 0.25, 0.5, 0.75, 1.0]) {
        const x = padL + pct * plotW;
        ctx.beginPath();
        ctx.moveTo(x, padT - 6);
        ctx.lineTo(x, height - padB);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(`${Math.round(pct * 100)}%`, x, height - 7);
      }

      // Header annotation
      ctx.textAlign = "left";
      ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.text;
      ctx.fillText("Candidate Token (raw logit l_k)", 10, 17);
      ctx.fillText("Renormalized Sampling Probability (solid) vs Raw Softargmax (outline)", padL, 17);

      for (let i = 0; i < dist.items.length; i++) {
        const item = dist.items[i];
        const yCenter = padT + (i + 0.5) * rowH;
        const barH = Math.max(10, Math.min(20, rowH * 0.64));
        const barY = yCenter - barH / 2;

        const baseW = dist.baseProbs[i] * plotW;
        const finalW = dist.finalProbs[i] * plotW;
        const isKept = dist.inNucleus[i];
        const isSampled = i === lastSampledIdx;

        // Token label + logit on left
        ctx.textAlign = "right";
        ctx.font = isKept ? "600 12px ui-monospace, SFMono-Regular, monospace" : "400 11.5px ui-monospace, monospace";
        ctx.fillStyle = isSampled ? colors.warm : isKept ? colors.primary : colors.muted;
        ctx.fillText(`"${item.token}" (${item.logit >= 0 ? "+" : ""}${item.logit.toFixed(1)})`, padL - 10, yCenter + 4);

        // Outline of pre-truncation softargmax probability
        if (baseW > 1) {
          ctx.strokeStyle = colors.axis;
          ctx.lineWidth = 1;
          ctx.strokeRect(padL, barY, baseW, barH);
        }

        // Filled bar for active post-top-p probability
        if (isKept && finalW > 0.5) {
          ctx.fillStyle = isSampled ? colors.warm : colors.accent;
          ctx.globalAlpha = isSampled ? 0.92 : 0.82;
          ctx.fillRect(padL, barY, finalW, barH);
          ctx.globalAlpha = 1;
        }

        // Empirical sample proportion marker if draws > 0
        if (totalDraws > 0 && empiricalCounts[i] > 0) {
          const empFrac = empiricalCounts[i] / totalDraws;
          const empX = padL + empFrac * plotW;
          ctx.fillStyle = colors.green;
          ctx.beginPath();
          ctx.arc(empX, yCenter, 3.6, 0, Math.PI * 2);
          ctx.fill();
        }

        // Probability readout on right
        ctx.textAlign = "left";
        ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
        const labelX = padL + Math.max(baseW, finalW) + 7;
        if (isKept) {
          ctx.fillStyle = isSampled ? colors.warm : colors.text;
          const drawTag = totalDraws > 0 && empiricalCounts[i] > 0 ? ` [${empiricalCounts[i]}×]` : "";
          ctx.fillText(`${(dist.finalProbs[i] * 100).toFixed(1)}%${drawTag}`, Math.min(width - padR + 6, labelX), yCenter + 4);
        } else {
          ctx.fillStyle = colors.muted;
          ctx.fillText(`pruned (${(dist.baseProbs[i] * 100).toFixed(1)}%)`, Math.min(width - padR + 2, labelX), yCenter + 4);
        }
      }
    }

    function resetDraws() {
      empiricalCounts = new Array(10).fill(0);
      totalDraws = 0;
      lastSampledIdx = -1;
      recentTokens = [];
    }

    for (const btn of promptBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.prompt;
        if (PROMPTS[key]) {
          activePromptKey = key;
          for (const b of promptBtns) {
            b.setAttribute("aria-pressed", b.dataset.prompt === key ? "true" : "false");
          }
          resetDraws();
          renderSamplingLab();
        }
      });
    }

    btnSampleOne.addEventListener("click", () => {
      const dist = computeDistribution();
      const idx = sampleOnce(dist.finalProbs);
      if (idx >= 0) {
        lastSampledIdx = idx;
        empiricalCounts[idx]++;
        totalDraws++;
        recentTokens.push(dist.items[idx].token);
      }
      renderSamplingLab();
    });

    btnSampleBurst.addEventListener("click", () => {
      const dist = computeDistribution();
      for (let k = 0; k < 50; k++) {
        const idx = sampleOnce(dist.finalProbs);
        if (idx >= 0) {
          lastSampledIdx = idx;
          empiricalCounts[idx]++;
          totalDraws++;
          if (k >= 46) recentTokens.push(dist.items[idx].token);
        }
      }
      renderSamplingLab();
    });

    btnSampleReset.addEventListener("click", () => {
      resetDraws();
      renderSamplingLab();
    });

    ctrlTemp.addEventListener("input", renderSamplingLab);
    ctrlTopP.addEventListener("input", renderSamplingLab);
    window.addEventListener("resize", renderSamplingLab, { passive: true });
    window.addEventListener("lbdl:themechange", renderSamplingLab);
    renderSamplingLab();
  }

  /* ======================================================================
     WIDGET 2: 2D Denoising Diffusion Trajectory Lab (Fig. 7.2 & Eq. 7.1)
     ====================================================================== */
  const diffCanvas = document.getElementById("diffusion-canvas");
  if (diffCanvas) {
    const ctx = diffCanvas.getContext("2d");
    const btnForward = document.getElementById("btn-diff-forward");
    const btnReverse = document.getElementById("btn-diff-reverse");
    const btnStepBack = document.getElementById("btn-diff-step-back");
    const btnReset = document.getElementById("btn-diff-reset");
    const btnMseCompare = document.getElementById("btn-mse-compare");
    const manifoldBtns = Array.from(document.querySelectorAll("[data-manifold]"));

    const ctrlStoch = document.getElementById("ctrl-stoch");
    const ctrlSpeed = document.getElementById("ctrl-speed");
    const valStoch = document.getElementById("val-stoch");
    const valSpeed = document.getElementById("val-speed");

    const metStep = document.getElementById("met-diff-step");
    const metSignal = document.getElementById("met-signal-weight");
    const metVar = document.getElementById("met-emp-var");
    const metDist = document.getElementById("met-manifold-dist");

    const NUM_PARTICLES = 250;
    const T_STEPS = 50;
    const HERO_COUNT = 6;

    // Variance-preserving noise schedule beta_1 .. beta_T (index 1..T)
    const betas = [0];
    const alphas = [1];
    const alphaBars = [1];
    for (let t = 1; t <= T_STEPS; t++) {
      const frac = (t - 1) / (T_STEPS - 1);
      const b = 0.012 + 0.165 * Math.pow(frac, 1.5);
      betas.push(b);
      alphas.push(1 - b);
      alphaBars.push(alphaBars[t - 1] * (1 - b));
    }

    function randn() {
      let u = 0;
      let v = 0;
      while (u === 0) u = Math.random();
      while (v === 0) v = Math.random();
      return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }

    function buildManifold(kind) {
      const raw = [];
      for (let i = 0; i < NUM_PARTICLES; i++) {
        if (kind === "ring") {
          const mode = i % 3;
          const within = (i / NUM_PARTICLES) - 0.5;
          const baseAngle = (mode * 2 * Math.PI) / 3 + 0.35;
          const theta = baseAngle + within * 1.15;
          const r = 1.42 + 0.03 * Math.sin(i * 7.3);
          raw.push([r * Math.cos(theta), r * Math.sin(theta)]);
        } else {
          // Twin opposing concentric/crescent arcs with empty center at (0, 0)
          const upper = i % 2 === 0;
          const u = Math.floor(i / 2) / (NUM_PARTICLES / 2 - 1); // 0..1
          const angle = (u - 0.5) * Math.PI * 0.84;
          if (upper) {
            raw.push([1.35 * Math.sin(angle) - 0.18, 0.72 + 0.55 * Math.cos(angle)]);
          } else {
            raw.push([1.35 * Math.sin(angle) + 0.18, -0.72 - 0.55 * Math.cos(angle)]);
          }
        }
      }

      // Normalize strictly to empirical mean (0, 0) and unit variance (1, 1) per Fleuret p. 145
      let mx = 0;
      let my = 0;
      for (const [x, y] of raw) {
        mx += x;
        my += y;
      }
      mx /= raw.length;
      my /= raw.length;

      let vx = 0;
      let vy = 0;
      for (const [x, y] of raw) {
        vx += (x - mx) * (x - mx);
        vy += (y - my) * (y - my);
      }
      const sx = Math.sqrt(vx / raw.length);
      const sy = Math.sqrt(vy / raw.length);

      return raw.map(([x, y]) => [(x - mx) / sx, (y - my) / sy]);
    }

    let currentManifoldKey = "arcs";
    let anchorPoints = buildManifold(currentManifoldKey);
    let particles = anchorPoints.map(([x, y]) => [x, y]);
    let mseCollapsePoints = [];
    let heroTrails = Array.from({ length: HERO_COUNT }, () => []);
    let currentT = 0;
    let showMseCompare = false;
    let animMode = null; // "forward" | "reverse" | null
    let animRaf = 0;
    let lastTickMs = 0;

    function stopAnim() {
      animMode = null;
      if (animRaf) {
        cancelAnimationFrame(animRaf);
        animRaf = 0;
      }
    }

    // Exact conditional expectation E[x_0 | x_t] under the empirical data distribution p(x_0)
    function computePosteriorMeanX0(xt, t) {
      if (t <= 0) return [xt[0], xt[1]];
      const ab = alphaBars[t];
      const sqrtAb = Math.sqrt(ab);
      const denom = 2 * Math.max(1e-6, 1 - ab);

      let maxLogW = -Infinity;
      const logWs = new Array(anchorPoints.length);
      for (let m = 0; m < anchorPoints.length; m++) {
        const dx = xt[0] - sqrtAb * anchorPoints[m][0];
        const dy = xt[1] - sqrtAb * anchorPoints[m][1];
        const lw = -(dx * dx + dy * dy) / denom;
        logWs[m] = lw;
        if (lw > maxLogW) maxLogW = lw;
      }

      let sumW = 0;
      let ex = 0;
      let ey = 0;
      for (let m = 0; m < anchorPoints.length; m++) {
        const w = Math.exp(logWs[m] - maxLogW);
        sumW += w;
        ex += w * anchorPoints[m][0];
        ey += w * anchorPoints[m][1];
      }
      return [ex / sumW, ey / sumW];
    }

    function refreshMseCollapseFromNoise(noiseCloud, tRef) {
      const tUse = Math.max(1, tRef);
      mseCollapsePoints = noiseCloud.map((p) => computePosteriorMeanX0(p, tUse));
    }

    function stepForwardOnce() {
      if (currentT >= T_STEPS) return false;
      const nextT = currentT + 1;
      const b = betas[nextT];
      const scaleSig = Math.sqrt(1 - b);
      const scaleNoise = Math.sqrt(b);

      for (let i = 0; i < particles.length; i++) {
        particles[i] = [
          scaleSig * particles[i][0] + scaleNoise * randn(),
          scaleSig * particles[i][1] + scaleNoise * randn(),
        ];
      }
      currentT = nextT;
      heroTrails = Array.from({ length: HERO_COUNT }, () => []);
      if (currentT === T_STEPS) {
        refreshMseCollapseFromNoise(particles, T_STEPS);
      }
      return currentT < T_STEPS;
    }

    function seedPureNoiseAtT() {
      particles = Array.from({ length: NUM_PARTICLES }, () => [randn(), randn()]);
      currentT = T_STEPS;
      heroTrails = Array.from({ length: HERO_COUNT }, (_, h) => [[particles[h][0], particles[h][1]]]);
      refreshMseCollapseFromNoise(particles, T_STEPS);
    }

    // Ho et al. [2020] Eq. 7.1 reverse step: x_{t-1} | x_t ~ N(x_t + f(x_t, t; w), sigma_t)
    function stepReverseOnce() {
      if (currentT <= 0) return false;
      const t = currentT;
      const b = betas[t];
      const a = alphas[t];
      const ab = alphaBars[t];
      const abPrev = alphaBars[t - 1];

      const coefXt = (Math.sqrt(a) * (1 - abPrev)) / (1 - ab);
      const coefX0 = (Math.sqrt(abPrev) * b) / (1 - ab);
      const sigmaAnalytic = t > 1 ? Math.sqrt(((1 - abPrev) / (1 - ab)) * b) : 0;
      const stochMult = Number(ctrlStoch.value);
      const sigma = sigmaAnalytic * stochMult;

      for (let i = 0; i < particles.length; i++) {
        const x0Hat = computePosteriorMeanX0(particles[i], t);
        const meanX = coefXt * particles[i][0] + coefX0 * x0Hat[0];
        const meanY = coefXt * particles[i][1] + coefX0 * x0Hat[1];
        particles[i] = [
          meanX + sigma * randn(),
          meanY + sigma * randn(),
        ];
        if (i < HERO_COUNT) {
          heroTrails[i].push([particles[i][0], particles[i][1]]);
        }
      }

      currentT = t - 1;
      return currentT > 0;
    }

    function computeCloudMetrics() {
      let mx = 0;
      let my = 0;
      for (const [x, y] of particles) {
        mx += x;
        my += y;
      }
      mx /= particles.length;
      my /= particles.length;

      let v = 0;
      let sumMinDist = 0;
      for (const [x, y] of particles) {
        v += 0.5 * ((x - mx) * (x - mx) + (y - my) * (y - my));
        let bestD2 = Infinity;
        for (let m = 0; m < anchorPoints.length; m += 2) {
          const dx = x - anchorPoints[m][0];
          const dy = y - anchorPoints[m][1];
          const d2 = dx * dx + dy * dy;
          if (d2 < bestD2) bestD2 = d2;
        }
        sumMinDist += Math.sqrt(bestD2);
      }

      let mseDist = 0;
      if (mseCollapsePoints.length > 0) {
        for (const [x, y] of mseCollapsePoints) {
          let bestD2 = Infinity;
          for (let m = 0; m < anchorPoints.length; m += 2) {
            const dx = x - anchorPoints[m][0];
            const dy = y - anchorPoints[m][1];
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD2) bestD2 = d2;
          }
          mseDist += Math.sqrt(bestD2);
        }
        mseDist /= mseCollapsePoints.length;
      }

      return {
        variance: v / particles.length,
        manifoldDist: sumMinDist / particles.length,
        mseDist,
      };
    }

    function renderDiffusionLab() {
      const stoch = Number(ctrlStoch.value);
      const speed = Number(ctrlSpeed.value);
      valStoch.textContent = stoch === 0 ? "0.00× (Deterministic)" : `${stoch.toFixed(2)}×${Math.abs(stoch - 1) < 0.01 ? " (DDPM)" : ""}`;
      valSpeed.textContent = `${speed.toFixed(1)}×`;

      const stateLabel =
        currentT === 0 ? "Clean x₀" : currentT === T_STEPS ? "White Noise x_T" : "Noisy x_t";
      metStep.textContent = `t = ${currentT} / ${T_STEPS} (${stateLabel})`;
      metSignal.textContent = Math.sqrt(alphaBars[currentT]).toFixed(3);

      const stats = computeCloudMetrics();
      metVar.textContent = stats.variance.toFixed(2);
      if (showMseCompare && mseCollapsePoints.length > 0) {
        metDist.textContent = `${stats.manifoldDist.toFixed(2)} (MSE: ${stats.mseDist.toFixed(2)})`;
      } else {
        metDist.textContent = stats.manifoldDist.toFixed(3);
      }

      const rect = diffCanvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(200, Math.floor(rect.height));
      if (diffCanvas.width !== Math.floor(width * dpr) || diffCanvas.height !== Math.floor(height * dpr)) {
        diffCanvas.width = Math.floor(width * dpr);
        diffCanvas.height = Math.floor(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const colors = readThemeColors();
      const cx = width / 2;
      const cy = height / 2;
      const unitPx = Math.min(width, height) * 0.175; // [-2.7, +2.7] fits comfortably

      const toX = (x) => cx + x * unitPx;
      const toY = (y) => cy - y * unitPx;

      // Crosshair axes & N(0, I) 1-sigma and 2-sigma reference circles
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, cy);
      ctx.lineTo(width, cy);
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, height);
      ctx.stroke();

      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = colors.axis;
      for (const rad of [1, 2]) {
        ctx.beginPath();
        ctx.arc(cx, cy, rad * unitPx, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = colors.muted;
      ctx.textAlign = "left";
      ctx.fillText("1σ 𝒩(0,I)", cx + unitPx * 0.72, cy - unitPx * 0.74);
      ctx.fillText("2σ 𝒩(0,I)", cx + unitPx * 1.43, cy - unitPx * 1.45);

      // Ghost outline of true clean manifold p(x_0)
      ctx.fillStyle = colors.axis;
      ctx.globalAlpha = 0.42;
      for (const [ax, ay] of anchorPoints) {
        ctx.beginPath();
        ctx.arc(toX(ax), toY(ay), 2.4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      // Hero reverse trajectories (x_T -> ... -> x_t)
      ctx.strokeStyle = colors.green;
      ctx.lineWidth = 1.7;
      for (const trail of heroTrails) {
        if (trail.length < 2) continue;
        ctx.beginPath();
        ctx.moveTo(toX(trail[0][0]), toY(trail[0][1]));
        for (let k = 1; k < trail.length; k++) {
          ctx.lineTo(toX(trail[k][0]), toY(trail[k][1]));
        }
        ctx.stroke();
      }

      // Optional §6.1 Single-step conditional expectation E[x_0 | x_T] overlay
      if (showMseCompare) {
        if (mseCollapsePoints.length === 0) {
          refreshMseCollapseFromNoise(particles, T_STEPS);
        }
        ctx.fillStyle = colors.warm;
        ctx.globalAlpha = 0.78;
        for (const [mx, my] of mseCollapsePoints) {
          ctx.beginPath();
          ctx.arc(toX(mx), toY(my), 3.1, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalAlpha = 1;

        ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = colors.warm;
        ctx.textAlign = "center";
        ctx.fillText("§6.1 Single-Step E[x₀ | x_T] collapses into empty space at (0, 0)!", cx, height - 10);
      }

      // Active diffusion particles x_t
      for (let i = 0; i < particles.length; i++) {
        const [px, py] = particles[i];
        const isHero = i < HERO_COUNT && heroTrails[i].length > 1;
        ctx.fillStyle = isHero ? colors.green : colors.accent;
        ctx.globalAlpha = isHero ? 1.0 : 0.85;
        ctx.beginPath();
        ctx.arc(toX(px), toY(py), isHero ? 4.4 : 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      // Top-left status badge
      ctx.textAlign = "left";
      ctx.font = "600 12px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = colors.primary;
      const modeTitle =
        animMode === "forward"
          ? "Forward Degradation: x_t → x_{t+1}"
          : animMode === "reverse"
            ? "Reverse Denoising: x_t → x_{t-1} [Eq. 7.1]"
            : currentT === 0
              ? "Sampled / Clean Manifold x₀"
              : currentT === T_STEPS
                ? "Isotropic Gaussian Prior x_T ∼ 𝒩(0, I)"
                : `Intermediate State x_${currentT}`;
      ctx.fillText(modeTitle, 14, 22);
    }

    function runLoop(nowMs) {
      if (!animMode) return;
      const speed = Number(ctrlSpeed.value);
      const stepIntervalMs = 55 / speed;

      if (nowMs - lastTickMs >= stepIntervalMs) {
        lastTickMs = nowMs;
        const keepGoing = animMode === "forward" ? stepForwardOnce() : stepReverseOnce();
        renderDiffusionLab();
        if (!keepGoing) {
          stopAnim();
          renderDiffusionLab();
          return;
        }
      }
      animRaf = requestAnimationFrame(runLoop);
    }

    btnForward.addEventListener("click", () => {
      stopAnim();
      if (currentT >= T_STEPS) {
        particles = anchorPoints.map(([x, y]) => [x, y]);
        currentT = 0;
      }
      animMode = "forward";
      lastTickMs = 0;
      animRaf = requestAnimationFrame(runLoop);
    });

    btnReverse.addEventListener("click", () => {
      stopAnim();
      if (currentT === 0) {
        seedPureNoiseAtT();
      } else if (heroTrails[0].length === 0) {
        heroTrails = Array.from({ length: HERO_COUNT }, (_, h) => [[particles[h][0], particles[h][1]]]);
        refreshMseCollapseFromNoise(particles, currentT);
      }
      animMode = "reverse";
      lastTickMs = 0;
      animRaf = requestAnimationFrame(runLoop);
    });

    btnStepBack.addEventListener("click", () => {
      stopAnim();
      if (currentT === 0) {
        seedPureNoiseAtT();
      } else {
        if (heroTrails[0].length === 0) {
          heroTrails = Array.from({ length: HERO_COUNT }, (_, h) => [[particles[h][0], particles[h][1]]]);
        }
        stepReverseOnce();
      }
      renderDiffusionLab();
    });

    btnReset.addEventListener("click", () => {
      stopAnim();
      particles = anchorPoints.map(([x, y]) => [x, y]);
      currentT = 0;
      heroTrails = Array.from({ length: HERO_COUNT }, () => []);
      renderDiffusionLab();
    });

    btnMseCompare.addEventListener("click", () => {
      showMseCompare = !showMseCompare;
      btnMseCompare.setAttribute("aria-pressed", showMseCompare ? "true" : "false");
      if (showMseCompare && mseCollapsePoints.length === 0) {
        const freshNoise = Array.from({ length: NUM_PARTICLES }, () => [randn(), randn()]);
        refreshMseCollapseFromNoise(freshNoise, T_STEPS);
      }
      renderDiffusionLab();
    });

    for (const btn of manifoldBtns) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.manifold;
        if (key) {
          stopAnim();
          currentManifoldKey = key;
          for (const b of manifoldBtns) {
            b.setAttribute("aria-pressed", b.dataset.manifold === key ? "true" : "false");
          }
          anchorPoints = buildManifold(key);
          particles = anchorPoints.map(([x, y]) => [x, y]);
          currentT = 0;
          mseCollapsePoints = [];
          heroTrails = Array.from({ length: HERO_COUNT }, () => []);
          renderDiffusionLab();
        }
      });
    }

    ctrlStoch.addEventListener("input", renderDiffusionLab);
    ctrlSpeed.addEventListener("input", renderDiffusionLab);
    window.addEventListener("resize", renderDiffusionLab, { passive: true });
    window.addEventListener("lbdl:themechange", renderDiffusionLab);
    renderDiffusionLab();
  }
})();
