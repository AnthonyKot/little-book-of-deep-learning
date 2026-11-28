(() => {
  const STORAGE_KEY = "lbdl-theme-pref";
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const controlsWrap = document.querySelector(".topbar__controls");

  // Quick-jump chapter selector across all pages (works on file://, localhost, and GitHub Pages subpaths)
  if (controlsWrap) {
    const inChaptersDir = window.location.pathname.includes("/chapters/");
    const prefix = inChaptersDir ? "" : "chapters/";
    const homeHref = inChaptersDir ? "../index.html" : "index.html";

    const pages = [
      { label: "Contents & Foreword", href: homeHref, match: "index.html" },
      { label: "Ch. 1 · Machine Learning", href: `${prefix}01-machine-learning.html`, match: "01-machine-learning.html" },
      { label: "Ch. 2 · Efficient Computation", href: `${prefix}02-efficient-computation.html`, match: "02-efficient-computation.html" },
      { label: "Ch. 3 · Training", href: `${prefix}03-training.html`, match: "03-training.html" },
      { label: "Ch. 4 · Model Components", href: `${prefix}04-model-components.html`, match: "04-model-components.html" },
      { label: "Ch. 5 · Architectures", href: `${prefix}05-architectures.html`, match: "05-architectures.html" },
      { label: "Ch. 6 · Prediction", href: `${prefix}06-prediction.html`, match: "06-prediction.html" },
      { label: "Ch. 7 · Synthesis", href: `${prefix}07-synthesis.html`, match: "07-synthesis.html" },
      { label: "Ch. 8 · The Compute Schism", href: `${prefix}08-compute-schism.html`, match: "08-compute-schism.html" },
      { label: "Epilogue · Missing Bits & Papers", href: `${prefix}09-missing-bits.html`, match: "09-missing-bits.html" },
    ];

    const select = document.createElement("select");
    select.className = "theme-btn";
    select.setAttribute("aria-label", "Jump to chapter");

    const pathNow = window.location.pathname;
    for (const p of pages) {
      const opt = document.createElement("option");
      opt.value = p.href;
      opt.textContent = p.label;
      if (pathNow.endsWith(p.match) || (!inChaptersDir && p.match === "index.html" && pathNow.endsWith("/"))) {
        opt.selected = true;
      }
      select.appendChild(opt);
    }

    select.addEventListener("change", () => {
      if (select.value) window.location.href = select.value;
    });

    controlsWrap.prepend(select);
  }

  const modes = ["auto", "light", "dark"];
  const labels = {
    auto: "Theme: System",
    light: "Theme: Light",
    dark: "Theme: Dark",
  };

  function applyTheme(mode) {
    if (mode === "light" || mode === "dark") {
      root.setAttribute("data-theme", mode);
    } else {
      root.removeAttribute("data-theme");
    }
    if (themeBtn) {
      themeBtn.textContent = labels[mode] || labels.auto;
      themeBtn.dataset.mode = mode;
    }
    window.dispatchEvent(new CustomEvent("lbdl:themechange"));
  }

  let currentMode = "auto";
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (modes.includes(saved)) currentMode = saved;
  } catch {
    // Ignore storage restrictions
  }
  applyTheme(currentMode);

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const nextIndex = (modes.indexOf(currentMode) + 1) % modes.length;
      currentMode = modes[nextIndex];
      try {
        localStorage.setItem(STORAGE_KEY, currentMode);
      } catch {
        // Ignore storage restrictions
      }
      applyTheme(currentMode);
    });
  }

  // Listen to OS color-scheme changes so canvas widgets stay in sync
  const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
  mediaQuery.addEventListener("change", () => {
    if (currentMode === "auto") {
      window.dispatchEvent(new CustomEvent("lbdl:themechange"));
    }
  });

  // Reading progress bar
  const progressFill = document.getElementById("progress-fill");
  if (progressFill) {
    const updateProgress = () => {
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, Math.max(0, (window.scrollY / docHeight) * 100)) : 0;
      progressFill.style.width = `${pct.toFixed(1)}%`;
    };
    window.addEventListener("scroll", updateProgress, { passive: true });
    window.addEventListener("resize", updateProgress, { passive: true });
    updateProgress();
  }

  // Active section highlighting in sidebar TOC
  const tocLinks = Array.from(document.querySelectorAll(".sidebar-toc__list a[href^='#']"));
  if (tocLinks.length > 0 && "IntersectionObserver" in window) {
    const sections = tocLinks
      .map((link) => document.querySelector(link.getAttribute("href")))
      .filter(Boolean);

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const id = `#${entry.target.id}`;
            for (const link of tocLinks) {
              if (link.getAttribute("href") === id) {
                link.setAttribute("aria-current", "true");
              } else {
                link.removeAttribute("aria-current");
              }
            }
          }
        }
      },
      { rootMargin: "-15% 0px -72% 0px" }
    );

    for (const sec of sections) observer.observe(sec);
  }
})();
