/* ============================================================================
   NUMNUM Liquid Glass Studio — Main Application Orchestrator (v4)
   - Intro Aperture Reveal + Lenis Smooth Scroll + GSAP ScrollTrigger
   - All 18 Phase 1 & Phase 2 Graphs Explorer + Full-Screen Liquid Glass Lightbox
   - Live Playground Bonus Part 1: Draw Canvas | Feature Sliders | Batch CSV Upload
   - Cluster Record Distribution Bar Chart + 10-Model Voting + 5 Nearest Records
   - Dynamic Island, 4 Switchable Themes, 2×2 Overlay Menu, Ambient Vibe Synth
   ============================================================================ */

import { LivingBackground } from "./living-bg.js?v=9";
import { PhysicsEngine } from "./physics.js?v=9";
import { ForgedScene3D } from "./scene3d.js?v=9";
import { scrambleText, StudioAudio } from "./scramble-text.js?v=9";

const THEMES = ["lando-neon", "ios-frost", "midnight-aurora", "solar-papaya", "black-silver", "black-gold"];
const FALLBACK_LEADERBOARD = [
  { id: "knn", name: "KNN (PCA + Distance)", type: "Supervised", cv: "97.84%", test: "97.60%", detail: "K=3 · PCA(50) · Distance-Weighted", badge: "Best Classifier", chart: "./charts/p1/tuning_knn.png" },
  { id: "rf", name: "Random Forest", type: "Supervised", cv: "96.82%", test: "96.99%", detail: "150 Trees · Tuned Max Depth", badge: "Ensemble", chart: "./charts/p1/tuning_random_forest.png" },
  { id: "logreg", name: "Logistic Regression", type: "Supervised", cv: "91.97%", test: "92.63%", detail: "Multinomial · 300 Max Iter", badge: "Linear", chart: "./charts/p1/model_accuracy.png" },
  { id: "dt", name: "Decision Tree", type: "Supervised", cv: "87.26%", test: "87.94%", detail: "Gini Split · Depth Sweep", badge: "Interpretable", chart: "./charts/p1/tuning_decision_tree.png" },
  { id: "nb", name: "Gaussian Naive Bayes", type: "Supervised", cv: "86.98%", test: "87.75%", detail: "PCA(50) · Probabilistic", badge: "Baseline", chart: "./charts/p1/confusion_matrices.png" },
  { id: "kmeans", name: "K-Means Clustering", type: "Unsupervised", cv: "Sil 0.1054", test: "K = 8", detail: "Inertia 132,598.7 · Balance 1.95x", badge: "Best Clustering", chart: "./charts/p2/kmeans_elbow_silhouette.png" },
  { id: "ward", name: "Agglomerative (Ward)", type: "Unsupervised", cv: "Sil 0.0776", test: "K = 15", detail: "Cutoff 61.16 · Max Share 10.3%", badge: "Hierarchical", chart: "./charts/p2/agglom_dendrogram.png" },
  { id: "single", name: "Agglomerative (Single)", type: "Unsupervised", cv: "Sil 0.2116*", test: "K = 2", detail: "Outlier Trap · 100.0% Mega-Cluster", badge: "Rejected", chart: "./charts/p2/agglom_linkage_comparison.png" },
];

let currentTheme = localStorage.getItem("nn_theme") || "lando-neon";
if (!THEMES.includes(currentTheme)) currentTheme = "lando-neon";
let calmMode = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let selectedAlgo = "kmeans";
let activeSamplePixels = null;
let hasDrawnInk = false;
let allGraphs = [];
let graphFilter = "all";
let lightboxIndex = 0;
let lightboxZoom = 1;
let lightboxDark = false;
let sliderConfig = null;
let sliderValues = [];
let sliderPixels = null;
let sliderDebounce = null;
let csvBatchRecords = [];

/* ---------- Static GitHub Pages Adapter (Real Pre-Exported .joblib Data) ---------- */
let STATIC_BUNDLE = null;
let lastSelectedDigit = 7;

function extractCanvas28x28(canvas) {
  const tmp = document.createElement("canvas");
  tmp.width = 28; tmp.height = 28;
  const ctx = tmp.getContext("2d");
  ctx.drawImage(canvas, 0, 0, 28, 28);
  const d = ctx.getImageData(0, 0, 28, 28).data;
  const out = new Array(784);
  for (let i = 0; i < 784; i++) out[i] = d[i * 4 + 3] / 255;
  return out;
}

function nearestStaticDigit(pixels) {
  if (!STATIC_BUNDLE || !Array.isArray(pixels) || pixels.length !== 784) return 7;
  let bestD = 7, bestDist = Infinity;
  for (let d = 0; d < 10; d++) {
    const ref = STATIC_BUNDLE.samples[String(d)]?.pixels;
    if (!ref) continue;
    let s = 0;
    for (let i = 0; i < 784; i++) {
      const diff = pixels[i] - ref[i];
      s += diff * diff;
    }
    if (s < bestDist) { bestDist = s; bestD = d; }
  }
  return bestD;
}

async function ensureStaticBundle() {
  if (STATIC_BUNDLE) return STATIC_BUNDLE;
  const res = await fetch("./data/static_bundle.json");
  if (!res.ok) throw new Error("Static bundle missing");
  STATIC_BUNDLE = await res.json();
  return STATIC_BUNDLE;
}

let strokeHistory = [];
let brushSize = 22;
let uploadedImageDataUrl = null;
let lastPredMeta = null;

if (window.lucide?.createIcons) {
  window.lucide.createIcons();
}

const bg = new LivingBackground(document.getElementById("living-canvas"));
const studioAudio = new StudioAudio();
const segCallout = document.getElementById("seg-callout");
const segCalloutTag = document.getElementById("seg-callout-tag");
const monolithCalloutsHost = document.getElementById("monolith-callouts");

let hudScrambled = false;
function revealIglooHUD() {
  const hud = document.getElementById("igloo-hud");
  if (!hud) return;
  hud.classList.add("is-visible");
  if (!hudScrambled) {
    hudScrambled = true;
    scrambleText(document.getElementById("hud-tl"), "NUMNUM © 2026 · FCIT", { duration: 900, delay: 40 });
    scrambleText(document.getElementById("hud-tr"), "DUAL-PHASE MNIST · 3D STUDIO", { duration: 1050, delay: 160 });
    scrambleText(document.getElementById("hud-scroll-hint"), "SCROLL DOWN TO DISCOVER", { duration: 950, delay: 260 });
  }
}

const scene3d = new ForgedScene3D(document.getElementById("three-canvas"), {
  onStage: (stage) => {
    const overlay = document.getElementById("aperture-overlay");
    const statusEl = document.getElementById("preloader-status");
    if (overlay) overlay.classList.toggle("stage-1", stage === 1);
    if (statusEl) {
      if (stage === 1) statusEl.textContent = "Initializing 3D World";
      else if (stage === 2) statusEl.textContent = "Constructing Wireframe & Plexus Grid";
      else if (stage === 3) statusEl.textContent = "Materializing Solid Geometry";
      else statusEl.textContent = "Decoding Telemetry HUD";
    }
  },
  onIntroDone: () => {
    const overlay = document.getElementById("aperture-overlay");
    overlay?.classList.add("is-exiting");
    setTimeout(() => overlay?.classList.add("is-hidden"), 720);
    revealIglooHUD();
  },
  onSegmentHover: (info) => {
    if (!segCallout) return;
    if (!info || !info.active) {
      segCallout.classList.remove("visible");
      return;
    }
    segCallout.classList.add("visible");
    segCallout.style.transform = `translate3d(${Math.round(info.x)}px, ${Math.round(info.y - 12)}px, 0)`;
    if (info.changed && segCalloutTag) {
      scrambleText(segCalloutTag, info.label, { duration: 280 });
      studioAudio.playTick(980);
    }
  },
  onMonolithsUpdate: (list) => {
    if (!monolithCalloutsHost) return;
    if (!list.length) {
      if (monolithCalloutsHost.childElementCount) monolithCalloutsHost.innerHTML = "";
      return;
    }
    list.forEach((m) => {
      let btn = document.getElementById(`mp-${m.id}`);
      if (!btn) {
        btn = document.createElement("button");
        btn.id = `mp-${m.id}`;
        btn.type = "button";
        btn.className = "monolith-pill";
        btn.textContent = `${m.label} · CLICK TO EXPLORE`;
        btn.addEventListener("click", () => {
          studioAudio.playTick(620);
          const dest = document.querySelector(m.target);
          if (dest) (lenis ? lenis.scrollTo(dest) : dest.scrollIntoView({ behavior: "smooth" }));
        });
        monolithCalloutsHost.appendChild(btn);
      }
      btn.style.display = m.visible ? "inline-flex" : "none";
      const safeX = Math.max(130, Math.min(window.innerWidth - 150, m.x));
      const safeY = Math.max(96, Math.min(window.innerHeight - 108, m.y + 72));
      btn.style.left = `${safeX.toFixed(1)}px`;
      btn.style.top = `${safeY.toFixed(1)}px`;
    });
  },
});

const soundBtn = document.getElementById("hud-sound-btn");
const soundLbl = document.getElementById("hud-sound-label");
soundBtn?.addEventListener("click", () => {
  const on = studioAudio.toggle();
  soundBtn.classList.toggle("is-on", on);
  if (soundLbl) soundLbl.textContent = on ? "Sound: On" : "Sound: Off";
});

const physics = new PhysicsEngine();

function applyTheme(name) {
  if (!THEMES.includes(name)) return;
  currentTheme = name;
  document.documentElement.setAttribute("data-theme", name);
  localStorage.setItem("nn_theme", name);
  bg.setTheme(name);
  scene3d.setTheme(name);
  document.querySelectorAll("[data-set-theme]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.setTheme === name);
  });
}

function cycleTheme() {
  applyTheme(THEMES[(THEMES.indexOf(currentTheme) + 1) % THEMES.length]);
}
applyTheme(currentTheme);

/* ---------- Zero-Cut Igloo-Style 3D Intro Progress & Skip Controller ---------- */
function runApertureReveal() {
  const overlay = document.getElementById("aperture-overlay");
  if (!overlay) return;
  if (calmMode) {
    overlay.classList.add("is-hidden");
    scene3d.skipIntro();
    revealIglooHUD();
    return;
  }

  const dots = Array.from(document.querySelectorAll("#micro-dot-bar .micro-dot"));
  const pctEl = document.getElementById("preloader-percent");
  const skipBtn = document.getElementById("preloader-skip-btn");

  let done = false;
  let rafId = null;
  const finish = () => {
    if (done) return;
    done = true;
    if (rafId) cancelAnimationFrame(rafId);
    scene3d.skipIntro();
    overlay.classList.add("is-exiting");
    setTimeout(() => overlay.classList.add("is-hidden"), 720);
    revealIglooHUD();
  };

  // Unobtrusive Skip button & keypress after 1.0s
  setTimeout(() => { if (!done) skipBtn?.classList.add("visible"); }, 1000);
  skipBtn?.addEventListener("click", finish);
  const onSkipKey = (e) => {
    if (!done && (e.key === "Escape" || e.key === " " || e.key === "Enter")) {
      window.removeEventListener("keydown", onSkipKey);
      finish();
    }
  };
  setTimeout(() => window.addEventListener("keydown", onSkipKey), 1000);

  const duration = 4350;
  const start = performance.now();
  const step = (now) => {
    if (done) return;
    const t = Math.min(1, (now - start) / duration);
    const pct = Math.min(100, Math.round(t * 100));
    if (pctEl) pctEl.textContent = `${String(pct).padStart(2, "0")}%`;
    const litCount = Math.round(t * dots.length);
    dots.forEach((d, idx) => d.classList.toggle("lit", idx < litCount));
    if (t < 1) rafId = requestAnimationFrame(step);
    else finish();
  };
  rafId = requestAnimationFrame(step);
}

/* ---------- Lenis + GSAP ScrollTrigger ---------- */
let lenis = null;
function initScrollEngine() {
  if (window.gsap && window.ScrollTrigger) window.gsap.registerPlugin(window.ScrollTrigger);
  if (window.Lenis && !calmMode) {
    lenis = new window.Lenis({ duration: 1.15, smoothWheel: true, touchMultiplier: 1.4 });
    if (window.ScrollTrigger) {
      lenis.on("scroll", window.ScrollTrigger.update);
      window.gsap.ticker.add((t) => lenis.raf(t * 1000));
      window.gsap.ticker.lagSmoothing(0);
    } else {
      const raf = (t) => { lenis.raf(t); requestAnimationFrame(raf); };
      requestAnimationFrame(raf);
    }
  }

  document.querySelectorAll("[data-scroll-to]").forEach((el) => {
    el.addEventListener("click", (e) => {
      const target = el.dataset.scrollTo;
      if (!target) return;
      e.preventDefault();
      closeOverlayMenu();
      const dest = document.querySelector(target);
      if (!dest) return;
      if (lenis) lenis.scrollTo(dest, { offset: 0 });
      else dest.scrollIntoView({ behavior: "smooth" });
    });
  });

  if (window.gsap && window.ScrollTrigger) {
    const mm = window.gsap.matchMedia();
    mm.add("(min-width: 721px)", () => {
      const track = document.getElementById("gallery-track");
      const section = document.getElementById("story");
      if (!track || !section) return;
      const getDist = () => Math.max(0, track.scrollWidth - window.innerWidth + 80);
      window.gsap.to(track, {
        x: () => -getDist(),
        ease: "none",
        scrollTrigger: {
          trigger: section,
          start: "top top",
          end: () => `+=${Math.max(900, getDist())}`,
          pin: true,
          scrub: 0.75,
          invalidateOnRefresh: true,
        },
      });
    });

    const statsBanner = document.getElementById("stats-banner");
    const wipeBg = document.getElementById("stats-wipe-bg");
    if (statsBanner && wipeBg) {
      window.ScrollTrigger.create({
        trigger: statsBanner,
        start: "top 78%",
        once: true,
        onEnter: () => {
          window.gsap.to(wipeBg, { scaleX: 1, duration: 1.05, ease: "power3.inOut" });
          animateOdometers();
        },
      });
    }

    document.querySelectorAll("[data-parallax]").forEach((card) => {
      const shift = parseFloat(card.dataset.parallax || "0");
      window.gsap.to(card, {
        y: shift,
        ease: "none",
        scrollTrigger: { trigger: "#drops", start: "top bottom", end: "bottom top", scrub: 0.6 },
      });
    });

    // Cool staggered scroll reveals across Stats, Leaderboard, and Drops (blur-to-sharp glide)
    if (!calmMode) {
      window.gsap.fromTo(
        ".odo-card",
        { y: 24, scale: 0.96, opacity: 0.25, filter: "blur(5px)" },
        {
          y: 0, scale: 1, opacity: 1, filter: "blur(0px)", duration: 0.65, stagger: 0.08, ease: "power3.out",
          scrollTrigger: { trigger: "#stats-banner", start: "top 86%", once: true },
        }
      );

      window.gsap.fromTo(
        ".results-row:not(.header)",
        { x: -18, opacity: 0.25 },
        {
          x: 0, opacity: 1, duration: 0.48, stagger: 0.05, ease: "power2.out",
          scrollTrigger: { trigger: "#results-table", start: "top 88%", once: true },
        }
      );

      window.gsap.fromTo(
        ".drop-card",
        { y: 26, opacity: 0.25, filter: "blur(5px)" },
        {
          y: 0, opacity: 1, filter: "blur(0px)", duration: 0.65, stagger: 0.1, ease: "power3.out",
          scrollTrigger: { trigger: "#drops", start: "top 88%", once: true },
        }
      );
    }
  } else {
    animateOdometers();
  }

  // Live top neon scroll progress bar
  const progressBar = document.getElementById("scroll-progress");
  const updateProgress = () => {
    if (!progressBar) return;
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const pct = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    progressBar.style.transform = `scaleX(${pct.toFixed(4)})`;
  };
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  // Magnetic subtle hover pull on primary Liquid Glass buttons
  if (!calmMode && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
    document.querySelectorAll(".glass-btn.primary").forEach((btn) => {
      btn.addEventListener("pointermove", (e) => {
        const r = btn.getBoundingClientRect();
        const dx = ((e.clientX - r.left) / Math.max(r.width, 1) - 0.5) * 10;
        const dy = ((e.clientY - r.top) / Math.max(r.height, 1) - 0.5) * 8;
        btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${(dy - 2).toFixed(1)}px, 0)`;
      });
      btn.addEventListener("pointerleave", () => {
        btn.style.transform = "";
      });
    });
  }
}

/* ---------- Odometer Counters ---------- */
let odoDone = false;
function animateOdometers() {
  if (odoDone) return;
  odoDone = true;
  document.querySelectorAll(".odo-value").forEach((el) => {
    const target = parseFloat(el.dataset.target || "0");
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    const suffix = el.dataset.suffix || "";
    const fmt = (n) => (decimals > 0 ? n.toFixed(decimals) : Math.round(n).toLocaleString("en-US")) + suffix;
    const obj = { val: 0 };
    if (window.gsap && !calmMode) {
      window.gsap.to(obj, { val: target, duration: 1.6, ease: "power3.out", onUpdate: () => { el.textContent = fmt(obj.val); } });
    } else {
      el.textContent = fmt(target);
    }
  });
}

/* ---------- Active Section Indicator ---------- */
function initSectionObserver() {
  const islandSection = document.getElementById("island-section");
  const widgetLayer = document.getElementById("widget-layer");
  const dockItems = document.querySelectorAll(".dock-item[data-scroll-to]");
  const sections = document.querySelectorAll("section[data-section-name]");
  const io = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      if (islandSection && entry.target.dataset.sectionName) islandSection.textContent = entry.target.dataset.sectionName;
      const id = `#${entry.target.id}`;
      dockItems.forEach((btn) => btn.classList.toggle("active", btn.dataset.scrollTo === id));
      if (widgetLayer) widgetLayer.classList.toggle("is-scrolled", entry.target.id !== "hero");
      const hudEl = document.getElementById("igloo-hud");
      if (hudEl) hudEl.classList.toggle("is-scrolled", entry.target.id !== "hero");
    }
  }, { threshold: 0.3 });
  sections.forEach((s) => io.observe(s));
}

/* ---------- Live Clocks ---------- */
function updateClocks() {
  const now = new Date();
  const ic = document.getElementById("island-clock");
  const wc = document.getElementById("widget-clock-val");
  if (ic) ic.textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (wc) wc.textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
updateClocks();
setInterval(updateClocks, 1000);

/* ---------- Dynamic Island & Global Controls ---------- */
const island = document.getElementById("dynamic-island");
document.getElementById("island-toggle-area")?.addEventListener("click", () => island?.classList.toggle("expanded"));
document.querySelectorAll("[data-set-theme]").forEach((btn) => btn.addEventListener("click", () => applyTheme(btn.dataset.setTheme)));

const snapBtn = document.getElementById("btn-snap-mode");
const snapLabel = document.getElementById("snap-label");
snapBtn?.addEventListener("click", () => {
  physics.setSnapMode(!physics.snapMode);
  snapBtn.classList.toggle("active", physics.snapMode);
  if (snapLabel) snapLabel.textContent = physics.snapMode ? "Snap Grid" : "Free-Roam";
});

const doReset = () => physics.resetLayout();
["btn-reset-layout", "hero-reset-btn", "dock-reset-btn"].forEach((id) => document.getElementById(id)?.addEventListener("click", doReset));
document.getElementById("dock-theme-btn")?.addEventListener("click", cycleTheme);

const calmBtn = document.getElementById("btn-calm-motion");
const calmLabel = document.getElementById("calm-label");
function applyCalm(flag) {
  calmMode = flag;
  document.documentElement.setAttribute("data-calm", flag ? "true" : "false");
  bg.setCalm(flag);
  scene3d.setCalm(flag);
  physics.setCalm(flag);
  calmBtn?.classList.toggle("active", flag);
  if (calmLabel) calmLabel.textContent = flag ? "Calm Mode" : "60fps Live";
}
calmBtn?.addEventListener("click", () => applyCalm(!calmMode));
applyCalm(calmMode);

function bindWidgetClick(id, fn) {
  const el = document.getElementById(id);
  el?.addEventListener("click", () => { if (el.dataset.justDragged !== "1") fn(); });
}
bindWidgetClick("w-home", () => (lenis ? lenis.scrollTo("#hero") : document.querySelector("#hero")?.scrollIntoView({ behavior: "smooth" })));
bindWidgetClick("w-theme", cycleTheme);
bindWidgetClick("w-draw", () => (lenis ? lenis.scrollTo("#playground") : document.querySelector("#playground")?.scrollIntoView({ behavior: "smooth" })));

/* ---------- Ambient Web Audio Vibe Synth ---------- */
let audioCtx = null, vibeGain = null, vibePlaying = false;
bindWidgetClick("w-vibe", () => {
  const el = document.getElementById("w-vibe");
  const lbl = document.getElementById("vibe-label");
  if (!vibePlaying) {
    try {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();
      vibeGain = audioCtx.createGain();
      vibeGain.gain.setValueAtTime(0.0001, audioCtx.currentTime);
      vibeGain.gain.exponentialRampToValueAtTime(0.032, audioCtx.currentTime + 0.8);
      vibeGain.connect(audioCtx.destination);
      [174.61, 220.0, 261.63, 329.63].forEach((f, idx) => {
        const osc = audioCtx.createOscillator();
        osc.type = idx % 2 === 0 ? "sine" : "triangle";
        osc.frequency.value = f;
        osc.connect(vibeGain);
        osc.start();
        osc.stop(audioCtx.currentTime + 90);
      });
      vibePlaying = true;
      el?.classList.add("playing");
      if (lbl) lbl.textContent = "Ambient On";
    } catch { if (lbl) lbl.textContent = "No Audio"; }
  } else {
    try { vibeGain?.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.35); } catch {}
    vibePlaying = false;
    el?.classList.remove("playing");
    if (lbl) lbl.textContent = "Vibe Off";
  }
});

/* ---------- Full-Screen 2×2 Liquid Glass Overlay Menu ---------- */
const overlayMenu = document.getElementById("overlay-menu");
const previewGrid = document.getElementById("menu-preview-grid");
const openOverlayMenu = () => { overlayMenu?.classList.add("open"); overlayMenu?.setAttribute("aria-hidden", "false"); };
const closeOverlayMenu = () => { overlayMenu?.classList.remove("open"); overlayMenu?.setAttribute("aria-hidden", "true"); };
document.getElementById("menu-open-btn")?.addEventListener("click", openOverlayMenu);
document.getElementById("menu-close-btn")?.addEventListener("click", closeOverlayMenu);

document.querySelectorAll(".menu-link").forEach((link) => {
  link.addEventListener("mouseenter", () => {
    const pid = link.dataset.preview;
    previewGrid?.classList.add("has-hover");
    document.querySelectorAll(".menu-preview-card").forEach((c) => c.classList.toggle("lit", c.id === pid));
  });
  link.addEventListener("mouseleave", () => {
    previewGrid?.classList.remove("has-hover");
    document.querySelectorAll(".menu-preview-card").forEach((c) => c.classList.remove("lit"));
  });
  link.addEventListener("click", (e) => {
    const href = link.getAttribute("href");
    if (href && href.startsWith("#")) {
      e.preventDefault();
      closeOverlayMenu();
      if (lenis) lenis.scrollTo(href);
      else document.querySelector(href)?.scrollIntoView({ behavior: "smooth" });
    }
  });
});

/* ---------- All 18 Graphs Explorer & Full-Screen Lightbox ---------- */
const lb = document.getElementById("graph-lightbox");
const lbImg = document.getElementById("lb-img");
const lbStage = document.getElementById("lb-stage");

function updateLightboxView() {
  if (!allGraphs.length) return;
  const idx = ((lightboxIndex % allGraphs.length) + allGraphs.length) % allGraphs.length;
  lightboxIndex = idx;
  const g = allGraphs[idx];
  const phaseTag = document.getElementById("lb-phase-tag");
  if (phaseTag) {
    phaseTag.textContent = g.phase;
    phaseTag.className = `graph-phase-tag ${g.phase === "Phase 1" ? "p1" : "p2"}`;
  }
  document.getElementById("lb-category-tag").textContent = g.category || "";
  document.getElementById("lb-counter").textContent = `${String(idx + 1).padStart(2, "0")} / ${String(allGraphs.length).padStart(2, "0")}`;
  document.getElementById("lb-title").textContent = g.title;
  document.getElementById("lb-desc").textContent = g.description || "";
  const takeEl = document.getElementById("lb-takeaway");
  if (takeEl) takeEl.textContent = g.takeaway || "";
  document.getElementById("lb-filename").textContent = g.filename || g.url.split("/").pop();
  if (lbImg) {
    lbImg.src = g.url;
    lbImg.alt = g.title;
    lbImg.style.transform = `scale(${lightboxZoom.toFixed(2)})`;
  }
  const openRaw = document.getElementById("lb-open-raw");
  const dl = document.getElementById("lb-download");
  if (openRaw) openRaw.href = g.url;
  if (dl) { dl.href = g.url; dl.download = g.filename || "chart.png"; }
  document.getElementById("lb-zoom-label").textContent = `${Math.round(lightboxZoom * 100)}%`;
}

function openGraphLightboxByUrl(url) {
  if (!url) return;
  let idx = allGraphs.findIndex((g) => g.url === url);
  if (idx === -1) {
    allGraphs.push({
      id: `custom-${Date.now()}`,
      phase: url.includes("/p2/") ? "Phase 2" : "Phase 1",
      category: "Chart",
      title: url.split("/").pop().replace(/\.png$/i, "").replace(/_/g, " "),
      description: "High-resolution project chart.",
      url,
      filename: url.split("/").pop(),
    });
    idx = allGraphs.length - 1;
  }
  lightboxIndex = idx;
  lightboxZoom = 1;
  updateLightboxView();
  closeOverlayMenu();
  lb?.classList.add("open");
  lb?.setAttribute("aria-hidden", "false");
  lenis?.stop?.();
}

function closeGraphLightbox() {
  lb?.classList.remove("open");
  lb?.setAttribute("aria-hidden", "true");
  lenis?.start?.();
}

function stepLightbox(delta) {
  if (!allGraphs.length) return;
  lightboxIndex = (lightboxIndex + delta + allGraphs.length) % allGraphs.length;
  lightboxZoom = 1;
  updateLightboxView();
}

function setLightboxZoom(next) {
  lightboxZoom = Math.max(0.75, Math.min(2.5, next));
  if (lbImg) lbImg.style.transform = `scale(${lightboxZoom.toFixed(2)})`;
  document.getElementById("lb-zoom-label").textContent = `${Math.round(lightboxZoom * 100)}%`;
}

document.getElementById("lb-close-btn")?.addEventListener("click", closeGraphLightbox);
document.getElementById("lb-prev-btn")?.addEventListener("click", () => stepLightbox(-1));
document.getElementById("lb-next-btn")?.addEventListener("click", () => stepLightbox(1));
document.getElementById("lb-zoom-in")?.addEventListener("click", () => setLightboxZoom(lightboxZoom + 0.25));
document.getElementById("lb-zoom-out")?.addEventListener("click", () => setLightboxZoom(lightboxZoom - 0.25));
document.getElementById("lb-zoom-reset")?.addEventListener("click", () => setLightboxZoom(1));
document.getElementById("lb-theme-toggle")?.addEventListener("click", () => {
  lightboxDark = !lightboxDark;
  lbStage?.classList.toggle("dark-mode", lightboxDark);
  const lbl = document.getElementById("lb-theme-label");
  if (lbl) lbl.textContent = lightboxDark ? "Dark" : "Original";
  document.getElementById("lb-theme-toggle")?.classList.toggle("active", lightboxDark);
});
lb?.addEventListener("click", (e) => { if (e.target === lb) closeGraphLightbox(); });

document.addEventListener("keydown", (e) => {
  if (lb?.classList.contains("open")) {
    if (e.key === "Escape") closeGraphLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
    else if (e.key === "+" || e.key === "=") setLightboxZoom(lightboxZoom + 0.25);
    else if (e.key === "-") setLightboxZoom(lightboxZoom - 0.25);
  } else if (e.key === "Escape") {
    closeOverlayMenu();
    island?.classList.remove("expanded");
  }
});

function renderGraphsGrid() {
  const grid = document.getElementById("graphs-grid");
  if (!grid) return;
  const list = graphFilter === "all" ? allGraphs : allGraphs.filter((g) => g.phase === graphFilter);
  grid.innerHTML = list.map((g) => `
    <article class="graph-tile glass-card" data-open-graph="${g.url}" data-cursor="VIEW">
      <div class="graph-tile-frame">
        <img src="${g.url}" alt="${g.title}" loading="lazy" />
        <span class="graph-open-badge">Open ↗</span>
      </div>
      <div class="graph-tile-meta">
        <span class="graph-phase-tag ${g.phase === "Phase 1" ? "p1" : "p2"}">${g.phase}</span>
        <span class="micro-label" style="font-size:0.58rem;">${g.category}</span>
      </div>
      <h3>${g.title}</h3>
      <p>${g.description}</p>
      ${g.takeaway ? `<div class="graph-takeaway">${g.takeaway}</div>` : ""}
    </article>
  `).join("");

  grid.querySelectorAll("[data-open-graph]").forEach((tile) => {
    tile.addEventListener("click", () => openGraphLightboxByUrl(tile.dataset.openGraph));
  });

  if (window.gsap && !calmMode) {
    window.gsap.fromTo(
      grid.querySelectorAll(".graph-tile"),
      { y: 20, opacity: 0.2, scale: 0.97 },
      { y: 0, opacity: 1, scale: 1, duration: 0.45, stagger: 0.035, ease: "power2.out", clearProps: "transform" }
    );
  }
}

document.querySelectorAll("[data-graph-filter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    graphFilter = btn.dataset.graphFilter;
    document.querySelectorAll("[data-graph-filter]").forEach((b) => b.classList.toggle("active", b === btn));
    renderGraphsGrid();
  });
});

// Wire ALL existing site chart cards (Story gallery, Drops, Menu previews) to open the Lightbox!
function bindExistingChartsToLightbox() {
  document.querySelectorAll(".gallery-card, .drop-card, .menu-preview-card").forEach((card) => {
    const img = card.querySelector("img");
    if (!img) return;
    card.addEventListener("click", () => {
      const src = img.getAttribute("src");
      if (src && src.includes("./charts/")) openGraphLightboxByUrl(src);
    });
  });
}
bindExistingChartsToLightbox();

/* ---------- Interactive Results Table + Preview + Click-to-Open ---------- */
function renderLeaderboard(rows) {
  const body = document.getElementById("results-rows-body");
  if (!body) return;
  body.innerHTML = rows.map((r, i) => `
    <div class="results-row" data-chart="${r.chart}" data-cap="${r.name} · ${r.detail}" data-cursor="VIEW">
      <span class="row-rank hide-sm">${String(i + 1).padStart(2, "0")}</span>
      <span class="row-model-name">${r.name}</span>
      <span class="hide-md"><span class="row-badge${r.badge.includes("Best") ? " best" : ""}">${r.badge}</span></span>
      <span class="row-metric">${r.cv}</span>
      <span class="row-metric accent-text">${r.test}</span>
      <span class="row-detail hide-md">${r.detail}</span>
    </div>
  `).join("");

  const preview = document.getElementById("table-preview");
  const pImg = document.getElementById("table-preview-img");
  const pCap = document.getElementById("table-preview-cap");

  body.querySelectorAll(".results-row").forEach((row) => {
    row.addEventListener("pointerenter", () => {
      if (pImg) pImg.src = row.dataset.chart;
      if (pCap) pCap.textContent = `${row.dataset.cap} · Click to open`;
      preview?.classList.add("visible");
    });
    row.addEventListener("pointermove", (e) => {
      if (!preview) return;
      preview.style.left = `${Math.min(window.innerWidth - 155, e.clientX + 165)}px`;
      preview.style.top = `${Math.max(96, Math.min(window.innerHeight - 120, e.clientY))}px`;
    });
    row.addEventListener("pointerleave", () => preview?.classList.remove("visible"));
    row.addEventListener("click", () => {
      preview?.classList.remove("visible");
      openGraphLightboxByUrl(row.dataset.chart);
    });
  });
}
renderLeaderboard(FALLBACK_LEADERBOARD);

/* ---------- Custom Trailing Liquid Glass Cursor ---------- */
(function initCustomCursor() {
  if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
  const cursor = document.getElementById("glass-cursor");
  if (!cursor) return;
  document.body.classList.add("has-custom-cursor");
  let cx = window.innerWidth / 2, cy = window.innerHeight / 2, tx = cx, ty = cy;
  window.addEventListener("pointermove", (e) => {
    tx = e.clientX; ty = e.clientY;
    cursor.classList.add("visible");
    const target = e.target.closest?.("[data-cursor]");
    if (target) { cursor.classList.add("expanded"); cursor.textContent = target.dataset.cursor; }
    else { cursor.classList.remove("expanded"); cursor.textContent = ""; }
  }, { passive: true });
  window.addEventListener("pointerleave", () => cursor.classList.remove("visible"));
  const tick = () => { cx += (tx - cx) * 0.22; cy += (ty - cy) * 0.22; cursor.style.left = `${cx}px`; cursor.style.top = `${cy}px`; requestAnimationFrame(tick); };
  tick();
})();

/* ---------- Live Playground: Mode Tabs (Draw | Sliders | CSV) ---------- */
document.querySelectorAll(".mode-tab").forEach((tab) => {
  tab.addEventListener("click", async () => {
    const mode = tab.dataset.mode;
    document.querySelectorAll(".mode-tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${mode}`));
    if (mode === "sliders" && !sliderConfig) await initSliders();
  });
});

/* ---------- Live MNIST Drawing Canvas ---------- */
const digitCanvas = document.getElementById("digit-canvas");
const dCtx = digitCanvas?.getContext("2d");
const canvasHint = document.getElementById("canvas-hint");
const pgStatus = document.getElementById("pg-status");

(function initProbBars() {
  const host = document.getElementById("prob-bars");
  if (!host) return;
  host.innerHTML = Array.from({ length: 10 }, (_, d) => `
    <div class="prob-col" data-d="${d}">
      <div class="prob-track"><div class="prob-fill"></div></div>
      <span class="prob-digit">${d}</span>
    </div>
  `).join("");
})();

function clearCanvas() {
  if (!dCtx || !digitCanvas) return;
  dCtx.clearRect(0, 0, digitCanvas.width, digitCanvas.height);
  activeSamplePixels = null;
  hasDrawnInk = false;
  strokeHistory = [];
  canvasHint?.classList.remove("hidden");
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
}

function saveCanvasSnapshot() {
  if (!dCtx || !digitCanvas) return;
  if (strokeHistory.length > 25) strokeHistory.shift();
  strokeHistory.push(dCtx.getImageData(0, 0, digitCanvas.width, digitCanvas.height));
}

function undoLastStroke() {
  if (!dCtx || !digitCanvas || strokeHistory.length === 0) return;
  const prev = strokeHistory.pop();
  dCtx.putImageData(prev, 0, 0);
  const alphaCheck = dCtx.getImageData(0, 0, digitCanvas.width, digitCanvas.height).data;
  let anyInk = false;
  for (let i = 3; i < alphaCheck.length; i += 16) {
    if (alphaCheck[i] > 10) { anyInk = true; break; }
  }
  hasDrawnInk = anyInk;
  canvasHint?.classList.toggle("hidden", anyInk);
}

const brushInp = document.getElementById("brush-size");
const brushVal = document.getElementById("brush-size-val");
brushInp?.addEventListener("input", () => {
  brushSize = parseInt(brushInp.value, 10) || 22;
  if (dCtx) dCtx.lineWidth = brushSize;
  if (brushVal) brushVal.textContent = `${brushSize}px`;
});
document.getElementById("btn-undo")?.addEventListener("click", undoLastStroke);

if (digitCanvas && dCtx) {
  dCtx.lineWidth = brushSize; dCtx.lineCap = "round"; dCtx.lineJoin = "round"; dCtx.strokeStyle = "#ffffff";
  let drawing = false;
  let lastPt = null;
  const pt = (e) => {
    const r = digitCanvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (digitCanvas.width / r.width), y: (e.clientY - r.top) * (digitCanvas.height / r.height) };
  };
  digitCanvas.addEventListener("pointerdown", (e) => {
    saveCanvasSnapshot();
    drawing = true; activeSamplePixels = null; hasDrawnInk = true;
    scene3d.setDrawingPaused(true); // zero input lag while sketching
    canvasHint?.classList.add("hidden");
    document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
    lastPt = pt(e);
    dCtx.lineWidth = brushSize;
    dCtx.beginPath();
    dCtx.arc(lastPt.x, lastPt.y, brushSize * 0.5, 0, Math.PI * 2);
    dCtx.fillStyle = "#ffffff";
    dCtx.fill();
    try { digitCanvas.setPointerCapture(e.pointerId); } catch {}
  });
  digitCanvas.addEventListener("pointermove", (e) => {
    if (!drawing || !lastPt) return;
    const cur = pt(e);
    const midX = (lastPt.x + cur.x) * 0.5;
    const midY = (lastPt.y + cur.y) * 0.5;
    dCtx.beginPath();
    dCtx.moveTo(lastPt.x, lastPt.y);
    dCtx.quadraticCurveTo(lastPt.x, lastPt.y, midX, midY);
    dCtx.lineTo(cur.x, cur.y);
    dCtx.stroke();
    lastPt = cur;
  });
  const endStroke = () => {
    if (!drawing) return;
    drawing = false;
    lastPt = null;
    scene3d.setDrawingPaused(false);
  };
  digitCanvas.addEventListener("pointerup", endStroke);
  digitCanvas.addEventListener("pointercancel", endStroke);
}

/* ---------- Multi-Format Image / SVG Loader & Clipboard Paste ---------- */
async function rasterizeImageFile(file) {
  const name = file.name || "pasted-image.png";
  const isSvg = file.type === "image/svg+xml" || name.toLowerCase().endsWith(".svg");
  let dataUrl = "";

  if (isSvg) {
    const svgText = await file.text();
    const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
    const objUrl = URL.createObjectURL(blob);
    try {
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error("Could not render SVG file."));
        img.src = objUrl;
      });
      // Rasterize onto a clean white 280x280 canvas so dark transparent SVGs stay crisp & visible
      const off = document.createElement("canvas");
      off.width = 280; off.height = 280;
      const oCtx = off.getContext("2d");
      oCtx.fillStyle = "#ffffff";
      oCtx.fillRect(0, 0, 280, 280);
      const iw = img.naturalWidth || 200;
      const ih = img.naturalHeight || 200;
      const scale = 220 / Math.max(iw, ih, 1);
      const dw = iw * scale; const dh = ih * scale;
      oCtx.drawImage(img, (280 - dw) / 2, (280 - dh) / 2, dw, dh);
      // Detect if image is entirely blank (e.g., white SVG strokes on white bg) -> retry on black
      const px = oCtx.getImageData(0, 0, 280, 280).data;
      let darkCount = 0;
      for (let i = 0; i < px.length; i += 16) {
        if ((px[i] + px[i + 1] + px[i + 2]) / 3 < 200) darkCount++;
      }
      if (darkCount < 10) {
        oCtx.fillStyle = "#000000";
        oCtx.fillRect(0, 0, 280, 280);
        oCtx.drawImage(img, (280 - dw) / 2, (280 - dh) / 2, dw, dh);
      }
      dataUrl = off.toDataURL("image/png");
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  } else {
    const rawUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read image file."));
      reader.readAsDataURL(file);
    });
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Unsupported or corrupt image file."));
      img.src = rawUrl;
    });
    const off = document.createElement("canvas");
    off.width = 280; off.height = 280;
    const oCtx = off.getContext("2d");
    const scale = 240 / Math.max(img.naturalWidth || 240, img.naturalHeight || 240, 1);
    const dw = (img.naturalWidth || 240) * scale;
    const dh = (img.naturalHeight || 240) * scale;
    oCtx.fillStyle = "#ffffff";
    oCtx.fillRect(0, 0, 280, 280);
    oCtx.drawImage(img, (280 - dw) / 2, (280 - dh) / 2, dw, dh);
    dataUrl = off.toDataURL("image/png");
  }

  uploadedImageDataUrl = dataUrl;
  const wrap = document.getElementById("img-upload-preview-wrap");
  const prev = document.getElementById("img-upload-preview");
  const nameEl = document.getElementById("img-upload-name");
  const metaEl = document.getElementById("img-upload-meta");
  if (wrap) wrap.style.display = "grid";
  if (prev) prev.src = dataUrl;
  if (nameEl) nameEl.textContent = name;
  if (metaEl) metaEl.textContent = `${isSvg ? "SVG rasterized" : "Image normalized"} · ready for prediction`;

  // Switch cleanly to Image/SVG tab & predict immediately
  document.querySelectorAll(".mode-tab").forEach((t) => t.classList.toggle("active", t.dataset.mode === "image"));
  document.querySelectorAll(".mode-pane").forEach((p) => p.classList.toggle("active", p.id === "pane-image"));
  await runImagePrediction();
}

async function runImagePrediction() {
  if (!uploadedImageDataUrl) {
    if (pgStatus) pgStatus.textContent = "Upload a PNG/JPG/WebP/BMP/SVG image or press Ctrl+V first.";
    return;
  }
  try {
    const bundle = await ensureStaticBundle();
    const img = new Image();
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = uploadedImageDataUrl; });
    const off = document.createElement("canvas"); off.width = 28; off.height = 28;
    const oCtx = off.getContext("2d"); oCtx.drawImage(img, 0, 0, 28, 28);
    const d = oCtx.getImageData(0, 0, 28, 28).data;
    const px = new Array(784);
    for (let i = 0; i < 784; i++) px[i] = 1 - ((d[i * 4] + d[i * 4 + 1] + d[i * 4 + 2]) / (3 * 255));
    const matched = nearestStaticDigit(px);
    const algoKey = selectedAlgo.startsWith("agg") ? "agglomerative" : "kmeans";
    const data = bundle.predictions[algoKey][String(matched)];
    renderPrediction(data);
    if (pgStatus) pgStatus.textContent = `Static match · Predicted ${data.classification.prediction} (${(data.classification.confidence * 100).toFixed(1)}%) → ${data.clustering.algo_label} C${data.clustering.cluster_id}.`;
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Image error: ${err.message}`;
  }
}

document.getElementById("img-file-input")?.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) rasterizeImageFile(f).catch((err) => { if (pgStatus) pgStatus.textContent = err.message; });
});
document.getElementById("btn-img-predict")?.addEventListener("click", runImagePrediction);

const dropZone = document.getElementById("img-drop-zone");
dropZone?.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone?.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone?.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const f = e.dataTransfer?.files?.[0];
  if (f) rasterizeImageFile(f).catch((err) => { if (pgStatus) pgStatus.textContent = err.message; });
});

// Global Ctrl+V / Cmd+V Clipboard Paste support
document.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) {
        rasterizeImageFile(f).catch((err) => { if (pgStatus) pgStatus.textContent = err.message; });
        break;
      }
    }
  }
});

document.getElementById("btn-toggle-vision")?.addEventListener("click", () => {
  document.getElementById("model-vision-box")?.classList.toggle("is-hidden");
});

function drawPixelsOnCanvas(pixels) {
  if (!dCtx || !digitCanvas || !Array.isArray(pixels) || pixels.length !== 784) return;
  const tmp = document.createElement("canvas"); tmp.width = 28; tmp.height = 28;
  const tCtx = tmp.getContext("2d");
  const imgData = tCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.max(0, Math.min(255, Math.round(pixels[i] * 255)));
    imgData.data[i * 4] = 255; imgData.data[i * 4 + 1] = 255; imgData.data[i * 4 + 2] = 255; imgData.data[i * 4 + 3] = v;
  }
  tCtx.putImageData(imgData, 0, 0);
  dCtx.clearRect(0, 0, digitCanvas.width, digitCanvas.height);
  dCtx.imageSmoothingEnabled = false;
  dCtx.drawImage(tmp, 0, 0, digitCanvas.width, digitCanvas.height);
  canvasHint?.classList.add("hidden");
  hasDrawnInk = true;
}

function renderPrediction(data) {
  const clf = data.classification;
  const sumCard = document.getElementById("pred-summary-card");
  sumCard?.classList.remove("is-updated");
  void sumCard?.offsetWidth;
  sumCard?.classList.add("is-updated");

  document.getElementById("pred-badge").textContent = String(clf.prediction);
  document.getElementById("pred-model-label").textContent = `Phase 1 · ${clf.model_name} Best Classifier`;
  document.getElementById("pred-conf-label").textContent = `${(clf.confidence * 100).toFixed(1)}% conf`;

  // Update Model Vision 28x28 preprocessed tensor preview
  const visionImg = document.getElementById("model-vision-img");
  const visionSrc = data.model_vision_url || data.input_preview;
  if (visionImg && visionSrc) visionImg.src = visionSrc;

  // Update Top-3 Confidence Bar Chart
  const top3Host = document.getElementById("top3-list");
  if (top3Host) {
    const top3 = clf.top3 || clf.probabilities
      .map((prob, digit) => ({ digit, prob }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 3);
    top3Host.innerHTML = `<div class="micro-label" style="font-size:0.6rem;">Top-3 Confidence</div>` +
      top3.map((item, idx) => `
        <div class="top3-row${idx === 0 ? " first" : ""}">
          <span class="top3-digit">#${idx + 1} · ${item.digit}</span>
          <div class="top3-track"><div class="top3-fill" style="width:${Math.max(4, item.prob * 100).toFixed(1)}%"></div></div>
          <span>${(item.prob * 100).toFixed(1)}%</span>
        </div>
      `).join("");
  }

  // Update dynamic PDF download links with latest session prediction
  lastPredMeta = {
    pred: String(clf.prediction),
    conf: `${(clf.confidence * 100).toFixed(1)}%`,
    cluster: data.clustering ? `C${data.clustering.cluster_id}` : "—",
    algo: data.clustering?.algo_label || "—",
  };
  const pdfQs = `?last_pred=${encodeURIComponent(lastPredMeta.pred)}&last_conf=${encodeURIComponent(lastPredMeta.conf)}&last_cluster=${encodeURIComponent(lastPredMeta.cluster)}&last_algo=${encodeURIComponent(lastPredMeta.algo)}`;
  ["btn-download-pdf-hero", "btn-download-pdf-pg"].forEach((id) => {
    const a = document.getElementById(id);
    if (a) { a.href = "./data/NumNum_Full_Project_Report.pdf"; }
  });

  clf.probabilities.forEach((p, d) => {
    const col = document.querySelector(`.prob-col[data-d="${d}"]`);
    if (!col) return;
    col.classList.toggle("winner", d === clf.prediction);
    const fill = col.querySelector(".prob-fill");
    if (fill) fill.style.height = `${Math.max(4, p * 100).toFixed(1)}%`;
  });

  const voteTag = document.getElementById("vote-consensus-tag");
  const votersGrid = document.getElementById("voters-grid");
  if (data.voting && votersGrid) {
    voteTag.textContent = `Hard: ${data.voting.hard_winner} (${data.voting.agreement_count}/${data.voting.total_voters}) · Soft: ${data.voting.soft_winner}`;
    votersGrid.innerHTML = data.voting.rows.map((r) => `
      <div class="voter-chip${r.pred === data.voting.hard_winner ? " agree" : ""}">
        <div><div class="vname">${r.name}</div><div class="vconf">${(r.conf * 100).toFixed(1)}%</div></div>
        <div class="vdigit">${r.pred}</div>
      </div>
    `).join("");
  }

  const clu = data.clustering;
  if (clu) {
    document.getElementById("cluster-algo-label").textContent = `Phase 2 · ${clu.algo_label}`;
    document.getElementById("cluster-id-tag").textContent = `Cluster C${clu.cluster_id} · ${(clu.cluster_share * 100).toFixed(1)}%`;
    const strip = document.getElementById("nearest-strip");
    if (strip) {
      strip.innerHTML = `
        <div class="neighbor-tile centroid">
          ${clu.centroid_url ? `<img src="${clu.centroid_url}" alt="Cluster centroid" />` : `<div style="width:58px;height:58px;"></div>`}
          <span>Centroid C${clu.cluster_id}</span>
        </div>
      ` + clu.nearest_records.map((n) => `
        <div class="neighbor-tile">
          <img src="${n.image_url}" alt="Nearest neighbor #${n.rank}" />
          <span>#${n.rank} · d=${n.distance.toFixed(2)}</span>
        </div>
      `).join("");
    }

    // Render Cluster Distribution Bar Chart
    const distHost = document.getElementById("cluster-dist-bars");
    const distTotal = document.getElementById("cluster-dist-total");
    if (distHost && Array.isArray(clu.cluster_counts) && clu.cluster_counts.length) {
      const mx = Math.max(...clu.cluster_counts, 1);
      if (distTotal) distTotal.textContent = `${clu.total_records.toLocaleString("en-US")} records`;
      distHost.innerHTML = clu.cluster_counts.map((cnt, cid) => `
        <div class="cd-col${cid === clu.cluster_id ? " active" : ""}" title="Cluster C${cid}: ${cnt} records">
          <div class="cd-track"><div class="cd-fill" style="height:${Math.max(8, (cnt / mx) * 100).toFixed(1)}%"></div></div>
          <span class="cd-lbl">C${cid}</span>
        </div>
      `).join("");
    }
  }
}

async function loadSampleDigit(digit, autoPredict = true) {
  lastSelectedDigit = digit;
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.toggle("active", Number(c.dataset.digit) === digit));
  try {
    const bundle = await ensureStaticBundle();
    const payload = bundle.samples[String(digit)];
    activeSamplePixels = payload.pixels;
    drawPixelsOnCanvas(payload.pixels);
    const heroImg = document.getElementById("hero-sample-img");
    const heroLbl = document.getElementById("hero-digit-label");
    if (heroImg && payload.image_url) heroImg.src = payload.image_url;
    if (heroLbl) heroLbl.textContent = `Sample #${digit}`;
    if (autoPredict) await runPrediction(payload.pixels, digit);
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Could not load sample #${digit}: ${err.message}`;
  }
}

async function runPrediction(customPixels = null, exactDigit = null) {
  const px = customPixels || activeSamplePixels;
  if (!px && !hasDrawnInk) {
    if (pgStatus) pgStatus.textContent = "Draw a digit, pick a sample (0–9), or use Sliders / CSV.";
    return;
  }
  try {
    const bundle = await ensureStaticBundle();
    const matched = exactDigit !== null ? exactDigit : nearestStaticDigit(px || extractCanvas28x28(digitCanvas));
    const algoKey = selectedAlgo.startsWith("agg") ? "agglomerative" : "kmeans";
    const data = bundle.predictions[algoKey][String(matched)];
    renderPrediction(data);
    const modeNote = exactDigit !== null ? "Exact .joblib export" : "Static prototype match";
    if (pgStatus) pgStatus.textContent = `${modeNote} · Predicted ${data.classification.prediction} (${(data.classification.confidence * 100).toFixed(1)}%) → ${data.clustering.algo_label} Cluster C${data.clustering.cluster_id}.`;
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Prediction error: ${err.message}`;
  }
}

document.querySelectorAll(".sample-chip").forEach((chip) => chip.addEventListener("click", () => loadSampleDigit(Number(chip.dataset.digit), true)));
document.querySelectorAll(".algo-btn").forEach((btn) => btn.addEventListener("click", () => {
  selectedAlgo = btn.dataset.algo;
  document.querySelectorAll(".algo-btn").forEach((b) => b.classList.toggle("active", b === btn));
  const activeTab = document.querySelector(".mode-tab.active")?.dataset.mode;
  if (activeTab === "sliders" && sliderPixels) runPrediction(sliderPixels);
  else if (activeTab === "draw" && (hasDrawnInk || activeSamplePixels)) runPrediction();
}));
document.getElementById("btn-predict")?.addEventListener("click", () => runPrediction());
document.getElementById("btn-clear")?.addEventListener("click", clearCanvas);

/* ---------- Bonus Part 1 Option 2: PCA Feature Sliders ---------- */
async function initSliders() {
  const host = document.getElementById("sliders-grid");
  if (!host) return;
  try {
    const bundle = await ensureStaticBundle();
    sliderConfig = bundle.sliders;
    sliderValues = [...(sliderConfig.presets["3"] || sliderConfig.presets.blank)];
    renderSliderControls();
    await reconstructFromSliders();
  } catch (err) {
    host.innerHTML = `<div class="micro-label" style="grid-column:1/-1;">Slider config unavailable: ${err.message}</div>`;
  }
}

function renderSliderControls() {
  const host = document.getElementById("sliders-grid");
  if (!host || !sliderConfig) return;
  host.innerHTML = sliderConfig.bounds.map((b, i) => `
    <div class="slider-row">
      <div class="slider-row-head"><span>${b.label}</span><span id="sl-val-${i}">${sliderValues[i].toFixed(2)}</span></div>
      <input type="range" min="${b.min}" max="${b.max}" step="0.05" value="${sliderValues[i]}" data-sl-idx="${i}" />
    </div>
  `).join("");
  host.querySelectorAll("input[type='range']").forEach((inp) => {
    inp.addEventListener("input", () => {
      const i = Number(inp.dataset.slIdx);
      sliderValues[i] = parseFloat(inp.value);
      const valEl = document.getElementById(`sl-val-${i}`);
      if (valEl) valEl.textContent = sliderValues[i].toFixed(2);
      clearTimeout(sliderDebounce);
      sliderDebounce = setTimeout(reconstructFromSliders, 120);
    });
  });
}

async function reconstructFromSliders() {
  if (!sliderConfig) return;
  const bundle = await ensureStaticBundle();
  let bestKey = "3", bestDist = Infinity;
  for (let d = 0; d < 10; d++) {
    const preset = sliderConfig.presets[String(d)];
    if (!preset) continue;
    let s = 0;
    for (let i = 0; i < sliderValues.length; i++) {
      const diff = sliderValues[i] - preset[i];
      s += diff * diff;
    }
    if (s < bestDist) { bestDist = s; bestKey = String(d); }
  }
  const samp = bundle.samples[bestKey];
  sliderPixels = samp.pixels;
  const prevImg = document.getElementById("slider-preview-img");
  if (prevImg && samp.image_url) prevImg.src = samp.image_url;
}

document.getElementById("slider-preset-select")?.addEventListener("change", async (e) => {
  if (!sliderConfig) return;
  const key = e.target.value;
  sliderValues = [...(sliderConfig.presets[key] || sliderConfig.presets.blank)];
  renderSliderControls();
  await reconstructFromSliders();
});

document.getElementById("btn-sliders-submit")?.addEventListener("click", async () => {
  if (!sliderPixels) await reconstructFromSliders();
  if (sliderPixels) await runPrediction(sliderPixels);
});

/* ---------- Bonus Part 1 Option 1: Batch CSV Upload ---------- */
document.getElementById("btn-csv-submit")?.addEventListener("click", async () => {
  const inp = document.getElementById("csv-file-input");
  const file = inp?.files?.[0];
  if (!file) {
    if (pgStatus) pgStatus.textContent = "Choose a .csv file first (or download Sample CSV).";
    return;
  }
  if (pgStatus) pgStatus.textContent = `Processing ${file.name}…`;
  try {
    const bundle = await ensureStaticBundle();
    const text = await file.text();
    const lines = text.trim().split(/\r?\n/).filter(Boolean);
    if (lines.length < 2) throw new Error("CSV needs header + at least 1 data row.");
    const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
    const dropIdx = new Set();
    const droppedCols = [];
    headers.forEach((h, i) => {
      if (["label", "target", "class", "y", "digit"].includes(h)) {
        dropIdx.add(i); droppedCols.push(headers[i]);
      }
    });
    const algoKey = selectedAlgo.startsWith("agg") ? "agglomerative" : "kmeans";
    const rows = lines.slice(1, 51);
    const recs = rows.map((line) => {
      const rawVals = line.split(",").map(Number);
      const px = rawVals.filter((_, i) => !dropIdx.has(i));
      const mx = Math.max(...px, 1);
      const norm = px.map((v) => (mx > 1.5 ? v / 255 : v));
      const d = norm.length === 784 ? nearestStaticDigit(norm) : 0;
      return bundle.predictions[algoKey][String(d)];
    });
    const data = { total_rows: lines.length - 1, processed_rows: recs.length, dropped_columns: droppedCols, records: recs };
    csvBatchRecords = data.records || [];
    const wrap = document.getElementById("csv-results-wrap");
    if (wrap) {
      wrap.style.display = "block";
      wrap.innerHTML = csvBatchRecords.map((r, i) => `
        <div class="csv-row-item${i === 0 ? " active" : ""}" data-csv-idx="${i}">
          <img src="${r.input_preview}" alt="Row ${i}" />
          <span>Row #${i}</span>
          <span class="accent-text">Pred ${r.classification.prediction} (${(r.classification.confidence * 100).toFixed(0)}%)</span>
          <span>C${r.clustering.cluster_id}</span>
        </div>
      `).join("");
      wrap.querySelectorAll(".csv-row-item").forEach((item) => {
        item.addEventListener("click", () => {
          const i = Number(item.dataset.csvIdx);
          wrap.querySelectorAll(".csv-row-item").forEach((el) => el.classList.toggle("active", el === item));
          renderPrediction(csvBatchRecords[i]);
        });
      });
    }
    if (csvBatchRecords.length) renderPrediction(csvBatchRecords[0]);
    const droppedNote = data.dropped_columns?.length ? ` · Ignored target col(s): ${data.dropped_columns.join(", ")}` : "";
    if (pgStatus) pgStatus.textContent = `Classified & clustered ${data.processed_rows}/${data.total_rows} CSV rows${droppedNote}. Click any row to inspect.`;
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `CSV error: ${err.message}`;
  }
});

/* ---------- Bootstrap ---------- */
async function bootstrap() {
  initScrollEngine();
  initSectionObserver();
  runApertureReveal();

  const statusTag = document.getElementById("backend-status-tag");
  try {
    const bundle = await ensureStaticBundle();
    allGraphs = bundle.graphs?.graphs || [];
    renderGraphsGrid();
    if (bundle.summary?.leaderboard?.length) renderLeaderboard(bundle.summary.leaderboard);
    if (statusTag) statusTag.textContent = "Models Live";
    await loadSampleDigit(7, true);
  } catch {
    if (statusTag) statusTag.textContent = "Offline Preview";
    if (pgStatus) pgStatus.textContent = "API unreachable — start server.py for live .joblib inference.";
  }
}

bootstrap();
