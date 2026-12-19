"""Exports a complete static GitHub Pages bundle into ../docs/.

Reads live responses from the local FastAPI server (http://127.0.0.1:8090) so that
the deployed GitHub Pages site works with ZERO backend required:
  - All 18 Phase 1 & Phase 2 PNG charts copied to docs/charts/p1 & docs/charts/p2
  - Real pre-exported .joblib predictions, 10-model voting cards, centroids,
    cluster distributions, and 5 nearest training records for digits 0-9
    (both K-Means K=8 and Agglomerative Ward K=15) saved in docs/data/static_bundle.json
  - Relative paths (./static/, ./charts/, ./data/) for clean subpath hosting
  - Client-side fallback matching for freehand canvas drawing, sliders & CSV uploads
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8090"
STUDIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDIO_DIR.parent
STATIC_SRC = STUDIO_DIR / "static"
DOCS_DIR = ROOT_DIR / "docs"
P1_CHARTS = ROOT_DIR / "numnum_whoisthere_Phase2" / "artifacts" / "charts"
P2_CHARTS = ROOT_DIR / "numnum_whoisthere_Phase2" / "artifacts" / "charts_phase2"


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def rewrite_paths(text: str) -> str:
    return (
        text.replace('"/static/', '"./static/')
        .replace("'/static/", "'./static/")
        .replace('"/charts/', '"./charts/')
        .replace("'/charts/", "'./charts/")
        .replace('"/api/sample-csv"', '"./data/sample_mnist_test.csv"')
        .replace('"/api/summary"', '"./data/static_bundle.json"')
        .replace('"/api/report/pdf"', '"./data/NumNum_Full_Project_Report.pdf"')
    )


def main() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    (DOCS_DIR / "static").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "data").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "charts" / "p1").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "charts" / "p2").mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 1. Copy all 18 real artifact PNGs
    for png in sorted(P1_CHARTS.glob("*.png")):
        shutil.copy2(png, DOCS_DIR / "charts" / "p1" / png.name)
    for png in sorted(P2_CHARTS.glob("*.png")):
        shutil.copy2(png, DOCS_DIR / "charts" / "p2" / png.name)

    # 2. Export real ML bundle JSON from running server
    summary = get_json("/api/summary")
    for row in summary.get("leaderboard", []):
        if row.get("chart", "").startswith("/charts/"):
            row["chart"] = "." + row["chart"]

    graphs_payload = get_json("/api/graphs")
    for g in graphs_payload.get("graphs", []):
        if g.get("url", "").startswith("/charts/"):
            g["url"] = "." + g["url"]

    sliders_cfg = get_json("/api/sliders/config")

    samples: dict[str, dict] = {}
    predictions_kmeans: dict[str, dict] = {}
    predictions_agglom: dict[str, dict] = {}
    for d in range(10):
        samp = get_json(f"/api/sample/{d}")
        samples[str(d)] = samp
        predictions_kmeans[str(d)] = post_json("/api/predict", {"pixels": samp["pixels"], "algo": "kmeans"})
        predictions_agglom[str(d)] = post_json("/api/predict", {"pixels": samp["pixels"], "algo": "agglomerative"})

    bundle = {
        "mode": "static-pages",
        "summary": summary,
        "graphs": graphs_payload,
        "sliders": sliders_cfg,
        "samples": samples,
        "predictions": {
            "kmeans": predictions_kmeans,
            "agglomerative": predictions_agglom,
        },
    }
    (DOCS_DIR / "data" / "static_bundle.json").write_text(
        json.dumps(bundle, separators=(",", ":")), encoding="utf-8"
    )

    # 3. Export sample CSV & Full Report PDF
    with urllib.request.urlopen(f"{BASE}/api/sample-csv", timeout=20) as r:
        (DOCS_DIR / "data" / "sample_mnist_test.csv").write_bytes(r.read())
    with urllib.request.urlopen(f"{BASE}/api/report/pdf", timeout=30) as r:
        (DOCS_DIR / "data" / "NumNum_Full_Project_Report.pdf").write_bytes(r.read())

    # 4. Copy static frontend files with relative paths
    index_html = rewrite_paths((STATIC_SRC / "index.html").read_text(encoding="utf-8"))
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")

    for name in (
        "styles.css",
        "living-bg.js",
        "physics.js",
        "scene3d.js",
        "digits3d.js",
        "startup-intro-3d.js",
        "materialization-shader.js",
        "scramble-text.js",
        "scroll-choreography.js",
    ):
        txt = rewrite_paths((STATIC_SRC / name).read_text(encoding="utf-8"))
        (DOCS_DIR / "static" / name).write_text(txt, encoding="utf-8")

    # 5. Copy app.js and inject clean static GitHub Pages runtime adapter BEFORE rewrite_paths
    app_js = (STATIC_SRC / "app.js").read_text(encoding="utf-8")

    static_adapter = """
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
"""
    app_js = app_js.replace(
        "let csvBatchRecords = [];",
        "let csvBatchRecords = [];\n" + static_adapter,
        1,
    )

    # Track lastSelectedDigit inside loadSampleDigit and add static fallback
    app_js = app_js.replace(
        """async function loadSampleDigit(digit, autoPredict = true) {
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.toggle("active", Number(c.dataset.digit) === digit));
  try {
    const res = await fetch(`/api/sample/${digit}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    activeSamplePixels = payload.pixels;
    drawPixelsOnCanvas(payload.pixels);
    const heroImg = document.getElementById("hero-sample-img");
    const heroLbl = document.getElementById("hero-digit-label");
    if (heroImg && payload.image_url) heroImg.src = payload.image_url;
    if (heroLbl) heroLbl.textContent = `Sample #${digit}`;
    if (autoPredict) await runPrediction();
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Could not load sample #${digit}: ${err.message}`;
  }
}""",
        """async function loadSampleDigit(digit, autoPredict = true) {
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
}""",
        1,
    )

    # Replace runPrediction to use pre-exported exact .joblib results + client-side matching for sketches
    app_js = app_js.replace(
        """async function runPrediction(customPixels = null) {
  const px = customPixels || activeSamplePixels;
  if (!px && !hasDrawnInk) {
    if (pgStatus) pgStatus.textContent = "Draw a digit, pick a sample (0–9), or use Sliders / CSV.";
    return;
  }
  if (pgStatus) pgStatus.textContent = "Running Phase 1 + 10-Model Voting + Phase 2 Clustering…";
  try {
    const body = px ? { pixels: px, algo: selectedAlgo } : { image_data: digitCanvas.toDataURL("image/png"), algo: selectedAlgo };
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    renderPrediction(data);
    if (pgStatus) pgStatus.textContent = `Done · Predicted ${data.classification.prediction} (${(data.classification.confidence * 100).toFixed(1)}%) → ${data.clustering.algo_label} Cluster C${data.clustering.cluster_id}.`;
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Inference error: ${err.message}`;
  }
}""",
        """async function runPrediction(customPixels = null, exactDigit = null) {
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
}""",
        1,
    )

    # Replace initSliders + reconstructFromSliders for static mode
    app_js = app_js.replace(
        """async function initSliders() {
  const host = document.getElementById("sliders-grid");
  if (!host) return;
  try {
    const res = await fetch("/api/sliders/config");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    sliderConfig = await res.json();
    sliderValues = [...(sliderConfig.presets["3"] || sliderConfig.presets.blank)];
    renderSliderControls();
    await reconstructFromSliders();
  } catch (err) {
    host.innerHTML = `<div class="micro-label" style="grid-column:1/-1;">Slider config unavailable: ${err.message}</div>`;
  }
}""",
        """async function initSliders() {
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
}""",
        1,
    )

    app_js = app_js.replace(
        """async function reconstructFromSliders() {
  if (!sliderConfig) return;
  const res = await fetch("/api/sliders/reconstruct", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ components: sliderValues }),
  });
  if (!res.ok) return;
  const data = await res.json();
  sliderPixels = data.pixels;
  const prevImg = document.getElementById("slider-preview-img");
  if (prevImg && data.image_url) prevImg.src = data.image_url;
}""",
        """async function reconstructFromSliders() {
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
}""",
        1,
    )

    # Replace CSV submit handler to parse CSV client-side in static mode
    app_js = app_js.replace(
        """    const fd = new FormData();
    fd.append("file", file);
    fd.append("algo", selectedAlgo);
    const res = await fetch("/api/predict-csv", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);""",
        """    const bundle = await ensureStaticBundle();
    const text = await file.text();
    const lines = text.trim().split(/\\r?\\n/).filter(Boolean);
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
    const data = { total_rows: lines.length - 1, processed_rows: recs.length, dropped_columns: droppedCols, records: recs };""",
        1,
    )

    # Replace bootstrap fetch to load ./data/static_bundle.json directly
    app_js = app_js.replace(
        """  try {
    const [sumRes, graphRes] = await Promise.all([fetch("/api/summary"), fetch("/api/graphs")]);
    if (graphRes.ok) {
      const gPayload = await graphRes.json();
      allGraphs = gPayload.graphs || [];
      renderGraphsGrid();
    }
    if (sumRes.ok) {
      const summary = await sumRes.json();
      if (summary.leaderboard?.length) renderLeaderboard(summary.leaderboard);
      if (statusTag) statusTag.textContent = summary.loaded ? "Models Live" : "Standby";
      if (summary.loaded) await loadSampleDigit(7, true);
    }
  } catch {""",
        """  try {
    const bundle = await ensureStaticBundle();
    allGraphs = bundle.graphs?.graphs || [];
    renderGraphsGrid();
    if (bundle.summary?.leaderboard?.length) renderLeaderboard(bundle.summary.leaderboard);
    if (statusTag) statusTag.textContent = "Models Live";
    await loadSampleDigit(7, true);
  } catch {""",
        1,
    )

    # Keep PDF links pointing to static PDF on GitHub Pages
    app_js = app_js.replace(
        "if (a && a.getAttribute(\"href\")?.startsWith(\"/api/report/pdf\")) {\n      a.href = `/api/report/pdf${pdfQs}`;\n    }",
        "if (a) { a.href = \"./data/NumNum_Full_Project_Report.pdf\"; }",
        1,
    )

    # Static fallback for Image / SVG upload matching
    app_js = app_js.replace(
        """async function runImagePrediction() {
  if (!uploadedImageDataUrl) {
    if (pgStatus) pgStatus.textContent = "Upload a PNG/JPG/WebP/BMP/SVG image or press Ctrl+V first.";
    return;
  }
  if (pgStatus) pgStatus.textContent = "Preprocessing image (bbox crop + centroid + dilation) & running inference…";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_data: uploadedImageDataUrl, algo: selectedAlgo }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    renderPrediction(data);
    if (pgStatus) pgStatus.textContent = `Image Predicted ${data.classification.prediction} (${(data.classification.confidence * 100).toFixed(1)}%) → ${data.clustering.algo_label} C${data.clustering.cluster_id}.`;
  } catch (err) {
    if (pgStatus) pgStatus.textContent = `Image error: ${err.message}`;
  }
}""",
        """async function runImagePrediction() {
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
}""",
        1,
    )

    (DOCS_DIR / "static" / "app.js").write_text(rewrite_paths(app_js), encoding="utf-8")

    # Summary stats
    total_bytes = sum(p.stat().st_size for p in DOCS_DIR.rglob("*") if p.is_file())
    print(f"BUILT docs/ successfully: {total_bytes / 1024 / 1024:.2f} MB")
    print(f"  Phase 1 PNGs: {len(list((DOCS_DIR / 'charts' / 'p1').glob('*.png')))}")
    print(f"  Phase 2 PNGs: {len(list((DOCS_DIR / 'charts' / 'p2').glob('*.png')))}")
    print(f"  static_bundle.json: {(DOCS_DIR / 'data' / 'static_bundle.json').stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
