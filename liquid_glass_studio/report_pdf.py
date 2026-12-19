"""Generates a polished multi-page PDF documentation report for NUMNUM Liquid Glass Studio.

Includes all 7 required sections:
  Cover Page
  1. Executive Summary & Project Overview
  2. System Architecture & Tech Stack
  3. UI/UX & Interactive 3D Design (Liquid Glass + Forged WebGL + 6 Themes)
  4. Multi-Format Input Pipeline (Canvas, PNG/JPG/WebP/BMP, SVG, Clipboard Paste)
  5. Machine Learning Model & 7-vs-1 Preprocessing Fix
  6. Performance Metrics, Embedded Charts & Latest Prediction Results
  7. Installation, First-Run Auto-Setup & Usage Guide
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OBSIDIAN = colors.HexColor("#0E1117")
GOLD = colors.HexColor("#B88912")
GOLD_LIGHT = colors.HexColor("#FBF5E4")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
CARD_BG = colors.HexColor("#F8FAFC")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle(
            "CoverKicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10,
            textColor=GOLD, spaceAfter=10, alignment=TA_CENTER,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=32,
            leading=36, textColor=OBSIDIAN, spaceAfter=12, alignment=TA_CENTER,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub", parent=base["Normal"], fontName="Helvetica", fontSize=13,
            leading=19, textColor=SLATE, spaceAfter=22, alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=17,
            leading=22, textColor=OBSIDIAN, spaceBefore=14, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
            leading=16, textColor=GOLD, spaceBefore=10, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.8,
            leading=14.5, textColor=SLATE, spaceAfter=6, alignment=TA_LEFT,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
            leading=14, textColor=SLATE, leftIndent=14, spaceAfter=3.5,
        ),
        "code": ParagraphStyle(
            "Code", parent=base["Code"], fontName="Courier", fontSize=8.3,
            leading=12, textColor=OBSIDIAN, backColor=CARD_BG,
            borderPadding=8, borderWidth=0.5, borderColor=BORDER, spaceAfter=8,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.5,
            textColor=MUTED, alignment=TA_CENTER, spaceBefore=4, spaceAfter=10,
        ),
    }


def _styled_table(rows: list[list[str]], col_widths: list[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), OBSIDIAN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.6),
        ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CARD_BG]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _add_chart(story: list[Any], path: Path, caption: str, st: dict[str, ParagraphStyle], width: float = 6.3 * inch) -> None:
    if not path.exists():
        return
    try:
        img = RLImage(str(path))
        ratio = img.imageHeight / max(img.imageWidth, 1)
        img.drawWidth = width
        img.drawHeight = min(3.4 * inch, width * ratio)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Paragraph(caption, st["caption"]))
    except Exception:
        pass


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.65 * inch, 0.42 * inch, "NUMNUM — Who Is There? · Liquid Glass 3D ML Studio Documentation")
    canvas.drawRightString(A4[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_full_report_pdf(
    p1_charts_dir: Path,
    p2_charts_dir: Path,
    latest_prediction: dict[str, str] | None = None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.68 * inch,
        title="NUMNUM — Full Project Documentation Report",
        author="Nader Sherif, Ahmed Badr, Hamza Sayed",
    )
    st = _styles()
    story: list[Any] = []
    today = datetime.now().strftime("%B %d, %Y")

    # ---------------- COVER PAGE ----------------
    story.append(Spacer(1, 1.35 * inch))
    story.append(Paragraph("FUTURE UNIVERSITY IN EGYPT · FACULTY OF COMPUTERS &amp; INFORMATION TECHNOLOGY", st["cover_kicker"]))
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("NUMNUM<br/>WHO IS THERE?", st["cover_title"]))
    story.append(Paragraph(
        "Complete Machine Learning &amp; Interactive 3D Liquid Glass Studio<br/>"
        "Phase 1 Supervised Classification · Phase 2 Unsupervised Clustering · Bonus Studio",
        st["cover_sub"],
    ))
    story.append(Spacer(1, 0.4 * inch))

    cover_meta = [
        ["Field", "Details"],
        ["Version", "v2.0 — Forged 3D / Liquid Glass Master Edition"],
        ["Generated Date", today],
        ["Dataset", "MNIST Handwritten Digits (70,000 grayscale 28×28 images)"],
        ["Team Members", "Nader Sherif (20231538) · Ahmed Badr (20235622) · Hamza Sayed (20232888)"],
        ["Course Supervision", "Dr. Hanaa Mobarez · TA. Salma · TA. Norhan"],
        ["Live Deployment", "https://nadersherif343434.github.io/numnum-whoisthere/"],
    ]
    story.append(_styled_table(cover_meta, [1.85 * inch, 5.1 * inch]))
    story.append(Spacer(1, 0.85 * inch))

    banner = Table(
        [[Paragraph(
            "<b>Key Outcomes:</b>  KNN Test Accuracy <b>97.60%</b> (CV 97.84%)  ·  "
            "10-Model Voting Ensemble  ·  K-Means K=8 (Silhouette 0.1054)  ·  "
            "Ward Linkage K=15 (Cutoff 61.16)  ·  7-vs-1 Preprocessing Fix Verified",
            ParagraphStyle("Banner", fontName="Helvetica", fontSize=9.2, leading=14, textColor=OBSIDIAN, alignment=TA_CENTER),
        )]],
        colWidths=[6.95 * inch],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), GOLD_LIGHT),
        ("BOX", (0, 0), (-1, -1), 1.0, GOLD),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(banner)
    story.append(PageBreak())

    # ---------------- 1. EXECUTIVE SUMMARY ----------------
    story.append(Paragraph("1. Executive Summary &amp; Project Overview", st["h1"]))
    story.append(Paragraph(
        "<b>NumNum — Who Is There?</b> is an end-to-end Machine Learning system exploring both supervised and "
        "unsupervised learning on the classic <b>MNIST Handwritten Digits</b> benchmark (60,000 training images "
        "and 10,000 held-out test images, each encoded as 784 pixel features).", st["body"]
    ))
    story.append(Paragraph(
        "Rather than leaving trained models inside static notebooks, the team delivered two complete interactive "
        "interfaces powered by pre-exported <code>.joblib</code> bundles with <b>zero retraining at runtime</b>: "
        "(1) a Bonus <b>Streamlit GUI</b> for classroom CSV/Slider evaluation, and (2) an editorial "
        "<b>Forged 3D × iPhone Liquid Glass Web Studio</b> deployed live on GitHub Pages and runnable locally with FastAPI.",
        st["body"],
    ))
    story.append(Paragraph("Core Capabilities", st["h2"]))
    for b in [
        "<b>Phase 1 (Supervised Classification):</b> Five tuned classifiers (KNN, Random Forest, Logistic Regression, Decision Tree, Naive Bayes) evaluated with 5-fold cross-validation plus a 10-model Hard &amp; Soft Voting ensemble.",
        "<b>Phase 2 (Unsupervised Clustering):</b> Strict target/class column exclusion, VarianceThreshold pruning (121 constant border pixels removed), MinMaxScaler, and PCA(30) retaining 73.10% variance across 5,000 unlabeled records.",
        "<b>Real-Time 3D WebGL &amp; Liquid Glass UI:</b> Interactive Three.js sculpted metallic centerpiece, 6 switchable themes, extended multi-stage SVG preloader, draggable crystal orbs, and 18 full-screen explorable charts.",
        "<b>Enhanced Multi-Format Inputs &amp; 7-vs-1 Fix:</b> Bezier drawing pad, PNG/JPG/WebP/BMP/SVG upload, Ctrl+V paste, PCA sliders, batch CSV upload, aspect-ratio-preserving centroid preprocessing, Model Vision 28×28 preview, and Top-3 confidence bars.",
    ]:
        story.append(Paragraph(f"• {b}", st["bullet"]))

    # ---------------- 2. SYSTEM ARCHITECTURE & TECH STACK ----------------
    story.append(Paragraph("2. System Architecture &amp; Tech Stack", st["h1"]))
    arch_rows = [
        ["Layer", "Technologies", "Role"],
        ["3D / WebGL Layer", "Three.js r160 (MeshPhysicalMaterial, TorusKnot)", "Interactive sculpted metallic centerpiece, orbiting rings &amp; dust"],
        ["Frontend Motion", "GSAP 3 + ScrollTrigger, Lenis, Canvas 2D", "Smooth scroll, pinned gallery, 60fps living mesh &amp; spring physics"],
        ["UI Design System", "Modern HTML5 / CSS3 ES Modules, Lucide Icons", "iPhone Liquid Glass surfaces, 6 luxury themes &amp; 18-graph Lightbox"],
        ["Backend API", "Python 3.14, FastAPI, Uvicorn, Pydantic", "Serves live .joblib inference, preprocessing, CSV batch &amp; PDF reports"],
        ["ML Pipeline", "Scikit-learn, NumPy, SciPy, Pillow, Pandas", "PCA, KNN, RF, K-Means, Agglomerative Ward &amp; nearest neighbors"],
        ["Reporting &amp; Bonus", "ReportLab 5.1, Streamlit, Joblib", "Auto-generated PDF reports &amp; standalone classroom Streamlit GUI"],
        ["Static Deployment", "GitHub Pages (docs/ bundle)", "Zero-backend live hosting with pre-exported real ML predictions"],
    ]
    story.append(_styled_table(arch_rows, [1.55 * inch, 2.55 * inch, 2.85 * inch]))

    # ---------------- 3. UI/UX & INTERACTIVE 3D DESIGN ----------------
    story.append(Paragraph("3. UI/UX &amp; Interactive 3D Design", st["h1"]))
    story.append(Paragraph(
        "The interface blends high-impact editorial typography (<b>Syne</b> display headlines paired with <b>Inter</b> "
        "and <b>JetBrains Mono</b> metadata) with authentic <b>Liquid Glass</b> refraction (backdrop blur, specular "
        "gradient borders, cursor-reactive radial sheen) and a Forged-inspired real-time <b>Three.js WebGL</b> centerpiece.",
        st["body"],
    ))
    themes_rows = [
        ["Theme ID", "Display Name", "Palette &amp; 3D Lighting Character"],
        ["lando-neon", "Lando Neon", "Obsidian charcoal (#0E0F11) with acid-lime (#D2FF00) rim glow"],
        ["ios-frost", "iOS Frost", "Pearl frosted light glass with cobalt blue (#0066FF) &amp; prism highlights"],
        ["midnight-aurora", "Midnight Aurora", "Deep navy (#050A18) with cyan (#00F0FF) &amp; violet aurora lighting"],
        ["solar-papaya", "Solar Papaya", "Carbon dark (#110C09) with motorsport orange (#FF6B00) &amp; amber sheen"],
        ["black-silver", "Obsidian &amp; Silver", "Deep obsidian (#050507) with brushed liquid silver (#E2E8F0) &amp; platinum glass"],
        ["black-gold", "Obsidian &amp; Gold", "Matte forged black (#060605) with forged gold (#D4AF37) &amp; champagne glow"],
    ]
    story.append(_styled_table(themes_rows, [1.45 * inch, 1.55 * inch, 3.95 * inch]))
    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph(
        "All six themes synchronize smoothly across CSS variables, the 2D living mesh canvas, and the Three.js "
        "3D material tint, clearcoat reflections, and rim lights, with selections persisted in <code>localStorage</code>. "
        "WebGL rendering pauses automatically when the tab is hidden or while the user actively draws on the canvas to maintain zero input lag.",
        st["body"],
    ))

    # ---------------- 4. MULTI-FORMAT INPUT PIPELINE ----------------
    story.append(Paragraph("4. Multi-Format Input Pipeline", st["h1"]))
    input_rows = [
        ["Input Method", "Supported Formats", "How It Enters Inference"],
        ["Interactive Canvas", "Mouse / Touch Bezier strokes", "Quadratic curves, brush slider (12–34px), Undo &amp; Clear"],
        ["Image Upload / Drop", "PNG, JPG, JPEG, WebP, BMP", "Auto-detects border luminance &amp; inverts polarity if light background"],
        ["Vector SVG Upload", "SVG (transparent or solid)", "Parsed into Image &amp; rasterized onto contrasting offscreen canvas"],
        ["Clipboard Paste", "Ctrl+V / Cmd+V images", "Captures pasted screenshot/image &amp; runs unified preprocessing"],
        ["PCA Feature Sliders", "16 principal components", "Reconstructs live 28×28 digit via fitted slider_pca inverse_transform"],
        ["Batch CSV Upload", "784 numeric pixel columns", "Auto-drops label/target/class columns; classifies &amp; clusters batch"],
    ]
    story.append(_styled_table(input_rows, [1.65 * inch, 2.0 * inch, 3.3 * inch]))

    story.append(PageBreak())

    # ---------------- 5. ML MODEL & 7-VS-1 PREPROCESSING FIX ----------------
    story.append(Paragraph("5. Machine Learning Model &amp; 7-vs-1 Preprocessing Fix", st["h1"]))
    story.append(Paragraph(
        "Handwritten <b>7</b>s drawn on high-resolution canvases can occasionally be misclassified as <b>1</b>s when "
        "aggressive nearest-neighbor downsampling erases the thin top horizontal bar, or when aspect-ratio distortion "
        "compresses the digit horizontally. The upgraded preprocessing pipeline eliminates both failure modes:",
        st["body"],
    ))
    for step in [
        "<b>1. Auto-Polarity &amp; Contrast Detection:</b> Transparent canvases read stroke alpha directly; opaque images inspect perimeter luminance and invert automatically when ink is dark on a light background.",
        "<b>2. Tight Bounding-Box Crop:</b> Crops tightly around active ink pixels (&gt; 0.06 threshold) with minimal padding.",
        "<b>3. Thin-Stroke Preservation (Grey Dilation):</b> Applies subtle morphological dilation (<code>ndimage.grey_dilation</code>) proportional to bounding-box size so thin horizontal bars on <b>7</b>s remain solid during downsampling.",
        "<b>4. Aspect-Ratio-Preserving Resize (20×20):</b> Resizes the longest dimension to 20px using smooth <code>BILINEAR</code> resampling without stretching the aspect ratio.",
        "<b>5. MNIST Center-of-Mass Alignment (28×28):</b> Places the digit inside a 28×28 frame and shifts it by <code>ndimage.center_of_mass</code> to (13.5, 13.5), followed by gentle Gaussian anti-aliasing (sigma=0.35) and 99th-percentile normalization.",
        "<b>6. Model Vision Debug Preview:</b> Users can toggle the exact 28×28 preprocessed tensor right inside the Playground alongside animated Top-3 confidence bars to inspect what the model sees.",
    ]:
        story.append(Paragraph(step, st["bullet"]))

    # ---------------- 6. PERFORMANCE METRICS & EVALUATION ----------------
    story.append(Paragraph("6. Performance Metrics &amp; Evaluation", st["h1"]))
    metrics_rows = [
        ["Phase", "Algorithm", "CV / Silhouette", "Test / Clusters", "Notes"],
        ["Phase 1", "KNN (PCA 50, Distance)", "97.84% CV", "97.60% Test", "Best Classifier (selected)"],
        ["Phase 1", "Random Forest (150 trees)", "96.82% CV", "96.99% Test", "Strong non-linear ensemble"],
        ["Phase 1", "Logistic Regression", "91.97% CV", "92.63% Test", "Multinomial linear baseline"],
        ["Phase 1", "Decision Tree (Gini)", "87.26% CV", "87.94% Test", "Interpretable depth sweep"],
        ["Phase 1", "Gaussian Naive Bayes", "86.98% CV", "87.75% Test", "PCA(50) probabilistic baseline"],
        ["Phase 2", "K-Means Clustering", "Sil 0.1054", "K = 8", "Winner · Inertia 132,598.7 · 1.95x balance"],
        ["Phase 2", "Agglomerative (Ward)", "Sil 0.0776", "K = 15", "Cutoff 61.16 · Max share 10.3%"],
        ["Phase 2", "Agglomerative (Single)", "Sil 0.2116*", "K = 2", "Rejected · 100.0% mega-cluster outlier trap"],
    ]
    story.append(_styled_table(metrics_rows, [0.75 * inch, 1.85 * inch, 1.05 * inch, 1.05 * inch, 2.25 * inch]))

    if latest_prediction and latest_prediction.get("pred"):
        story.append(Paragraph("Latest Session Prediction Snapshot", st["h2"]))
        lp_rows = [
            ["Metric", "Value"],
            ["Predicted Digit", str(latest_prediction.get("pred", "—"))],
            ["Confidence", str(latest_prediction.get("conf", "—"))],
            ["Clustering Algorithm", str(latest_prediction.get("algo", "—"))],
            ["Assigned Cluster", str(latest_prediction.get("cluster", "—"))],
        ]
        story.append(_styled_table(lp_rows, [2.2 * inch, 4.75 * inch]))

    story.append(Spacer(1, 0.18 * inch))
    _add_chart(story, p1_charts_dir / "model_accuracy.png", "Figure 1 — Phase 1: 5-Fold CV vs Test Accuracy Across Core Classifiers", st)
    _add_chart(story, p2_charts_dir / "kmeans_elbow_silhouette.png", "Figure 2 — Phase 2: K-Means Elbow (Inertia) & Silhouette Analysis Selecting K = 8", st)
    story.append(PageBreak())
    _add_chart(story, p2_charts_dir / "agglom_dendrogram.png", "Figure 3 — Phase 2: Agglomerative Ward Linkage Dendrogram (Cutoff = 61.16, K = 15)", st)
    _add_chart(story, p2_charts_dir / "comparison_overview.png", "Figure 4 — Phase 2: K-Means vs Agglomerative Comparison Overview", st)

    # ---------------- 7. INSTALLATION & FIRST-RUN SETUP ----------------
    story.append(Paragraph("7. Installation, First-Run Setup &amp; Usage Guide", st["h1"]))
    story.append(Paragraph(
        "The optimized submission ZIP intentionally excludes raw datasets and heavy pre-trained model weights so it "
        "stays compact (&lt; 50 MB). On first run, the project scripts automatically download MNIST and rebuild "
        "every <code>.joblib</code> bundle cleanly.", st["body"]
    ))
    setup_code = (
        "# 1. Install dependencies\n"
        "pip install -r numnum_whoisthere_Phase2/requirements.txt fastapi uvicorn python-multipart reportlab\n\n"
        "# 2. First-run only: download MNIST, train models, generate charts & .joblib bundles\n"
        "python numnum_whoisthere_Phase2/study.py\n"
        "python numnum_whoisthere_Phase2/phase2_clustering.py\n\n"
        "# 3. Launch the Forged 3D Liquid Glass Studio (http://127.0.0.1:8090)\n"
        "python liquid_glass_studio/server.py\n\n"
        "# 4. Optional: Launch the Bonus Part 1 Streamlit GUI\n"
        "streamlit run numnum_whoisthere_Phase2/streamlit_app.py"
    )
    story.append(Paragraph(setup_code.replace("\n", "<br/>"), st["code"]))

    story.append(Paragraph("Troubleshooting Notes", st["h2"]))
    for tip in [
        "<b>Missing .joblib bundles:</b> Run <code>study.py</code> then <code>phase2_clustering.py</code> once inside <code>numnum_whoisthere_Phase2/</code> to regenerate them automatically.",
        "<b>Static Demo Without Python:</b> Open the live GitHub Pages deployment at <code>https://nadersherif343434.github.io/numnum-whoisthere/</code> for zero-install exploration.",
        "<b>Best Drawing Accuracy:</b> Sketch centered digits using the default brush size (20–24px) and open the <b>Model Vision (28×28 Input)</b> toggle to inspect the exact tensor fed to KNN.",
    ]:
        story.append(Paragraph(f"• {tip}", st["bullet"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
