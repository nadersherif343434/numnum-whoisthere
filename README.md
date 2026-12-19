# NumNum ... Who Is There? — Liquid Glass ML Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-d2ff00?style=for-the-badge&logo=github)](https://nadersherif343434.github.io/numnum-whoisthere/)

Interactive two-phase **MNIST Handwritten Digits** Machine Learning studio built at **Future University in Egypt (Faculty of Computers and Information Technology)** — reimagined as an editorial **Liquid Glass** web experience.

## Live Deployment
- **Live Website (GitHub Pages):** https://nadersherif343434.github.io/numnum-whoisthere/
- **Repository:** https://github.com/nadersherif343434/numnum-whoisthere

## Highlights
- **Phase 1 — Supervised Classification:** 5 tuned classifiers led by **KNN (97.84% CV / 97.60% Test)** + **10-model Hard & Soft Voting** ensemble.
- **Phase 2 — Unsupervised Clustering (Features Only):** Strict target exclusion, `VarianceThreshold` (121 border pixels dropped), `MinMaxScaler`, `PCA(30)` (73.10% variance retained). **K-Means (`K=8`, Silhouette `0.1054`)** vs **Agglomerative Ward (`K=15`, cutoff `61.16`)**.
- **All 18 Graphs + Full-Screen Lightbox:** Every Phase 1 (8) and Phase 2 (10) chart opens full-screen with plain-English explanations, `Takeaway:` summaries, zoom, color toggle, arrows, and PNG download.
- **4 Switchable Liquid Glass Themes:** `Lando Neon`, `iOS Frost`, `Midnight Aurora`, and `Solar Papaya`.
- **Draggable Crystal Glass Widgets & Spring Physics:** Tossable floating orbs, Dynamic Island, macOS/iOS magnifying dock, and living ambient mesh background.
- **Bonus Part 1 (Streamlit + FastAPI):** Full `.joblib` bundles with zero retraining, CSV upload, PCA feature sliders, cluster distribution, and 5 nearest training records.

## Local Quick Start

### 1. Liquid Glass FastAPI Studio (Full Live `.joblib` Backend)
```bash
pip install -r numnum_whoisthere_Phase2/requirements.txt fastapi uvicorn python-multipart
python liquid_glass_studio/server.py
# Open http://127.0.0.1:8090
```

### 2. Streamlit Bonus GUI
```bash
streamlit run numnum_whoisthere_Phase2/streamlit_app.py
```

## Team & Supervision
- **Team:** Nader Sherif (`20231538`) · Ahmed Badr (`20235622`) · Hamza Sayed (`20232888`)
- **Supervisors:** Dr. Hanaa Mobarez · TA. Salma · TA. Norhan
