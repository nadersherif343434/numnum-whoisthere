# NumNum ... Who is there? (Phase 1 + Phase 2 + Bonus)

Handwritten digit recognition & unsupervised clustering on **MNIST**:
- **Phase 1 (Supervised Classification):** 5 tuned classifiers + extra models + 10-model Hard/Soft Voting system.
- **Phase 2 (Unsupervised Clustering — Features Only):** Strict target-excluded data preparation, K-Means (Elbow & Silhouette), Agglomerative Clustering (Ward, Complete, Average, Single linkages + Dendrogram & cutoff analysis), side-by-side comparison, and ReportLab `documentation.pdf`.
- **Bonus Part 1 (Streamlit GUI):** Pre-exported `.joblib` bundles (`artifacts/best_classifier.joblib` & `artifacts/best_clustering.joblib`) loaded without retraining in `streamlit_app.py`, keeping Phase 1's NumNum UI/UX (10 color palettes, Light/Dark mode, 10-model Voting) plus CSV upload, feature sliders, prediction probabilities, cluster assignment, and 5-nearest training record lookup.
- **Bonus Part 2 (LinkedIn Post):** Ready-to-publish draft in `LINKEDIN_POST.md`.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run Phase 2 clustering, generate charts, export .joblib models & build documentation.pdf
python phase2_clustering.py

# 2. Launch the Bonus Streamlit GUI (Phase 1 Voting + Phase 2 Clustering)
streamlit run streamlit_app.py

# 3. Launch the Phase 1-style Gradio Drawing Studio (with Phase 2 tabs)
python app.py
```

## Project Structure

| Path | Responsibility |
|---|---|
| `algorithms/` | One dedicated `.py` file per algorithm (old Phase 1 & new Phase 2): `logistic_regression.py`, `knn.py`, `naive_bayes.py`, `decision_tree.py`, `random_forest.py`, `svm.py`, `mlp.py`, `gmm.py`, `kmeans.py`, `agglomerative.py` |
| `phase2_clustering.py` | Complete standalone Phase 2 submission script (preprocessing, K-Means, Agglomerative, evaluation, charts, `.joblib` exports, PDF report) |
| `streamlit_app.py` | Bonus Part 1 Streamlit GUI (NumNum theme, 10-model Voting, Phase 1 & Phase 2 CSV/Slider inputs, 5 nearest training records) |
| `app.py` | Combined Phase 1 + Phase 2 Gradio drawing studio |
| `config.py`, `data.py`, `models.py`, `study.py`, `insights.py`, `report.py` | Shared configuration, unsupervised/supervised data prep, model facade, study runner, dynamic insights, and ReportLab PDF generator |
| `artifacts/best_classifier.joblib` | Exported Phase 1 best classifier (`KNN`, 97.60% test accuracy) |
| `artifacts/best_clustering.joblib` | Exported Phase 2 best clustering bundle (`K-Means`, K=8 + Agglomerative Ward K=15 + scaler/PCA + original & scaled training records + labels + centroids) |
| `documentation.pdf` | Auto-generated Phase 2 Unsupervised Clustering Report |
| `LINKEDIN_POST.md` | Bonus Part 2 formatted LinkedIn post draft (not published) |
