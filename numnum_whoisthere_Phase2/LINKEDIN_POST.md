# LinkedIn Project Post (Ready to Publish — Draft File Only)

> **Instructions:** Copy the post below into LinkedIn, tag the faculty and your teammates' LinkedIn profiles, and attach the screenshots from `screenshots/` (or your own captures of `streamlit_app.py` showing Phase 1 Classification outputs + Phase 2 Clustering outputs & 5 nearest training records).

---

🚀 **NumNum ... Who is there? — End-to-End Machine Learning Project (Supervised Classification, Unsupervised Clustering & Interactive Streamlit Studio)** 🔢✨

I’m excited to share our Machine Learning course project at **Future University in Egypt (Faculty of Computers and Information Technology)**, where our team built a complete two-phase Machine Learning pipeline and interactive web application on the **MNIST Handwritten Digits** dataset!

📌 **1. Project Introduction & Objective**
Our goal was to explore both sides of Machine Learning on real image data:
- **Phase 1 (Supervised Learning):** Train, tune, and compare multiple classification algorithms (plus a 10-model Hard & Soft Voting ensemble) to accurately recognize handwritten digits (0–9).
- **Phase 2 (Unsupervised Learning):** Completely **exclude the target/class column** and apply clustering algorithms purely on pixel features to discover natural stroke patterns and visual groups without labels.
- **Bonus (Interactive Deployment):** Export our best models into reusable `.joblib` bundles and build a responsive **Streamlit GUI** matching our NumNum visual identity.

📊 **2. Dataset**
We worked with the **MNIST** handwritten digits dataset (70,000 grayscale 28×28 images = 784 pixel features per image; 60,000 training + 10,000 test). For Phase 2 clustering, all labels were strictly removed, 121 constant border pixels were dropped via `VarianceThreshold`, active pixels were scaled with `MinMaxScaler`, and `PCA(30)` retained **73.10%** of variance across 5,000 unlabeled records.

🎯 **3. Phase 1 — Supervised Classification Results**
We implemented and tuned 5 core classifiers using 5-fold cross-validation (each modularized in its own `.py` file under `algorithms/`):
- **KNN (PCA + Distance-Weighted):** **97.84% CV / 97.60% Test Accuracy** 🏆 *(Best Model)*
- **Random Forest:** **96.82% CV / 96.99% Test Accuracy**
- **Logistic Regression:** **91.97% CV / 92.63% Test Accuracy**
- **Decision Tree:** **87.26% CV / 87.94% Test Accuracy**
- **Naive Bayes (PCA + Gaussian NB):** **86.98% CV / 87.75% Test Accuracy**
We also evaluated SMOTE class balancing and built a 10-model Hard/Soft Voting system.

🔍 **4. Phase 2 — Unsupervised Clustering Findings (Features Only)**
- **K-Means Clustering:** Tested $K = 2 \dots 15$ using the **Elbow Method (inertia)** and **Silhouette Score**. Selected **$K = 8$** (Inertia = **132,598.7**, Silhouette Score = **0.1054**, cluster sizes 397–773, balance ratio **1.95x**). Even without labels, the 28×28 cluster centroids recovered crisp digit archetypes!
- **Agglomerative Clustering:** Evaluated all four linkage methods (**Ward, Complete, Average, Single**) with dendrogram and cutoff analysis. Notably, Single linkage ($K=2$) reached a misleadingly high raw Silhouette (**0.2116**) by collapsing **100.0%** of records into one mega-cluster plus a single outlier! Evaluating the dendrogram and cluster balance led us to select **Ward linkage** at distance cutoff **61.16** ($K = 15$, Silhouette = **0.0776**, largest cluster **10.3%**, balance ratio **2.50x**).
- **Winner:** **K-Means ($K=8$)** produced tighter, better-balanced, higher-Silhouette clusters and supports direct out-of-sample `predict()`.

💻 **5. Interactive Streamlit GUI Demonstration**
Our Streamlit application (`streamlit_app.py`) loads our two exported `.joblib` models (`best_classifier.joblib` and `best_clustering.joblib`) with **zero retraining** and supports both **CSV Uploads** and **Interactive Feature Sliders** for:
- **Phase 1 Classification:** Predicted digit, 10-class probability distribution chart, and our full 10-model Hard & Soft Voting cards.
- **Phase 2 Clustering:** Cluster assignment (`model.predict()` for K-Means; nearest scaled training centroid for Agglomerative), cluster distribution, 2D PCA projection, centroid prototype, and the **5 nearest training records** from the assigned cluster with Euclidean distances.

*(Attach screenshots from `screenshots/` showing: 1) Phase 1 Classification with predicted digit, probabilities & votes; 2) Phase 2 Clustering with assigned cluster, 5 nearest training records, distribution & 2D PCA map.)*

💡 **6. What We Learned**
- Why **strict target exclusion** and proper **scaling + PCA** are essential for meaningful distance-based clustering on high-dimensional image data.
- Why **Silhouette Score alone can be misleading** in hierarchical clustering (Single/Average linkage outlier traps) and how dendrograms + cluster size distributions prevent degenerate choices.
- How to serialize complete preprocessing + model + training-reference pipelines into `.joblib` bundles and deploy them cleanly in an interactive **Streamlit** application.

🙏 Special thanks to our course instructors for their guidance and feedback throughout both phases:
**@Dr. Hanaa Mobarez** | **@TA. Salma** | **@TA. Norhan**

👥 **Team Members:**
- **Nader Sherif** *(tag LinkedIn)*
- **Ahmed Badr** *(tag LinkedIn)*
- **Hamza Sayed** *(tag LinkedIn)*

#MachineLearning #DataScience #FutureUniversityInEgypt #UnsupervisedLearning #Clustering #KMeans #AgglomerativeClustering #MNIST #Streamlit #Python #ScikitLearn #AI
