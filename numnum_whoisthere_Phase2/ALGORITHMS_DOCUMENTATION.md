# Algorithms Documentation — NumNum ... Who is there?

**Team:** Nader Sherif (20231538), Ahmed Badr (20235622), Hamza Sayed (20232888)  
**Project:** Handwritten Digit Classification (MNIST) — Machine Learning, Fall 2026, Project Phase 1

This document explains every machine learning, preprocessing, resampling, and evaluation algorithm used in the project: its core idea, how it works step by step, how it is configured here, and its strengths and limitations.

---

## 1. Preprocessing & Feature Engineering Algorithms

### 1.1 Constant-Feature Removal (`VarianceThreshold`)
- **Idea:** Features that have the exact same value in every training image carry zero discriminative information.
- **How it works:** Computes the variance of each of the 784 pixel features on the training fold and drops any pixel with variance equal to `0` (67 border pixels on MNIST).
- **In this project:** Placed as the first step of every core model pipeline (`models.py`), refitted inside each cross-validation fold to prevent data leakage.

### 1.2 Principal Component Analysis (`PCA`)
- **Idea:** Compress high-dimensional correlated pixel data (784 pixels) into a smaller set of uncorrelated directions (principal components) that capture the most variance.
- **How it works:**
  1. Centers each pixel feature by subtracting its training mean.
  2. Finds orthogonal unit vectors (eigenvectors of the covariance matrix) ordered by the amount of variance they explain.
  3. Projects each image onto the top $d$ components.
- **In this project:**
  - `PCA(50)` is used before **KNN**, **PCA + Gaussian NB**, and **SVM (RBF)** (50 components retain ~82.5% of pixel variance while removing noise and speeding up distance calculations).
  - `PCA(40)` is used inside the three unsupervised clustering models.
  - `PCA(2)` is used in `study.py` to project digits onto a 2D map for visualization in the app.

---

## 2. Core Supervised Classification Models

These five models are tuned, cross-validated (5-fold), and evaluated on the full 60,000-image training set and 10,000-image test set.

### 2.1 Logistic Regression (Multinomial / Softmax)
- **Core Idea:** A linear classifier that learns a weight for every pixel–digit pair and converts the resulting linear scores into class probabilities.
- **How it works:**
  1. For each digit class $c \in \{0, \dots, 9\}$, computes a linear score $z_c = \mathbf{w}_c^\top \mathbf{x} + b_c$.
  2. Applies the **softmax** function to turn the 10 scores into probabilities summing to 1:
     $$P(y = c \mid \mathbf{x}) = \frac{e^{z_c}}{\sum_{j=0}^{9} e^{z_j}}$$
  3. Trains weights $\mathbf{w}_c, b_c$ by minimizing **cross-entropy (log loss)** plus an **L2 regularization penalty** ($\frac{1}{2}\|\mathbf{w}\|^2$) using the `lbfgs` quasi-Newton optimizer.
- **Configuration:** `LogisticRegression(max_iter=300)` (L2 penalty, $C=1$, converged in 231 iterations).
- **Results:** 91.97% CV accuracy, 92.63% test accuracy, 0.272 test log loss.
- **Strengths:** Fast prediction, well-calibrated probabilities, stable.
- **Limitations:** Decision boundaries are strictly linear in pixel space, so it struggles with nonlinear shape variations.

---

### 2.2 K-Nearest Neighbors (`KNN`)
- **Core Idea:** A non-parametric, instance-based ("lazy") learner that classifies a new image by looking at the $K$ most similar training images.
- **How it works:**
  1. **Training:** Stores all training images projected into 50D PCA space.
  2. **Prediction:** Computes the Euclidean distance from the query image to all stored training images.
  3. Selects the $K$ closest neighbors and lets them vote for their digit labels.
  4. With **distance weighting** (`weights="distance"`), each neighbor's vote is weighted by $1 / d$, so closer matches have more influence than farther ones.
- **Configuration:** `PCA(50)` → `KNeighborsClassifier(n_neighbors=3, weights="distance")` ($K=3$ selected from `[1, 3, 5, 7, 9, 11, 15, 21]` via 5-fold CV).
- **Results:** **97.84% CV accuracy, 97.60% test accuracy (best core model)**, 0.410 test log loss.
- **Strengths:** Naturally captures complex nonlinear digit shapes; highest accuracy among the 5 core models.
- **Limitations:** Slow prediction time (must search all training examples), high memory usage, and poorer log loss because any class absent from the $K=3$ neighbors receives probability `0`.

---

### 2.3 Naive Bayes (`PCA + Gaussian NB`)
- **Core Idea:** A probabilistic classifier based on Bayes' theorem that assumes all features are conditionally independent given the class label.
- **How it works:**
  1. Applies Bayes' rule:
     $$P(y = c \mid \mathbf{x}) \propto P(y = c) \prod_{i=1}^{d} P(x_i \mid y = c)$$
  2. **Gaussian NB** models each feature $x_i$ within class $c$ as a normal distribution $\mathcal{N}(\mu_{c,i}, \sigma_{c,i}^2)$, estimating the mean and variance from the training fold.
  3. Applying **PCA(50)** beforehand decorrelates the pixels and makes the features closer to bell-shaped, which better satisfies the Naive Bayes independence and Gaussian assumptions.
- **Variants compared (5-fold CV):**
  - `Gaussian NB` (raw pixels): 56.33%
  - `Multinomial NB` (treats pixel intensities as counts): 82.34%
  - `Bernoulli NB` (binarizes pixels at 0.5 into ink / no-ink): 83.46%
  - **`PCA + Gaussian NB`**: **86.98%** (selected)
- **Results:** 86.98% CV accuracy, 87.75% test accuracy, 0.470 test log loss.
- **Strengths:** Extremely fast to train and predict; simple probabilistic model.
- **Limitations:** Conditional independence is still an approximation for images, limiting accuracy compared to distance- or ensemble-based models.

---

### 2.4 Decision Tree
- **Core Idea:** Recursively splits the dataset using simple axis-aligned threshold questions (e.g., *"Is pixel 350 > 0.5?"*) to form a tree of decisions.
- **How it works:**
  1. At each node, evaluates candidate splits `(feature, threshold)` and chooses the one that maximizes the reduction in **Gini impurity**:
     $$G = 1 - \sum_{c=0}^{9} p_c^2$$
  2. Splits the data into left/right child nodes and repeats until reaching `max_depth` or a pure leaf.
  3. At prediction time, a new image follows the yes/no branches to a leaf; the leaf's class proportions give the predicted probabilities.
- **Configuration:** `DecisionTreeClassifier(max_depth=15, random_state=42)` (`max_depth=15` selected from `[2, 4, 6, 8, 10, 12, 15, 20, 25, None]` via 5-fold CV).
- **Results:** 87.26% CV accuracy, 87.94% test accuracy, 3.739 test log loss.
- **Strengths:** Fast prediction, interpretable rules, handles nonlinear patterns without feature scaling.
- **Limitations:** High variance and strong overfitting (98.59% train vs. 87.26% CV at depth 15); deep leaves often contain only 1–2 classes, producing overconfident `0`/`1` probabilities that cause very high log loss.

---

### 2.5 Random Forest
- **Core Idea:** An ensemble of many diverse Decision Trees trained with **bagging** (bootstrap aggregating) and **random feature subsets**, whose probability predictions are averaged.
- **How it works:**
  1. For each of the 150 trees, draws a bootstrap sample (random sample with replacement) of the training images.
  2. At every split inside each tree, restricts the search to a random subset of features ($\sqrt{d}$ pixels), decorrelating the trees.
  3. At prediction time, averages the class probability distributions of all 150 trees.
- **Configuration:** `RandomForestClassifier(n_estimators=150, max_depth=30, random_state=42)` (`max_depth=30` selected from `[5, 10, 15, 20, 25, 30, None]` via 5-fold CV).
- **Results:** 96.82% CV accuracy, 96.99% test accuracy, **0.246 test log loss (best log loss among core models)**.
- **Strengths:** Dramatically reduces single-tree overfitting (+9.56 points over Decision Tree), strong accuracy, and the best-calibrated probabilities.
- **Limitations:** Larger memory footprint and less interpretable than a single tree.

---

## 3. Extra Supervised Models (Used in the Live App)

Trained on a 20,000-image subset (`N_EXTRA`) to give the live app additional voters.

### 3.1 Support Vector Machine with RBF Kernel (`SVM (RBF)`)
- **Core Idea:** Finds maximum-margin decision boundaries in a high-dimensional implicit feature space using the Radial Basis Function (Gaussian) kernel.
- **How it works:**
  1. `PCA(50)` compresses the image.
  2. The RBF kernel $K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2)$ measures similarity nonlinearly, allowing curved boundaries defined by the most informative boundary points (**support vectors**).
  3. Wrapped in `CalibratedClassifierCV(cv=3)` (Platt scaling) to convert margin distances into calibrated class probabilities.
- **Configuration:** `PCA(50)` → `CalibratedClassifierCV(SVC(C=5, gamma="scale"), cv=3)`.
- **Test Accuracy:** 98.03% (on 20,000 training images).

### 3.2 Multilayer Perceptron (`Neural Net (MLP)`)
- **Core Idea:** A feedforward artificial neural network that learns hierarchical combinations of pixel features through a hidden layer and nonlinear activations.
- **How it works:**
  1. 784 input pixels feed into a hidden layer of 128 ReLU neurons.
  2. The hidden layer outputs feed into a 10-neuron softmax output layer.
  3. Weights are updated via backpropagation and the Adam optimizer to minimize cross-entropy loss.
- **Configuration:** `MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=42)`.
- **Test Accuracy:** 96.48% (on 20,000 training images).

---

## 4. Unsupervised Clustering Models (Used in the Live App)

Wrapped in `ClusterClassifier` (`models.py`). They **never see labels during clustering**: they group 40D PCA-projected images by visual similarity alone, and only afterward is each cluster assigned a probability distribution over digits `0–9` based on the labels of training images inside it.

### 4.1 K-Means Clustering
- **Core Idea:** Partitions data into $k=64$ clusters by minimizing within-cluster squared Euclidean distance to cluster centroids.
- **How it works:** Iteratively (1) assigns each image to its nearest centroid and (2) moves each centroid to the mean of its assigned images until convergence. At prediction time, soft cluster memberships are computed via a temperature-scaled softmax over squared distances to the 64 centroids.
- **Test Accuracy:** 86.51%.

### 4.2 Gaussian Mixture Model (`GMM`)
- **Core Idea:** Models the data as a weighted mixture of $k=32$ multivariate Gaussian distributions (a soft, probabilistic generalization of K-Means).
- **How it works:** Uses the **Expectation-Maximization (EM)** algorithm to iteratively estimate each Gaussian's mean, diagonal covariance (`covariance_type="diag"`), and mixing weight. At prediction time, `predict_proba` computes exact posterior responsibilities for each component.
- **Test Accuracy:** 75.39%.

### 4.3 Agglomerative Clustering (Ward Linkage)
- **Core Idea:** Bottom-up hierarchical clustering that starts with every image as its own cluster and repeatedly merges the pair of clusters that causes the smallest increase in total within-cluster variance (Ward's criterion).
- **How it works:** Fitted on a 4,000-image subsample (since hierarchical clustering is $O(n^2)$ in memory/time) to form 40 clusters; cluster centroids are computed from the merged groups and used for soft distance-based prediction.
- **Test Accuracy:** 82.64%.

---

## 5. Class Balancing, Validation & Ensemble Algorithms

### 5.1 Stratified 5-Fold Cross-Validation (`StratifiedKFold`)
- **Idea:** Evaluates models reliably without touching the test set while preserving exact class proportions in every fold.
- **How it works:** Shuffles the 60,000 training images (`seed=42`) and splits them into 5 equal folds, each with the same digit distribution. Every model/hyperparameter is trained 5 times (each time on 4 folds = 48,000 images, validated on the remaining 12,000), and scores are averaged.

### 5.2 SMOTE (Synthetic Minority Over-sampling Technique)
- **Idea:** Balances imbalanced classes by generating *synthetic* new examples for minority classes rather than duplicating existing ones.
- **How it works:**
  1. For a minority-class sample $\mathbf{x}$, finds its $k=5$ nearest neighbors of the same class.
  2. Picks one neighbor $\mathbf{x}_{\text{nn}}$ at random and interpolates a new point along the line segment between them:
     $$\mathbf{x}_{\text{new}} = \mathbf{x} + u \cdot (\mathbf{x}_{\text{nn}} - \mathbf{x}), \quad u \sim \text{Uniform}(0, 1)$$
  3. Repeats until every class matches the majority class count.
- **In this project:** Applied inside an `imblearn.pipeline.Pipeline` right before KNN so validation folds are never resampled. Because MNIST's imbalance is mild (ratio `1.24`, below the `1.5` threshold), SMOTE slightly reduced 5-fold accuracy (`-0.05` points), confirming that balancing is unnecessary here.

### 5.3 Ensemble Voting (Hard & Soft Voting)
- **Hard Voting:** Each selected model casts one vote for its top predicted digit; the digit with the most votes wins (ties are broken by highest average probability).
- **Soft Voting:** Averages the 10-class probability vectors across all selected models and picks the digit with the highest mean probability. Soft voting generally outperforms hard voting because confident models carry more weight than uncertain ones (97.53% supervised soft voting vs. 96.60% all-model hard voting).
