"""Plain-language explanation of every algorithm, shown by the "i" buttons."""

ALGORITHM_INFO = {
    "Logistic Regression": {
        "steps": [
            "The 28 by 28 drawing is converted into 784 pixel numbers.",
            "During training, the model learns one weight for every pixel and digit combination.",
            "For a new drawing, it combines those weights into ten numerical scores.",
            "The softmax-style probabilities turn the scores into values that add to 100 percent.",
            "The digit with the largest probability becomes the prediction.",
        ],
        "example": "Imagine three pixels in the upper loop of an 8. During training, dark values in those pixels repeatedly appear with label 8. The model learns positive weights for that evidence and negative weights for competing digits.",
        "info": "Logistic regression is a supervised linear classifier. Despite its name, it is used for classification rather than predicting a continuous number.",
        "strength": "It is fast, stable, and gives probabilities that are easy to compare.",
        "limits": "A straight-line score can miss highly curved or unusually drawn shapes unless the useful features are already easy to separate.",
    },
    "KNN": {
        "steps": [
            "PCA compresses the 784 pixels of the drawing into 50 numbers.",
            "The model compares those numbers with the training drawings it has stored.",
            "A distance value measures how different two drawings are.",
            "It finds the [K] nearest training examples (K was chosen by cross-validation).",
            "Closer neighbors receive more voting power, and the winning digit is returned.",
        ],
        "example": "If the two nearest examples are 4 and a third, farther one is 9, weighted KNN gives 4 a much larger share of the vote.",
        "info": "KNN, or K-nearest neighbors, learns by keeping examples instead of building a compact formula. It makes a decision only when a new drawing arrives.",
        "strength": "It is intuitive and can recognize shapes that resemble known training examples.",
        "limits": "It becomes slower and memory-heavy for large datasets, and unrelated differences such as position or stroke thickness can affect distance.",
    },
    "SVM (RBF)": {
        "steps": [
            "PCA compresses 784 pixels into the 50 directions that preserve the most useful variation.",
            "The RBF kernel compares pairs of drawings in a higher-dimensional feature space.",
            "The model learns support vectors, the training examples that lie closest to difficult boundaries.",
            "It constructs curved boundaries that separate pairs or groups of digits.",
            "Calibration converts the distance-based decision scores into useful probabilities.",
        ],
        "example": "A wide 0 and a narrow 6 may overlap in basic pixel position. A curved RBF boundary can distinguish them while still allowing slightly imperfect drawings.",
        "info": "The radial basis function SVM looks for flexible boundaries rather than one straight dividing line.",
        "strength": "It can capture complex nonlinear shapes and often performs very well on smaller, carefully prepared datasets.",
        "limits": "Training is expensive, difficult boundaries can be sensitive to parameters, and the model is harder to interpret than a tree.",
    },
    "Decision Tree": {
        "steps": [
            "The training algorithm examines possible pixel thresholds.",
            "It chooses a threshold that best separates the remaining digit groups.",
            "It repeats this process for each branch.",
            "A new drawing follows the matching yes-or-no branches.",
            "The leaf containing the most likely digit supplies the answer.",
        ],
        "example": "A first question might ask whether the rightmost pixels are dark. A later question might check whether the center is empty, helping distinguish 1, 4, and 7.",
        "info": "A decision tree represents learning as a sequence of simple questions. There is no need to multiply every pixel by a learned weight.",
        "strength": "The structure is easy to follow and can handle nonlinear patterns.",
        "limits": "One tree can overfit small visual details and become unstable when the training data changes slightly.",
    },
    "Random Forest": {
        "steps": [
            "For each of its [TREES] trees, the model draws a random sample of the training images, with repeats.",
            "While a tree grows, every split may only choose among a new random handful of pixels.",
            "A different drawing follows a different path through every tree.",
            "Each tree reports a digit and a confidence.",
            "The forest averages the probability estimates and selects the strongest digit.",
        ],
        "example": "If 110 trees favor 3 but 40 prefer 5, the average probability for 3 can still win even if a few trees strongly prefer 5.",
        "info": "A random forest is an ensemble of decision trees. Randomness reduces the chance that every tree repeats the same mistake.",
        "strength": "It is usually more accurate and stable than a single decision tree.",
        "limits": "It uses much more memory and computation, and its final decision is harder to explain than one tree.",
    },
    "Neural Net (MLP)": {
        "steps": [
            "784 pixel values enter the network as input neurons.",
            "A hidden layer of 128 neurons combines these values into learned visual features.",
            "A nonlinear activation lets these combinations represent curves and stroke relationships.",
            "Training adjusts every connection to reduce prediction errors.",
            "The output layer produces ten probabilities, one for each digit.",
        ],
        "example": "One hidden neuron might respond to a horizontal top stroke and another to a right-side curve. The output for 9 can combine both responses.",
        "info": "An MLP, or multilayer perceptron, is a small neural network made of connected processing units.",
        "strength": "It can learn combinations of features that a linear classifier cannot represent directly.",
        "limits": "It needs careful training and can be harder to explain. It may learn dataset shortcuts rather than general visual rules.",
    },
    "K-Means": {
        "steps": [
            "PCA reduces every training image to 40 features.",
            "K-Means places 64 temporary centers in that feature space.",
            "Each image is assigned to its nearest center.",
            "The centers move toward the average position of their assigned images.",
            "After training, every cluster is named with the labeled digit found most often inside it.",
        ],
        "example": "Many round drawings gather in one cluster. If 92 percent of that cluster is labeled 0, drawings assigned to the cluster become votes for 0.",
        "info": "K-Means discovers structure in pixels alone. Digit labels are used only after clusters have formed.",
        "strength": "It is fast and creates compact groups that are easy to visualize.",
        "limits": "It assumes roughly circular clusters and its groups may mix several similar-looking digits.",
    },
    "Gaussian Mixture": {
        "steps": [
            "PCA first represents every drawing using 40 compact features.",
            "A Gaussian mixture defines 32 soft probability distributions.",
            "For each image, the model calculates a probability of belonging to every distribution.",
            "Training adjusts both the position and spread of each distribution.",
            "The distribution probabilities are combined with the dominant digit learned for each cluster.",
        ],
        "example": "A drawing could receive 70 percent responsibility from a cluster dominated by 8 and 30 percent from a 9 cluster. The model therefore keeps uncertainty instead of choosing one hard cluster.",
        "info": "A Gaussian mixture uses ellipsoid-shaped probability regions with soft membership.",
        "strength": "It represents ambiguity and clusters that overlap or have different sizes.",
        "limits": "It can be sensitive to initialization and may produce unstable components for high-dimensional MNIST data.",
    },
    "Agglomerative (Ward)": {
        "steps": [
            "PCA represents a sample of 4,000 training drawings.",
            "Every drawing begins in its own cluster.",
            "Ward's method repeatedly merges the pair whose merge adds the least within-cluster variation.",
            "The process continues until 40 groups remain.",
            "Cluster centroids are used to assign a new drawing and are named by their dominant digit.",
        ],
        "example": "Several tiny groups of slightly tilted 1 drawings may merge. Together they form a larger cluster named 1.",
        "info": "Agglomerative clustering is hierarchical: it builds groups from small pieces upward.",
        "strength": "It builds a tree of merges that can reveal nested structure, and it needs no random starting centers.",
        "limits": "Ward merging favors compact, round groups. The computation is also large, so this app uses a training subset and cluster centroids for later predictions.",
    },
    "Hard voting (all)": {
        "steps": [
            "Run every selected model, including supervised and unsupervised models.",
            "Record the single digit predicted by each model.",
            "Count how many models chose every digit.",
            "The digit with the largest number of votes wins.",
            "If several digits tie, average confidence is used to break the tie.",
        ],
        "example": "If six models say 2, four say 7, and one says 1, the hard vote is 2 regardless of how confident each model was.",
        "info": "Hard voting gives every model one vote. It is often easy to understand but ignores differences in confidence.",
        "strength": "A clear majority can reduce isolated model mistakes.",
        "limits": "A very confident wrong model has the same vote as a weak uncertain model.",
    },
    "Soft voting (all)": {
        "steps": [
            "Collect the probability distribution from every model.",
            "Align probabilities so every model represents the same ten digits.",
            "Average the probabilities for each digit.",
            "Compare the ten averages.",
            "The digit with the highest average probability wins.",
        ],
        "example": "Two models may give 3 about 60 percent and 90 percent, while three give 8 about 70 percent. The average decides the result.",
        "info": "Soft voting combines confidence rather than only final answers. It uses every model's calibration in the total.",
        "strength": "It can favor a consistently strong choice and can be more informative than hard voting.",
        "limits": "Poorly calibrated probabilities can cause one overconfident model to dominate the average.",
    },
    "Soft voting (supervised only)": {
        "steps": [
            "Select all currently chosen supervised models.",
            "Collect each model's probability for digits 0 through 9.",
            "Average those probabilities by digit.",
            "Ignore unsupervised model probabilities in this vote.",
            "Choose the digit with the largest supervised average.",
        ],
        "example": "The tree and neural network may strongly support 5 while a linear model supports 3. Their average can reveal which choice is most consistent.",
        "info": "This ensemble combines supervised learners that were trained directly with digit labels.",
        "strength": "It compares only models that learned labeled examples in similar ways.",
        "limits": "It shares the same supervised training biases and may repeat a common training mistake.",
    },
    "Soft voting (unsupervised only)": {
        "steps": [
            "Select the three unsupervised cluster models.",
            "Collect each cluster model's probability distribution.",
            "Average the probabilities for every digit.",
            "Ignore supervised models in this vote.",
            "Return the digit with the largest average.",
        ],
        "example": "Two clusters might strongly support 6 while a Gaussian mixture gives a softer vote to 0. The average shows how the unsupervised evidence combines.",
        "info": "This vote uses models that discover pixel groups before labels are assigned to clusters.",
        "strength": "It can reveal agreement based on visual structure rather than direct label learning.",
        "limits": "Cluster names can be misleading when several digits share a visually similar cluster.",
    },
}

_NB_COMMON = {
    "strength": "It trains in moments and needs very little memory.",
    "limits": "It assumes its features are independent given the digit. Neighboring pixels are strongly linked, so its probabilities are often overconfident.",
    "info": "Naive Bayes applies Bayes' rule: the chance of each digit given what is seen, treating every feature as independent evidence.",
}


def _nb(first, second, example):
    return {
        "steps": [
            first,
            second,
            "It also records how common each digit is.",
            "For a new drawing it multiplies the digit's frequency by the likelihood of every feature (added as logarithms).",
            "The digit with the largest result wins, and the results are scaled to add to 100 percent.",
        ],
        "example": example,
        **_NB_COMMON,
    }


# The variant used is chosen by cross-validation, so each one has its own wording.
NAIVE_BAYES_INFO = {
    "Gaussian NB": _nb(
        "The drawing is read as pixel values.",
        "For every digit the model learns the mean and spread of every pixel.",
        "If a center pixel is usually dark in 1 but light in 0, a dark center is evidence for 1."),
    "Multinomial NB": _nb(
        "Pixel intensities are treated as amounts of ink.",
        "For every digit the model learns where its ink tends to fall.",
        "If much of the ink of a 7 falls along the top row, ink there raises the score of 7."),
    "Bernoulli NB": _nb(
        "Every pixel is turned into ink or no ink.",
        "For every digit the model learns how often each pixel is inked.",
        "If a center pixel is inked in most 1s but few 0s, an inked center is evidence for 1."),
    "PCA + Gaussian NB": _nb(
        "PCA compresses the 784 pixels into 50 numbers that are not correlated with each other.",
        "For every digit the model learns the mean and spread of each of those numbers.",
        "If one component is usually high for 0 and low for 1, a high value is evidence for 0."),
}
