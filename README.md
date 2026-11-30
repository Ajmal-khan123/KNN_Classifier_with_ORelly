# KNN_Classifier_with_ORelly
This is the model of KNN_clf with 86 % accuracy 
# Supervised Machine Learning: k-Nearest Neighbors (k-NN)

An exploratory Jupyter Notebook demonstrating core concepts of **k-Nearest Neighbors (k-NN)** classification and regression using `scikit-learn` and `mglearn`.

## 📌 Overview

This project walks through synthetic dataset visualization, model training, decision boundary analysis, and hyperparameter tuning on real-world medical data.

### Key Implementations
1. **Synthetic Datasets (`forge` & `wave`)**
   - Generated and visualized 2D classification data (`make_forge`) and regression data (`make_wave`).
   - Built a `KNeighborsClassifier` (`n_neighbors=3`) achieving **83.33% accuracy** on the test split.
   - Compared decision boundaries across `n_neighbors = [1, 3, 9]` to observe the effect of model complexity.

2. **Breast Cancer Wisconsin Diagnostic Dataset**
   - Explored dataset structure (`569` samples, `30` numeric features, `2` classes: malignant vs. benign).
   - Applied `train_test_split` with `stratify=cancer.target` and `random_state=66` to maintain class distribution and reproducibility.
   - Evaluated training vs. testing accuracy across `n_neighbors` ranging from `1` to `10` to identify optimal generalization.

## 🛠️ Tech Stack
- **Python 3**
- **Scikit-Learn** (`KNeighborsClassifier`, `train_test_split`, `load_breast_cancer`)
- **mglearn** (Dataset generation & 2D decision boundary plotting)
- **NumPy & Pandas**
- **Matplotlib & Seaborn**

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   ```
2. Install required dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn mglearn
   ```
3. Launch Jupyter Notebook and open `SuperVised-checkpoint_0fnMf8.ipynb`:
   ```bash
   jupyter notebook
   ```
