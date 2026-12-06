<div align="center">

# 💰 Adult Income Prediction with Deep Learning

### Can a neural network tell whether someone earns more than $50K a year?

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-green)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Adult-purple)

</div>

---

## 📌 About This Project

This is my first deep learning project (**PR1**). I use the **UCI Adult (Census Income) dataset** to predict whether a person earns **more than $50K per year**, using a **Multi-Layer Perceptron (MLP)** built with TensorFlow/Keras.

Instead of building just one model, I wanted to understand *why* each design choice matters. So I started with a baseline network and then ran controlled experiments, changing **one thing at a time**: activation functions, weight initializers, loss functions, Batch Normalization and optimizers.

## 🎯 Objectives

- Clean and explore a real-world tabular dataset
- Build a baseline ANN and evaluate it properly on imbalanced data
- Compare the main deep learning building blocks through experiments
- Combine the best choices into a final model and evaluate it on a held-out test set

## 📊 Dataset

| Detail | Info |
|---|---|
| Source | [UCI Machine Learning Repository: Adult](https://archive.ics.uci.edu/dataset/2/adult) |
| Original size | 48,842 rows, 15 columns |
| After removing missing values | 45,222 rows |
| Target | `income`: `<=50K` (0) or `>50K` (1) |
| Class balance | 75.2% `<=50K` and 24.8% `>50K` (imbalanced) |
| Input features after encoding | 80 |

**Preprocessing steps**

1. Stripped whitespace and converted `?` to missing values
2. Dropped rows with missing values (3,620 rows removed)
3. Dropped `fnlwgt` and `education` (`education.num` already carries the same information)
4. Stratified **80/20 train/test split** (36,177 train and 9,045 test rows)
5. One-hot encoded categorical columns
6. Applied `StandardScaler` to numeric columns, **fitted on training data only** to avoid data leakage

## 🔍 Exploratory Data Analysis

<table>
<tr>
<td><img src="plots/eda_class_balance.png" alt="Class balance"/></td>
<td><img src="plots/eda_age_by_income.png" alt="Age by income"/></td>
</tr>
<tr>
<td><img src="plots/eda_hours_by_income.png" alt="Hours per week by income"/></td>
<td><img src="plots/eda_education_by_income.png" alt="Education by income"/></td>
</tr>
</table>

<p align="center"><img src="plots/eda_correlation_heatmap.png" alt="Correlation heatmap" width="60%"/></p>

## 🧠 Baseline Model

| Setting | Value |
|---|---|
| Architecture | Input (80) → Dense 128 → Dense 64 → Dense 1 (sigmoid) |
| Hidden activation | ReLU |
| Initializer | Glorot Uniform |
| Optimizer / Loss | Adam / Binary Cross-Entropy |
| Epochs / Batch size | 50 / 64 |
| Validation split | 10% |
| Trainable parameters | 18,689 (verified by hand against Keras) |

### Baseline test results

| Metric | Score |
|---|---|
| Accuracy | **0.8432** |
| Precision (`>50K`) | 0.7229 |
| Recall (`>50K`) | 0.5959 |
| F1-score (`>50K`) | 0.6533 |
| ROC-AUC | **0.8936** |

Because only about 25% of people earn more than $50K, a model can look good on accuracy just by favoring the majority class. So I report **precision, recall and F1 for the `>50K` class** and ROC-AUC alongside accuracy.

<table>
<tr>
<td><img src="plots/baseline_training_curves.png" alt="Baseline training curves"/></td>
<td><img src="plots/baseline_confusion_matrix.png" alt="Baseline confusion matrix"/></td>
</tr>
</table>

## 🧪 Experiments

Every experiment changes **one factor** and keeps the rest fixed, with the same random seed (`42`), so the comparisons are fair.

| # | Task | What I compared |
|---|---|---|
| 1 | Data & EDA | Cleaning, class balance, four EDA plots, stratified split |
| 2 | Baseline MLP | 128 → 64 → 1 network, parameter count check, confusion matrix |
| 3 | Activation functions | ReLU, Tanh, Sigmoid, ELU, plus a dead-neuron check for ReLU and a gradient check for Sigmoid |
| 4 | Weight initializers | Glorot Uniform/Normal, He Uniform/Normal, Zeros, plus a demonstration of the symmetry problem |
| 5 | Loss functions | BCE, MSE, Weighted BCE (class weights), Focal Loss |
| 6 | Batch Normalization | With vs without, BN before vs after ReLU, learned gamma and beta |
| 7 | Optimizers | SGD, SGD + Momentum, RMSprop, Adam, plus learning-rate sensitivity |

**Final model:** 2 hidden layers (128, 64), ReLU, He Normal, Batch Normalization and Adam. Class weights are used only if they improve validation F1 over a matched control, so the choice is made on **validation** data and the **test set stays untouched** until the final evaluation.

The full results tables, comparison plots and ROC curves are generated when you run the notebook (`DL_PR2.ipynb`).

## 💡 What I Learned

- Accuracy alone is misleading on imbalanced data, so F1 and recall for the minority class matter
- Fitting the scaler on training data only prevents test-set information from leaking in
- Sigmoid in hidden layers can cause vanishing gradients, while ReLU can produce dead neurons
- Zero initialization stops neurons from learning different things (the symmetry problem)
- Experiments on one split and one seed are indicative, not definitive

## ⚠️ Limitations

- The data is historical US census data and may not reflect present-day or other countries' incomes
- Columns like `sex` and `race` raise fairness concerns, so a model like this should not be used for real hiring, lending or benefit decisions
- Results come from a single train/test split and one random seed. Cross-validation would be more reliable
- The classification threshold is fixed at 0.5

## 🛠️ Tech Stack

**Python 3.11** · **TensorFlow / Keras** · **scikit-learn** · **Pandas** · **NumPy** · **Matplotlib** · **Seaborn** · **Jupyter Notebook**

## 📁 Project Structure

```
Deep-Learning-PR1-Adult-Income-Prediction/
│
├── DL_PR2.ipynb              # Main notebook: EDA, baseline and all experiments
├── dataset/
│   ├── adult.csv             # Combined Adult dataset (48,842 rows)
│   └── download_dataset.py   # Re-downloads the dataset from UCI
├── plots/                    # Saved EDA and baseline result figures
├── requirements.txt          # Python dependencies
└── README.md
```

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/hetttk/Deep-Learning-PR1-Adult-Income-Prediction.git
cd Deep-Learning-PR1-Adult-Income-Prediction

# 2. (Recommended) create a virtual environment with Python 3.11
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. The notebook reads adult.csv from its own folder, so copy it next to the notebook
cp dataset/adult.csv .          # Windows: copy dataset\adult.csv .

# 5. Open the notebook and run all cells from top to bottom
jupyter notebook DL_PR2.ipynb
```

> If `adult.csv` is ever missing, run `python dataset/download_dataset.py` to fetch it from UCI.

## 🔮 Future Improvements

- Tune the classification threshold on validation data
- Use cross-validation and multiple seeds for more reliable comparisons
- Compare against Random Forest and XGBoost baselines
- Add SHAP explainability and a fairness analysis across sex and race


<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
