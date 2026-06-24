# Explainable Anomaly Detection in Network Traffic

**A comparative study of classical machine learning and transformer models, with a focus on interpretability (SHAP & LIME).**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Models](https://img.shields.io/badge/Models-9-orange)

This repository contains the code, results, and analysis from my MSc thesis (Engineering and Management, University of Nova Gorica). I set out to answer a practical question: when detecting anomalies in network traffic, do modern tabular **transformer** architectures actually beat well-tuned **classical** models — and if not, what do we give up in **explainability** by reaching for the more complex option?

To answer it, I trained and compared nine models on the UNSW-NB15 dataset and ran a consistent SHAP + LIME analysis across all of them, so the comparison covers both predictive performance and how interpretable each model's decisions are.

---

## Key findings

**Classical models won — clearly and cheaply.** XGBoost reached the highest overall accuracy (84.5%) and recall (85.0%), ahead of every transformer I tested. The best transformer, TabPFN v2, landed at 83.3%.

**The cost gap was enormous.** XGBoost trained in about **7 seconds**. The TabTransformer needed roughly **3 hours** to reach a *lower* score. For this problem, the heavier architecture bought nothing.

**Classical models were also easier to explain.** Their SHAP and LIME outputs were more stable and more readable on this tabular data than the transformer explanations, which matters a lot if the goal is a model a security analyst can actually trust and audit.

**Every model struggled with rare, overlapping classes.** DoS in particular was hard across the board — a consequence of class imbalance and feature overlap in the dataset rather than any single model's weakness.

![Best model per family](results/figures/comparison/best_model_per_family.png)

> The strongest model from each family. The classical gradient-boosting model (XGBoost) leads on accuracy, recall, and F1 against the best deep-learning and transformer alternatives.

---

## Dataset

I used the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset, a standard benchmark for network-intrusion research. The study focuses on the six most represented classes — normal traffic plus five attack categories — and the class balance is heavily skewed, which turned out to be central to the results.

![Class distribution](results/figures/comparison/class_distribution.png)

The data itself is **not** included in this repository because of its size and licensing. See [`data/README.md`](data/README.md) for how to download it and a summary of the preprocessing steps.

---

## Models compared

| Model | Family |
|---|---|
| Logistic Regression | Classical ML |
| Random Forest | Classical ML |
| XGBoost | Classical ML (gradient boosting) |
| CatBoost | Classical ML (gradient boosting) |
| MLP | Deep learning |
| TabTransformer | Transformer |
| SAINT | Transformer |
| TabPFN v2 | Transformer |
| TabKANet | Transformer |

The classical and MLP baselines are trained in the [preprocessing notebook](notebooks/data_preprocessing_and_baselines.ipynb). Each transformer has its own training script under [`src/models/`](src/models/).

---

## Results

All scores are on the held-out test set (20% split). Best value in each column is **bold**.

| Model | Family | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| **XGBoost** | Classical ML | **84.5%** | 84.0% | **85.0%** | 83.0% |
| Random Forest | Classical ML | 84.3% | 84.0% | 84.0% | **84.0%** |
| TabPFN v2 | Transformer | 83.3% | 82.2% | 83.3% | 82.0% |
| CatBoost | Classical ML | 83.3% | 84.0% | 83.0% | 81.0% |
| MLP | Deep learning | 82.9% | 82.0% | 83.0% | 81.0% |
| TabTransformer | Transformer | 82.9% | 83.1% | 83.2% | 80.4% |
| TabKANet | Transformer | 82.6% | 82.2% | 82.6% | 80.4% |
| SAINT | Transformer | 79.6% | **86.9%** | 79.6% | 81.0% |
| Logistic Regression | Classical ML | 79.4% | 78.0% | 79.0% | 77.0% |

![All models performance](results/figures/comparison/all_models_performance.png)

A note on SAINT: it posts the highest precision of any model (86.9%) but the lowest recall among the deep models, so it is conservative — confident when it fires, but missing a lot. Per-model classification reports and the raw training logs are in [`results/metrics/`](results/metrics/).

---

## Explainability (SHAP & LIME)

The interpretability analysis is the core contribution of the thesis. I applied the same SHAP and LIME pipeline to all nine models so the explanations are directly comparable. Below are the XGBoost results as an example; the full set for every model lives in [`results/figures/shap/`](results/figures/shap/) and [`results/figures/lime/`](results/figures/lime/).

| SHAP global importance | LIME local explanation |
|---|---|
| ![SHAP XGBoost](results/figures/shap/shap_feature_importance_xgboost.png) | ![LIME XGBoost](results/figures/lime/lime_feature_importance_xgboost.png) |

SHAP gives a stable global ranking of which features drive predictions; LIME shows how individual predictions are made, case by case. Across the board, the classical models produced explanations that were both more consistent between the two methods and easier to map back to meaningful traffic features — which is the practical argument for preferring them here, beyond the raw accuracy numbers.

The full analysis is reproducible from [`src/explainability_analysis.py`](src/explainability_analysis.py).

---

## Repository structure

```
explainable-anomaly-detection/
├── notebooks/
│   └── data_preprocessing_and_baselines.ipynb   # preprocessing + classical/MLP models
├── src/
│   ├── models/                                   # transformer training scripts
│   │   ├── tab_transformer.py
│   │   ├── saint.py
│   │   ├── tabkanet.py
│   │   └── tabpfn.py
│   └── explainability_analysis.py                # SHAP + LIME across all models
├── results/
│   ├── metrics/                                  # per-model reports + training logs
│   └── figures/
│       ├── comparison/                           # cross-model summary charts
│       ├── shap/                                 # SHAP plots (all models)
│       ├── lime/                                 # LIME plots (all models)
│       └── training/                             # training curves & confusion matrices
├── data/
│   └── README.md                                 # how to obtain UNSW-NB15
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Reproducing the results

```bash
# 1. Clone and enter the repo
git clone https://github.com/<your-username>/explainable-anomaly-detection.git
cd explainable-anomaly-detection

# 2. Install dependencies (a virtual environment is recommended)
pip install -r requirements.txt

# 3. Download UNSW-NB15 and place it as described in data/README.md

# 4. Run preprocessing and the classical baselines
jupyter notebook notebooks/data_preprocessing_and_baselines.ipynb

# 5. Train the transformer models (each is standalone)
python src/models/tab_transformer.py
python src/models/saint.py
python src/models/tabkanet.py
python src/models/tabpfn.py

# 6. Generate the SHAP & LIME explanations
python src/explainability_analysis.py
```

The transformer scripts benefit from a GPU; the classical models run comfortably on CPU.

---

## Tech stack

Python · pandas · scikit-learn · XGBoost · CatBoost · PyTorch · SHAP · LIME · matplotlib · seaborn

---

## Author

**Shayan Cheloei** — MSc Engineering and Management, University of Nova Gorica.

This work was carried out as my master's thesis. Mentor: Assoc. Prof. Aneta Ivanovska.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
