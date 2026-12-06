# 🛡️ Insurance Claim / Customer Response Prediction (PRCP-1010)

End-to-end machine-learning project on **595,212 anonymised insurance customers** (only 3.6 % positive):
a model that ranks customers by how likely they are to buy / claim, marketing recommendations,
a comparison of 7 algorithms, and a saved production model.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![XGBoost](https://img.shields.io/badge/XGBoost-tuned-orange) ![LightGBM](https://img.shields.io/badge/LightGBM-compared-green) ![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626) ![Status](https://img.shields.io/badge/status-complete-success)

---

## 🔑 Key Results

| | |
|---|---|
| **Best model** | Tuned **XGBoost** (265 trees) |
| **Test ROC-AUC / Normalised Gini** | **0.644 / 0.287** (5-fold CV AUC 0.640 ± 0.003) |
| **Top 10 % of scored customers** | convert at **8.0 %** — **2.2×** the 3.6 % average |
| **Top 30 % of scored customers** | contain **49 %** of all positive customers (random = 30 %) |
| **Most profitable campaign** | contact the **top 40 %** (illustrative ₹200 cost / ₹5,000 value) — contacting everyone loses money |
| **Main drivers** | individual-profile features 46 %, vehicle 37 %, region 9 %; `ps_car_13` strongest by SHAP |

<p align="center"><img src="figures/06_final_test_evaluation.png" width="95%"></p>

> ROC-AUC ≈ 0.64 is typical for this kind of insurance data — most of the outcome is driven by factors not in the data. The value is in **ranking**: the model finds the customers worth contacting.

## 🧪 Model Comparison (untouched test set, 119k customers)

| Model | ROC-AUC | Gini | PR-AUC | Top-20 % capture |
|---|---|---|---|---|
| **XGBoost (tuned)** ✅ | **0.644** | **0.287** | **0.069** | **36.8 %** |
| XGBoost (default) | 0.641 | 0.282 | 0.068 | 36.3 % |
| LightGBM | 0.641 | 0.282 | 0.069 | 36.5 % |
| Hist Gradient Boosting | 0.638 | 0.276 | 0.068 | 36.2 % |
| Logistic Regression | 0.632 | 0.265 | 0.064 | 34.8 % |
| Random Forest | 0.629 | 0.258 | 0.063 | 36.2 % |
| Gaussian Naive Bayes | 0.610 | 0.219 | 0.053 | 31.8 % |
| Decision Tree | 0.606 | 0.213 | 0.055 | 33.2 % |

| Positive rate by score decile | Campaign profit vs contact size |
|---|---|
| ![deciles](figures/07_decile_lift.png) | ![profit](figures/11b_campaign_profit.png) |

## 💡 Approach Highlights

- **Anonymised data:** used the naming convention (`ind` / `reg` / `car` / `calc`, `_bin` / `_cat`) to type and group features.
- **Missing values (`-1`, up to 69 %)** are predictive → converted to NaN, handled natively by boosting, plus a `missing_count` feature.
- **20 `ps_calc_*` features had zero signal** → dropped (checked with univariate AUC and a with/without model test).
- **Class imbalance (1 : 26):** compared no re-balancing vs class weights vs under-sampling — same ranking, but re-balancing distorted probabilities, so the full data was kept and imbalance handled through **threshold / top-k targeting** (no SMOTE).
- **Honest evaluation:** 68 / 12 / 20 stratified split, early stopping on validation, threshold chosen on validation, test set used once, 5-fold CV for stability.
- **Explainability:** gain importance, native SHAP values and dependence plots, converted into marketing segments.

![drivers](figures/08_feature_importance.png)

## 📣 Recommendations for the Marketing Team

1. Score every customer and contact them **highest score first**, in tiers (Tier 1 = top 10 % → agent call, Tier 2 → phone/WhatsApp, Tier 3 → email/SMS, bottom → no spend).
2. **Customer-profile segments** (e.g. `ps_ind_05_cat` ≠ 0 or missing) convert up to 2.5× more → segment-specific messages + A/B tests.
3. **Vehicle segments:** the top 20 % of `ps_car_13` convert at 5.3 % vs 2.5 % → vehicle-based add-on bundles.
4. Focus agents, local ads and dealer partnerships on **high-score regions**.
5. Run **profile-completion drives**, retrain quarterly and track the **top-decile hit rate**.

## 📁 Repository Structure

```
PRCP-1010-InsClaimPred/
├── PRCP-1010-InsClaimPred.ipynb        # ⭐ main notebook (all tasks, executed with outputs)
├── data/README.md                      # how to download train.csv (115 MB, not in repo)
├── figures/                            # charts exported by the notebook
├── models/
│   ├── insurance_claim_model.joblib    # tuned XGBoost + features + threshold
│   └── model_metadata.json
├── outputs/
│   ├── test_predictions_ranked.csv     # test customers ranked by probability
│   └── summary.json                    # all key numbers
├── reports/
│   ├── PRCP-1010_InsClaimPred_Project_Report.docx
│   ├── PRCP-1010_InsClaimPred_Presentation.pptx
│   └── PRCP-1010-InsClaimPred.html     # notebook as a web page
├── predict.py                          # score new customers + campaign tiers
├── requirements.txt
└── README.md
```

## 🚀 How to Run

```bash
git clone https://github.com/Keshav0911/Insurance_Claim_Prediction.git
cd Insurance_Claim_Prediction
pip install -r requirements.txt
# put train.csv in data/ (see data/README.md)
jupyter notebook PRCP-1010-InsClaimPred.ipynb     # Restart & Run All (~10 min on 2 CPU cores)
```

Score customers with the saved model:

```bash
python predict.py data/train.csv --out outputs/scored_customers.csv
```

## 🛠️ Tech Stack

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · XGBoost · LightGBM · joblib · Jupyter

## 👤 Author

**Keshav Waghmode** — Sandip University, Nashik
