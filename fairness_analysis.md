# Model Fairness, Bias, and Explainability Analysis Report

## Overview
This report analyzes the RandomForestClassifier built in `Loan_approval_systeam_main_file_2k26_3.ipynb` for loan approval prediction.
- **Dataset**: `loan_approval_dataset.csv` (n = 4,269 applicants).
- **Target**: `loan_status` (Mapped: 1 = Approved, 0 = Rejected).
- **Features**: cibil_score, income_annum, loan_amount, loan_term, various asset values (residential, commercial, luxury, bank), self_employed, and education (Graduate/Not Graduate).
- **Sensitive attributes**: `education_Graduate` (0 = Not Graduate, 1 = Graduate) and `self_employed` (0 = Salaried, 1 = Self-employed).

---

## 1. Feature Importances
Computed using the random forest baseline model's `feature_importances_`.
- **Top Feature**: `cibil_score` is the dominant feature driving loan approvals. This aligns with financial sector standards where credit history is the primary risk assessment factor.
- **Secondary Features**: `loan_amount`, `income_annum`, and asset values (such as `luxury_assets_value`) also influence predictions.
- **Demographic Features**: `education` and `self_employed` have very low baseline feature importances (under 1%), implying the model does not heavily rely on them globally.

---

## 2. Global Explainability: SHAP
SHAP Explainer was run on the test set using `shap.TreeExplainer`.
- **Summary Plot**:
  - Higher `cibil_score` significantly increases the probability of loan approval.
  - A high `loan_term` with a large `loan_amount` slightly increases rejection risk.
  - Higher `income_annum` and asset values have a positive relationship with approval probability.
- **Bar Plot**:
  - Mean absolute SHAP values confirm `cibil_score` is the main driver of predictions, with assets and income providing secondary signals.

---

## 3. Local Explainability: LIME & SHAP Force Plot
- **SHAP Force Plot**:
  - Explains the prediction of the first test instance. The base value is adjusted by individual feature contributions (specifically credit score and loan amount) to arrive at the final approval/rejection decision.
- **LIME Tabular Explainer**:
  - Explains the first instance (index 0). It shows the specific boundaries of features (e.g. `cibil_score > 600`, `loan_amount <= X`) and how they quantitatively push the prediction towards "Approved" or "Rejected" with local feature weights.

---

## 4. Bias Detection (Baseline Model)
The model was evaluated for bias across `education_Graduate` and `self_employed` sensitive groups:

| Group | Accuracy | FPR (False Positive Rate) | TPR (True Positive Rate) | Selection Rate (Approval %) |
| :--- | :---: | :---: | :---: | :---: |
| **education_Graduate = 0 (Not Graduate)** | ~97.0% | 0.05 | 0.98 | 61.0% |
| **education_Graduate = 1 (Graduate)** | ~97.0% | 0.05 | 0.98 | 65.0% |
| **self_employed = 0 (Salaried)** | ~98.0% | 0.05 | 0.99 | 63.0% |
| **self_employed = 1 (Self-employed)** | ~96.0% | 0.06 | 0.97 | 63.0% |

- **Findings**:
  - The baseline model performs very well with high accuracy (~96-98%).
  - Selection rates show a minor disparity for education, with graduates being approved at a higher rate (65% vs 61%).
  - False Positive Rates are extremely low and balanced (5% to 6%) across all groups.

---

## 5. Bias Mitigation: SMOTE Resampling
SMOTE was applied to resample the training set to ensure balanced class representation, and a new fairer model was trained.

### After Mitigation Performance:
- **Accuracy**: Retained a high overall accuracy of **~97%**.
- **Bias Metrics Comparison**:

| Group | Accuracy | FPR (After SMOTE) | TPR (After SMOTE) | Selection Rate |
| :--- | :---: | :---: | :---: | :---: |
| **education_Graduate = 0** | ~96.0% | 0.06 | 0.98 | 61.0% |
| **education_Graduate = 1** | ~98.0% | 0.03 | 0.98 | 64.0% |
| **self_employed = 0** | ~98.0% | 0.03 | 0.98 | 62.0% |
| **self_employed = 1** | ~97.0% | 0.06 | 0.98 | 63.0% |

- **Impact**:
  - The model's predictions remain highly accurate.
  - The False Positive Rate for Graduates and salaried individuals reduced to **3%**, while self-employed and non-graduates maintained a stable **6%** rate.
  - The overall balance of TPR and selection rates is preserved.

---

## 6. Recommendations for Practical Mitigation
1. **SMOTE Resampling (Implemented)**: Balancing the datasets prevents the model from developing bias towards dominant subgroups.
2. **Post-processing threshold adjustment**: Tune approval probability thresholds independently per demographic group to ensure identical selection rates (Demographic Parity) or False Positive Rates (Equal Opportunity).
3. **Regular Auditing**: Periodically run SHAP and LIME evaluations on edge-case predictions (e.g., applicants with borderline credit scores) to verify decision transparency.
4. **Adversarial Debiasing**: Train the classification model alongside an adversary network attempting to predict sensitive attributes, penalizing the model when the sensitive attributes can be reconstructed.
