# Responsible AI & Model Interpretation for Loan Approval Prediction System

A modern Flask-based Machine Learning web application for predicting loan approvals, integrated with Responsible AI techniques such as fairness analysis, explainability, and bias mitigation using SHAP, LIME, and SMOTE.

---

# Objective

The objective of this project is to develop a fair, interpretable, and deployable machine learning system for loan approval prediction while analyzing model transparency, fairness, bias, and ethical considerations using Responsible AI techniques.

---

# Features

* Loan approval prediction using a Random Forest Classifier
* Responsive Flask-based web application
* REST API support for direct predictions
* Docker containerization for deployment
* SHAP global explainability analysis
* LIME local prediction explanations
* Fairness and bias analysis across sensitive attributes
* Bias mitigation using SMOTE resampling
* Responsible AI evaluation and interpretation

---

# Project Structure

## Core Application

* `app.py`
  Flask backend application handling model inference and routing.

* `templates/index.html`
  Frontend interface for entering applicant details and viewing predictions.

---

## Model Artifacts

* `model.pkl`
  Trained RandomForestClassifier model.

* `scaler.pkl`
  StandardScaler used for feature preprocessing.

* `columns.pkl`
  Serialized feature column schema used during inference.

---

## Dataset & Notebook

* `loan_approval_dataset.csv`
  Dataset containing 4,269 loan application records.

* `Loan_Approval_Responsible_AI_Notebook.ipynb`
  Jupyter Notebook containing:

  * Data preprocessing
  * Feature engineering
  * Model training
  * Model evaluation
  * SHAP explainability
  * LIME explainability
  * Fairness analysis
  * SMOTE bias mitigation

* `fairness_analysis.md`
  Detailed Responsible AI report documenting:

  * Bias detection
  * Fairness metrics
  * False Positive Rate comparison
  * Mitigation outcomes
  * Ethical considerations

---

## Deployment Files

* `requirements.txt`
  Python package dependencies.

* `Dockerfile`
  Docker configuration for containerized deployment.

* `.dockerignore`
  Files excluded during Docker image creation.

* `screenshots/`
  Contains:

  * SHAP summary plot
  * LIME explanation plot
  * SHAP waterfall/force plot
  * Fairness comparison charts
  * Flask UI screenshots

---

# Technologies Used

* Python
* Flask
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* SHAP
* LIME
* imbalanced-learn (SMOTE)
* Docker

---

# Environment Setup

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Application

## Run Flask Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

---

# Docker Deployment

## Build Docker Image

```bash
docker build -t loan-prediction-app .
```

## Run Docker Container

```bash
docker run -d -p 5000:5000 loan-prediction-app
```

Open:

```text
http://localhost:5000
```

---

# API Usage

Example POST request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -d "no_of_dependents=2" \
  -d "self_employed=No" \
  -d "income_annum=600000" \
  -d "loan_amount=2500000" \
  -d "loan_term=12" \
  -d "cibil_score=750" \
  -d "residential_assets_value=300000" \
  -d "commercial_assets_value=200000" \
  -d "luxury_assets_value=500000" \
  -d "bank_asset_value=100000" \
  -d "education=Graduate"
```

The application returns:

* Loan approval prediction
* Confidence score
* Rendered HTML response

---

# Responsible AI & Fairness Analysis

## SHAP Explainability (Global Interpretation)

SHAP was used to analyze global feature importance and model behavior.

Key observations:

* `cibil_score` is the most influential feature
* Loan amount and annual income significantly affect predictions
* Asset-related features contribute moderately to approval decisions

---

## LIME Explainability (Local Interpretation)

LIME was used to generate instance-level explanations for individual loan applications, helping interpret how specific input features influenced the prediction outcome.

---

## Fairness & Bias Analysis

Fairness analysis was conducted across sensitive attributes:

* `education`
* `self_employed`

False Positive Rate (FPR) disparities were analyzed before and after mitigation.

---

## Bias Mitigation

SMOTE (Synthetic Minority Oversampling Technique) was applied during training to reduce class imbalance and improve fairness consistency across demographic groups.

Results demonstrated:

* Reduced False Positive Rate disparities
* Improved fairness consistency
* More balanced model predictions

---

# Screenshots Included

* SHAP Beeswarm Summary Plot
* LIME Local Explanation Plot
* SHAP Waterfall/Force Plot
* FPR Fairness Comparison Charts
* Flask Application UI

---

# Future Improvements

* Cloud deployment (AWS/GCP/Azure)
* Database integration
* Authentication system
* Model monitoring pipeline
* CI/CD integration
* Advanced fairness metrics
* Real-time prediction logging

---

# Reproducibility

This project includes:

* Exact package requirements
* Docker deployment support
* Saved model artifacts
* Complete notebook workflow
* Environment setup commands

---

# Author

Developed as part of the Responsible AI & Model Interpretation Task-3 project focused on fairness, explainability, ethical AI practices, and deployable machine learning systems.
