# Responsible AI & Model Interpretation to Analyze Loan Approval Prediction System

A modern Flask-based web application for predicting loan approvals using Machine Learning, integrated with Responsible AI techniques including fairness analysis, bias mitigation, and explainability using SHAP and LIME.

---

# Features

* Loan approval prediction using a trained Random Forest model
* Responsive Flask web interface
* REST API support for direct predictions
* Docker containerization for deployment
* SHAP global explainability analysis
* LIME local prediction explanations
* Fairness and bias analysis across sensitive attributes
* Bias mitigation using SMOTE resampling

---

# Project Structure

## Core Application

* `app.py`
  Flask backend application for model serving and prediction handling.

* `templates/index.html`
  Responsive frontend interface for entering applicant details and viewing predictions.

---

## Model Artifacts

* `model.pkl`
  Trained RandomForestClassifier model.

* `scaler.pkl`
  StandardScaler used for preprocessing numerical features.

* `columns.pkl`
  Serialized feature column schema used during inference.

---

## Dataset & Notebook

* `loan_approval_dataset.csv`
  Dataset containing 4,269 loan application records.

* `Loan_Approval_Responsible_AI_Notebook.ipynb`
  Jupyter Notebook containing:

  * Data preprocessing
  * Model training
  * Evaluation metrics
  * SHAP explainability
  * LIME explanations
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
  Python dependencies required for the project.

* `Dockerfile`
  Docker configuration for containerized deployment.

* `.dockerignore`
  Files excluded from Docker image creation.

* `screenshots/`
  Contains UI screenshots and explainability visualizations.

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
* Docker

---

# Local Deployment

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Run the Flask Application

```bash
python app.py
```

## 3. Open the Application

Navigate to:

```text
http://127.0.0.1:5000
```

---

# Docker Deployment

## 1. Build Docker Image

```bash
docker build -t loan-prediction-app .
```

## 2. Run Docker Container

```bash
docker run -d -p 5000:5000 loan-prediction-app
```

## 3. Access the Application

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

## Explainability

### SHAP (Global Explainability)

SHAP was used to analyze overall feature importance and model behavior.
The analysis showed that:

* `cibil_score` is the most influential feature
* Loan term and income significantly impact approval decisions
* Asset-related features contribute moderately

### LIME (Local Explainability)

LIME was used to generate instance-level explanations, helping interpret individual prediction outcomes and feature contributions.

---

## Fairness & Bias Analysis

Fairness analysis was performed across sensitive attributes:

* `education`
* `self_employed`

False Positive Rate (FPR) disparities were evaluated before and after mitigation.

---

## Bias Mitigation

SMOTE (Synthetic Minority Oversampling Technique) was applied during training to reduce class imbalance and improve fairness across demographic groups.

Results showed:

* Reduced False Positive Rate disparity
* Improved fairness consistency
* More balanced predictions across groups

---

# Future Improvements

* Add database integration
* Deploy on cloud platforms (AWS/GCP/Azure)
* Add authentication system
* Implement model monitoring
* Add CI/CD pipeline
* Support additional fairness metrics

---

# Author

Developed as part of a Responsible AI project focused on fairness, explainability, and ethical AI deployment.
# Task-3-Responsible-AI-Model-Interpretation
# Task-3-Responsible-AI-Model-Interpretation
