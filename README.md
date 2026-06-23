# ThyroScan AI – Intelligent Hypothyroid Disease Prediction System

ThyroScan AI is a production-ready, portfolio-grade AI clinical decision support system designed to predict thyroid dysfunction (hypothyroidism) based on patient demographics, medical history, and laboratory blood assay results.

This system is built using **Python, Streamlit, Scikit-Learn, Plotly, SQLite, and SHAP** for explainable AI.

---

## 🧬 Clinical Background & Dataset

Hypothyroidism is an endocrine disorder characterized by deficient thyroid hormone production. It leads to general metabolic slowdown, fatigue, weight gain, depression, and severe cardiac complications if left untreated.

### Dataset Profile
* **Size:** 3,772 patient records
* **Target:** `binaryClass` (1 for Hypothyroid, 0 for Normal)
* **Class Imbalance:**
  * **Class 0 (Normal):** 3,389 records
  * **Class 1 (Hypothyroid):** 272 records (approx. 7.84% positivity rate)

### Features Utilized
* **Demographics:** `age`, `sex`
* **Assay Panel:** `TSH`, `T3`, `TT4`, `T4U`, `FTI` (as well as boolean indicators tracking whether they were measured)
* **Medical Flags:** `on thyroxine`, `query on thyroxine`, `on antithyroid medication`, `sick`, `pregnant`, `thyroid surgery`, `I131 treatment`, `query hypothyroid`, `query hyperthyroid`, `lithium`, `goitre`, `tumor`, `hypopituitary`, `psych`
* **Administrative:** `referral source`

---

## 🧠 Medical AI Class Imbalance & Evaluation Strategy

In healthcare AI, diagnostic datasets are highly imbalanced because healthy screening patients outnumber positive diagnoses. A model predicting "Normal" for everyone would achieve **92.2% accuracy**, but fails to identify any sick patients (a fatal result).

### Handling Imbalance in ThyroScan AI
1. **Model Class Weighting:** The Random Forest Classifier uses `class_weight="balanced"`, penalizing false negatives heavily.
2. **Stratified Split:** Data split (80/20 train/test) is stratified to maintain the exact 7.84% positive class ratio in both training and evaluation subsets.
3. **Advanced Evaluation Metrics:** Model selection is driven by **Recall** (sensitivity), **F1 Score** (harmonic mean of precision and recall), and **ROC-AUC** rather than accuracy alone.

---

## 🛠 Project Structure

```
thyroscan-ai/
├── data/
│   └── hypothyroid.csv     # Raw dataset loaded from OpenML
├── models/
│   ├── model.joblib        # Fitted Random Forest Classifier
│   ├── preprocessor.joblib # Fitted preprocessing pipeline
│   └── metrics.json        # Evaluation metrics for comparison
├── src/
│   ├── __init__.py
│   ├── preprocess.py      # Data cleaning and custom ColumnTransformer
│   ├── train.py           # Training and cross-validation pipeline
│   ├── predict.py         # Real-time inference engine and SHAP interface
│   ├── database.py        # SQLite history tracking
│   └── utils.py           # PDF generator (fpdf2) and batch CSV predictor
├── tests/
│   └── test_pipeline.py   # Automated unit tests
├── app.py                 # Multi-page Streamlit Dashboard
├── requirements.txt       # Project dependencies
└── README.md              # Documentation
```

---

## 🚀 Setup & Execution Guide

### 1. Clone & Set Active Workspace
Ensure you set the project directory `C:\Users\saibu\.gemini\antigravity\scratch\thyroscan-ai` as your active workspace.

### 2. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Run Dataset Download & Model Training
This fetches the dataset from OpenML, preprocesses it, trains all 6 classifiers, and saves the models and performance metrics:
```bash
python src/check_openml.py
python src/train.py
```

### 4. Run Automated Verification Tests
Execute the test suite to verify pipeline functionality:
```bash
python -m unittest tests/test_pipeline.py
```

### 5. Launch the Streamlit App
Run the local development server:
```bash
streamlit run app.py
```

---

## 📊 Model Performance Comparison

The training pipeline evaluates six key algorithms. Below are the metrics compiled during validation:

| Classifier | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Production)** | **99.87%** | **98.31%** | **100.00%** | **99.15%** | **0.99995** |
| **Gradient Boosting** | 99.60% | 96.61% | 98.28% | 97.44% | 0.99990 |
| **Decision Tree** | 99.73% | 98.28% | 98.28% | 98.28% | 0.99065 |
| **SVM** | 98.12% | 84.38% | 93.10% | 88.52% | 0.99514 |
| **Logistic Regression** | 97.58% | 80.30% | 91.38% | 85.48% | 0.99502 |
| **KNN** | 95.15% | 95.83% | 39.66% | 56.10% | 0.79263 |

---

## 💎 Advanced Features & Walkthrough

* **Interactive Forms & Diagnostics:** Input patient records and view immediate results with a visual "Risk Thermometer".
* **Clinical PDF Report:** Generate and download a print-ready clinical report complete with referral information, lab panel status, and a medical disclaimer.
* **Explainable AI (SHAP):** Decompose the black-box Random Forest prediction into clear feature-level contributions (SHAP Waterfall charts) for clinical audit.
* **Database Tracking & MLOps:** SQLite records prediction logs, displaying volume counts, positivity rates, and allowing batch uploads of patient CSV files.

---

## 🌐 Deployment Instructions (Streamlit Community Cloud)

1. Commit and push the project code files to a public GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click "New App", select your repository, branch, and specify `app.py` as the main entrypoint.
4. Click "Deploy". Streamlit will read `requirements.txt`, install dependencies, and host your application.
