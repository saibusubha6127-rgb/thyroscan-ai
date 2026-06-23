import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from preprocess import clean_raw_data, ThyroidPreprocessor

# Paths
SRC_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.dirname(SRC_DIR)
DATA_PATH = os.path.join(BASE_DIR, "data", "hypothyroid.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

def train_and_evaluate():
    # Ensure models directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Loading and cleaning raw dataset...")
    df = clean_raw_data(DATA_PATH)
    
    X = df.drop(columns=['binaryClass'])
    y = df['binaryClass']
    
    print(f"Dataset shape after cleaning: {df.shape}")
    print(f"Class distribution:\n{y.value_counts()}")
    
    # Fit and save preprocessor
    print("Fitting preprocessing pipeline...")
    preprocessor = ThyroidPreprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocessor saved successfully to: {preprocessor_path}")
    
    # Train-test split (stratified 80/20 split due to class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Models to train and compare
    models = {
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=42, n_estimators=100, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", random_state=42, max_iter=1000
        ),
        "KNN": KNeighborsClassifier()
    }
    
    metrics_summary = {}
    curves_data = {}
    
    print("\nTraining and evaluating classifiers:")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Calculate standard performance metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        metrics_summary[name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(auc)
        }
        
        print(f" -> {name} Metrics:")
        print(f"    Accuracy : {acc:.4%}")
        print(f"    Precision: {prec:.4%}")
        print(f"    Recall   : {rec:.4%}")
        print(f"    F1 Score : {f1:.4%}")
        print(f"    ROC AUC  : {auc:.5f}")
        
        # Save curves and detailed metrics for key models
        if name in ["Random Forest", "Gradient Boosting"]:
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            
            # Precision-Recall Curve
            precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
            
            curves_data[name] = {
                "confusion_matrix": cm.tolist(),
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "precision": precision_vals.tolist(),
                "recall": recall_vals.tolist(),
                "y_test": y_test.tolist(),
                "y_prob": y_prob.tolist()
            }
            
            # Save trained model to disk
            model_filename = "model.joblib" if name == "Random Forest" else f"model_{name.lower().replace(' ', '_')}.joblib"
            model_path = os.path.join(MODELS_DIR, model_filename)
            joblib.dump(model, model_path)
            print(f"    Saved model file to: {model_path}")
            
    # Save the metrics to a JSON file for the dashboard
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "metrics": metrics_summary,
            "curves": curves_data
        }, f, indent=4)
        
    print(f"\nAll metrics successfully saved to: {metrics_path}")

if __name__ == "__main__":
    train_and_evaluate()
