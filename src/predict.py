import os
import sys
# Add current directory to path so that joblib can unpickle local classes correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

# Paths
SRC_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.dirname(SRC_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")

class InferenceEngine:
    def __init__(self):
        self.preprocessor = None
        self.model = None
        self.gradient_boosting_model = None
        self.explainer = None
        self.load_models()
        
    def load_models(self):
        preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
        rf_model_path = os.path.join(MODELS_DIR, "model.joblib")
        gb_model_path = os.path.join(MODELS_DIR, "model_gradient_boosting.joblib")
        
        if os.path.exists(preprocessor_path):
            self.preprocessor = joblib.load(preprocessor_path)
            
        if os.path.exists(rf_model_path):
            self.model = joblib.load(rf_model_path)
            # Pre-initialize tree explainer for Random Forest
            try:
                self.explainer = shap.TreeExplainer(self.model)
            except Exception as e:
                print(f"Warning: Could not initialize TreeExplainer: {e}")
                
        if os.path.exists(gb_model_path):
            self.gradient_boosting_model = joblib.load(gb_model_path)
            
    def prepare_input(self, patient_data):
        """
        Converts patient data dictionary into a DataFrame suitable for the preprocessor.
        Also automatically sets the '_measured' flags if values are provided.
        """
        # Ensure we have all required features
        features = {
            'age': patient_data.get('age', 50.0),
            'sex': patient_data.get('sex', 'F'),
            'on_thyroxine': 't' if patient_data.get('on_thyroxine', False) else 'f',
            'query_on_thyroxine': 't' if patient_data.get('query_on_thyroxine', False) else 'f',
            'on_antithyroid_medication': 't' if patient_data.get('on_antithyroid_medication', False) else 'f',
            'sick': 't' if patient_data.get('sick', False) else 'f',
            'pregnant': 't' if patient_data.get('pregnant', False) else 'f',
            'thyroid_surgery': 't' if patient_data.get('thyroid_surgery', False) else 'f',
            'I131_treatment': 't' if patient_data.get('I131_treatment', False) else 'f',
            'query_hypothyroid': 't' if patient_data.get('query_hypothyroid', False) else 'f',
            'query_hyperthyroid': 't' if patient_data.get('query_hyperthyroid', False) else 'f',
            'lithium': 't' if patient_data.get('lithium', False) else 'f',
            'goitre': 't' if patient_data.get('goitre', False) else 'f',
            'tumor': 't' if patient_data.get('tumor', False) else 'f',
            'hypopituitary': 't' if patient_data.get('hypopituitary', False) else 'f',
            'psych': 't' if patient_data.get('psych', False) else 'f',
            
            # Numeric measurements
            'TSH': patient_data.get('TSH', None),
            'T3': patient_data.get('T3', None),
            'TT4': patient_data.get('TT4', None),
            'T4U': patient_data.get('T4U', None),
            'FTI': patient_data.get('FTI', None),
            
            # Referral source
            'referral_source': patient_data.get('referral_source', 'other')
        }
        
        # Set measurement flags based on presence of numeric values
        features['TSH_measured'] = 't' if features['TSH'] is not None else 'f'
        features['T3_measured'] = 't' if features['T3'] is not None else 'f'
        features['TT4_measured'] = 't' if features['TT4'] is not None else 'f'
        features['T4U_measured'] = 't' if features['T4U'] is not None else 'f'
        features['FTI_measured'] = 't' if features['FTI'] is not None else 'f'
        
        df = pd.DataFrame([features])
        return df

    def predict(self, patient_data, use_gb=False):
        """
        Predicts hypothyroid risk for a patient dictionary.
        Returns:
            dict: Prediction results including risk level, confidence, and probability score.
        """
        if self.model is None or self.preprocessor is None:
            return {"error": "Models not trained/loaded."}
            
        df_input = self.prepare_input(patient_data)
        X_proc = self.preprocessor.transform(df_input)
        
        # Select active model
        model = self.gradient_boosting_model if (use_gb and self.gradient_boosting_model) else self.model
        
        # Run inference
        pred = model.predict(X_proc)[0]
        prob = model.predict_proba(X_proc)[0]
        
        prob_positive = prob[1]
        
        # Calculate confidence score (distance from decision boundary 0.5)
        confidence = abs(prob_positive - 0.5) * 2.0
        
        # Determine risk level
        if prob_positive < 0.3:
            risk_level = "Low Risk"
        elif prob_positive < 0.7:
            risk_level = "Moderate Risk"
        else:
            risk_level = "High Risk"
            
        prediction_label = "⚠ High Risk of Hypothyroidism" if pred == 1 else "✅ Thyroid Appears Normal"
        
        return {
            "prediction": int(pred),
            "prediction_label": prediction_label,
            "probability": float(prob_positive),
            "confidence": float(confidence),
            "risk_level": risk_level,
            "preprocessed_features": X_proc
        }
        
    def explain(self, patient_data):
        """
        Generates SHAP explanation for a single prediction.
        Returns:
            shap.Explanation: SHAP explanation object for plotting.
        """
        if self.model is None or self.preprocessor is None or self.explainer is None:
            return None
            
        df_input = self.prepare_input(patient_data)
        X_proc = self.preprocessor.transform(df_input)
        
        # Create a DataFrame with the correct feature names so the plot is readable
        X_proc_df = pd.DataFrame(X_proc, columns=self.preprocessor.feature_names)
        
        # Calculate SHAP values
        shap_values = self.explainer(X_proc_df)
        
        # Output SHAP values for class 1 (hypothyroid)
        # Note: shap_values is typically a 3D array [samples, features, classes]
        # or a 2D array [samples, features] depending on the SHAP package version and model.
        # For scikit-learn RandomForest, TreeExplainer returns a list of shap values for each class,
        # or a 3D array. Let's make it robust to package variations:
        
        if isinstance(shap_values, list):
            # Version where it returns a list per class
            exp = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            # Shape is (samples, features, classes)
            exp = shap_values[0, :, 1]
        else:
            # Shape is (samples, features) - e.g. binary classification output
            exp = shap_values[0]
            
        return exp

# Singleton engine instance
engine = InferenceEngine()
