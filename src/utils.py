import os
import pandas as pd
import numpy as np
from fpdf import FPDF
from datetime import datetime

class ThyroScanPDF(FPDF):
    def __init__(self, patient_data, results):
        super().__init__()
        self.patient_data = patient_data
        self.results = results
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
    def header(self):
        # Header banner
        self.set_fill_color(15, 59, 38) # Sleek Dark Fade Green (#0F3B26)
        self.rect(0, 0, 210, 40, 'F')
        
        # Branding Text
        self.set_xy(10, 10)
        self.set_font("Helvetica", "B", 22)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, "THYROSCAN AI", ln=1, align="L")
        
        self.set_xy(10, 22)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(173, 181, 189)
        self.cell(0, 10, "Intelligent Hypothyroid Disease Prediction System", ln=1, align="L")
        
        self.set_xy(150, 15)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(255, 255, 255)
        self.cell(50, 10, "CLINICAL LAB REPORT", ln=1, align="R")
        
        self.ln(25)
        
    def footer(self):
        # Position at 1.5 cm from bottom
        self.set_y(-20)
        self.set_fill_color(248, 249, 250)
        self.rect(0, 280, 210, 20, 'F')
        
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(108, 117, 125)
        self.cell(0, 5, f"Report generated on {self.timestamp} | ThyroScan AI Diagnostics", ln=0, align="L")
        self.cell(0, 5, f"Page {self.page_no()}/{{nb}}", ln=0, align="R")

    def build_report(self):
        self.alias_nb_pages()
        self.add_page()
        self.set_margins(15, 40, 15)
        self.set_auto_page_break(auto=True, margin=20)
        
        # Section 1: Patient Demographic Details
        self.ln(10)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(15, 59, 38)
        self.cell(0, 8, "1. Patient Demographics & Profile", ln=1)
        self.draw_line()
        
        self.set_font("Helvetica", "", 10)
        self.set_text_color(33, 37, 41)
        
        # Draw a table grid for details
        self.cell(40, 7, "Age:", border="B")
        self.set_font("Helvetica", "B", 10)
        self.cell(50, 7, f"{self.patient_data.get('age', 'N/A')} Years", border="B", ln=0)
        self.set_font("Helvetica", "", 10)
        self.cell(40, 7, "Sex:", border="B")
        self.set_font("Helvetica", "B", 10)
        self.cell(50, 7, "Male" if self.patient_data.get('sex') == 'M' else "Female", border="B", ln=1)
        
        self.set_font("Helvetica", "", 10)
        self.cell(40, 7, "Referral Source:", border="B")
        self.set_font("Helvetica", "B", 10)
        self.cell(50, 7, str(self.patient_data.get('referral_source', 'other')).upper(), border="B", ln=0)
        self.set_font("Helvetica", "", 10)
        self.cell(40, 7, "Report ID:", border="B")
        self.set_font("Helvetica", "B", 10)
        self.cell(50, 7, f"TS-{np.random.randint(100000, 999999)}", border="B", ln=1)
        
        self.ln(8)
        
        # Section 2: Laboratory Assay Results
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(15, 59, 38)
        self.cell(0, 8, "2. Thyroid Panel Assay Results", ln=1)
        self.draw_line()
        
        # Lab values Table Headers
        self.set_fill_color(233, 236, 239)
        self.set_text_color(33, 37, 41)
        self.set_font("Helvetica", "B", 10)
        self.cell(50, 8, "Hormone / Metric", border=1, fill=True)
        self.cell(45, 8, "Measured Value", border=1, fill=True)
        self.cell(45, 8, "Reference Interval", border=1, fill=True)
        self.cell(40, 8, "Status", border=1, fill=True, ln=1)
        
        self.set_font("Helvetica", "", 10)
        
        assays = [
            ("TSH (Thyroid Stimulating Hormone)", self.patient_data.get("TSH"), "0.40 - 4.00 mIU/L"),
            ("T3 (Triiodothyronine)", self.patient_data.get("T3"), "1.20 - 3.10 nmol/L"),
            ("TT4 (Total Thyroxine)", self.patient_data.get("TT4"), "66.00 - 181.00 nmol/L"),
            ("T4U (Thyroxine Uptake)", self.patient_data.get("T4U"), "0.78 - 1.26 ratio"),
            ("FTI (Free Thyroxine Index)", self.patient_data.get("FTI"), "70.00 - 150.00 index")
        ]
        
        for name, val, ref in assays:
            self.cell(50, 8, name, border=1)
            val_str = f"{val:.2f}" if val is not None else "Not Measured"
            self.cell(45, 8, val_str, border=1, align="C")
            self.cell(45, 8, ref, border=1, align="C")
            
            # Simple reference check
            status = "Normal"
            if val is not None:
                if name.startswith("TSH"):
                    status = "High" if val > 4.0 else ("Low" if val < 0.4 else "Normal")
                elif name.startswith("T3"):
                    status = "High" if val > 3.1 else ("Low" if val < 1.2 else "Normal")
                elif name.startswith("TT4"):
                    status = "High" if val > 181.0 else ("Low" if val < 66.0 else "Normal")
                elif name.startswith("T4U"):
                    status = "High" if val > 1.26 else ("Low" if val < 0.78 else "Normal")
                elif name.startswith("FTI"):
                    status = "High" if val > 150.0 else ("Low" if val < 70.0 else "Normal")
            else:
                status = "N/A"
                
            self.cell(40, 8, status, border=1, align="C", ln=1)
            
        self.ln(8)
        
        # Section 3: AI Diagnostic Summary
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(15, 59, 38)
        self.cell(0, 8, "3. AI Diagnostic Analysis & Predictions", ln=1)
        self.draw_line()
        
        # Draw a highlighted box for prediction results
        pred = self.results.get("prediction")
        prob = self.results.get("probability")
        risk_level = self.results.get("risk_level")
        
        if pred == 1:
            self.set_fill_color(253, 242, 242) # Alert red-pink light
            self.set_draw_color(239, 68, 68) # Red border
        else:
            self.set_fill_color(240, 253, 244) # Positive green light
            self.set_draw_color(34, 197, 94) # Green border
            
        self.rect(self.x, self.y, 180, 32, 'DF')
        
        # Write inner box content
        self.set_y(self.y + 4)
        self.set_x(self.x + 5)
        self.set_font("Helvetica", "B", 12)
        
        if pred == 1:
            self.set_text_color(185, 28, 28)
            self.cell(0, 6, "CLINICAL ALERT: HYPOTHYROIDISM RISK DETECTED", ln=1)
        else:
            self.set_text_color(21, 128, 61)
            self.cell(0, 6, "DIAGNOSTIC STATUS: THYROID FUNCTION NORMAL", ln=1)
            
        self.set_x(self.x + 5)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(33, 37, 41)
        self.cell(0, 6, f"Hypothyroid Probability Score: {prob:.2%}", ln=1)
        
        self.set_x(self.x + 5)
        self.cell(0, 6, f"Model Risk Level: {risk_level}  |  Confidence Score: {self.results.get('confidence'):.2%}", ln=1)
        
        self.ln(12)
        
        # Section 4: Clinical Indicators
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(15, 59, 38)
        self.cell(0, 8, "4. Patient Clinical Indicators", ln=1)
        self.draw_line()
        
        self.set_font("Helvetica", "", 10)
        self.set_text_color(33, 37, 41)
        
        # List active flags
        flag_labels = {
            'on_thyroxine': 'On Thyroxine Therapy',
            'query_on_thyroxine': 'Query On Thyroxine',
            'on_antithyroid_medication': 'On Antithyroid Medication',
            'sick': 'Patient Clinically Sick',
            'pregnant': 'Patient Pregnant',
            'thyroid_surgery': 'History of Thyroid Surgery',
            'I131_treatment': 'Received I131 Treatment',
            'query_hypothyroid': 'Query Hypothyroid Disease',
            'query_hyperthyroid': 'Query Hyperthyroid Disease',
            'lithium': 'Lithium Medication',
            'goitre': 'Presence of Goitre',
            'tumor': 'Thyroid/Pituitary Tumor',
            'hypopituitary': 'Hypopituitary Condition',
            'psych': 'Psychiatric History'
        }
        
        active_flags = [flag_labels[k] for k, v in self.patient_data.items() if v is True and k in flag_labels]
        
        if len(active_flags) > 0:
            self.cell(0, 5, "The following relevant clinical risk indicators were noted:", ln=1)
            self.set_font("Helvetica", "B", 10)
            for flag in active_flags:
                self.cell(0, 6, f"  * {flag}", ln=1)
        else:
            self.cell(0, 5, "No active clinical flags or medical indicators were checked.", ln=1)
            
        self.ln(10)
        
        # Section 5: Medical Disclaimer
        self.set_fill_color(248, 249, 250)
        self.set_draw_color(222, 226, 230)
        self.rect(self.x, self.y, 180, 20, 'DF')
        
        self.set_y(self.y + 2)
        self.set_x(self.x + 4)
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(108, 117, 125)
        self.cell(0, 4, "MEDICAL DISCLAIMER & NOTICE", ln=1)
        
        self.set_x(self.x + 4)
        self.set_font("Helvetica", "", 7)
        self.cell(0, 3, "This report is generated by a Machine Learning algorithm (ThyroScan AI) trained on clinical datasets.", ln=1)
        self.set_x(self.x + 4)
        self.cell(0, 3, "It is meant to support clinical decision-making and is NOT a standalone definitive diagnosis.", ln=1)
        self.set_x(self.x + 4)
        self.cell(0, 3, "All diagnostic assessments must be verified by a board-certified endocrinologist or physician.", ln=1)
        
    def draw_line(self):
        self.set_draw_color(15, 59, 38)
        self.line(self.x, self.y, self.x + 180, self.y)
        self.ln(3)

def generate_pdf_report(patient_data, results):
    """
    Creates a professional PDF report and returns the binary content.
    """
    pdf = ThyroScanPDF(patient_data, results)
    pdf.build_report()
    return pdf.output()

def batch_predict(df, engine, use_gb=False):
    """
    Predicts hypothyroid risk for a batch DataFrame of patients.
    """
    if engine.model is None or engine.preprocessor is None:
        raise ValueError("Models are not loaded in the inference engine.")
        
    # Map raw features to expected preprocessing inputs
    df_clean = df.copy()
    
    # Check if target class is present and drop it
    target_col = 'Class' if 'Class' in df_clean.columns else ('binaryClass' if 'binaryClass' in df_clean.columns else None)
    if target_col:
        df_clean = df_clean.drop(columns=[target_col])
        
    # Ensure missing TBG columns are handled
    tbg_cols = ['TBG', 'TBG_measured']
    df_clean = df_clean.drop(columns=[col for col in tbg_cols if col in df_clean.columns], errors='ignore')
    
    # Replace question marks with NaN
    df_clean = df_clean.replace('?', np.nan)
    
    # Process
    X_proc = engine.preprocessor.transform(df_clean)
    
    # Select active model
    model = engine.gradient_boosting_model if (use_gb and engine.gradient_boosting_model) else engine.model
    
    # Batch run
    preds = model.predict(X_proc)
    probs = model.predict_proba(X_proc)[:, 1]
    
    # Create output dataframe
    df_results = df.copy()
    df_results['predicted_class'] = preds
    df_results['probability'] = probs
    df_results['risk_level'] = np.where(probs < 0.3, "Low Risk", np.where(probs < 0.7, "Moderate Risk", "High Risk"))
    df_results['prediction_label'] = np.where(preds == 1, "⚠ High Risk of Hypothyroidism", "✅ Thyroid Appears Normal")
    
    return df_results
