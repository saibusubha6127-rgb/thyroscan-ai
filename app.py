import os
import json
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
import shap

# Configure Streamlit page settings first (must be the first Streamlit command)
st.set_page_config(
    page_title="ThyroScan AI – Intelligent Hypothyroid Prediction System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import src modules after setting page config
from src.predict import engine
from src.database import save_prediction, get_history, clear_history, get_monitoring_stats
from src.utils import generate_pdf_report, batch_predict
from src.preprocess import clean_raw_data

# Ensure matploblib doesn't try to open windows
plt.switch_backend('Agg')

# Custom CSS for a Clean, Simple Streamlit Theme
st.markdown("""
<style>
    /* Clean main title styling */
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
        text-align: left;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .subtitle {
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 400;
        opacity: 0.8;
    }
    
    /* Simplified Metric Cards */
    .metric-card {
        background-color: var(--secondary-background-color);
        border-radius: 8px;
        padding: 1.25rem;
        border: 1px solid rgba(0, 0, 0, 0.08);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
        margin-bottom: 1rem;
        transition: transform 0.15s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.04);
    }
    
    .metric-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        font-weight: 600;
        opacity: 0.75;
        margin-bottom: 0.4rem;
    }
    
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
    }
    
    .metric-delta {
        font-size: 0.8rem;
        margin-top: 0.25rem;
        font-weight: 500;
    }
    
    .delta-positive { color: #2E7D32 !important; }
    .delta-negative { color: #C62828 !important; }
    
    /* Clean, Simple Alerts */
    .normal-box {
        background-color: rgba(46, 125, 50, 0.08);
        border-left: 4px solid #2E7D32;
        padding: 1.25rem;
        border-radius: 6px;
        color: #1B5E20;
        margin-bottom: 1.5rem;
    }
    
    .risk-box {
        background-color: rgba(198, 40, 40, 0.08);
        border-left: 4px solid #C62828;
        padding: 1.25rem;
        border-radius: 6px;
        color: #C62828;
        margin-bottom: 1.5rem;
    }
    
    /* Force light green sidebar background & dark forest green text */
    [data-testid="stSidebar"] {
        background-color: #EAF5EE !important;
    }
    [data-testid="stSidebar"] * {
        color: #0F3B26 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(15, 59, 38, 0.15) !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper to load metrics
@st.cache_data
def load_metrics():
    metrics_path = os.path.join("models", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {}

# Helper to load raw dataset for visualisations
@st.cache_data
def load_raw_dataset():
    data_path = os.path.join("data", "hypothyroid.csv")
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return pd.DataFrame()

# Sidebar Navigation
with st.sidebar:
    st.image("logo.jpg", use_container_width=True)
    st.markdown("<p style='opacity: 0.7; font-size: 0.85rem; margin-top: 5px; text-align: center; font-weight: 500;'>System Status: Online</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    page = st.radio(
        "Navigation Menu",
        ["Home", "Dataset Insights", "Model Performance", "Hypothyroid Risk Predictor", "Explainable AI (SHAP)", "About / MLOps Monitoring"]
    )
    
    st.markdown("---")
    st.markdown("<p style='font-size: 0.75rem; text-align: center; opacity: 0.6;'>Version 1.0.0 (Production)<br>© 2026 ThyroScan AI</p>", unsafe_allow_html=True)

# Shared session state initialization for current prediction
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_patient" not in st.session_state:
    st.session_state.last_patient = None

# LOAD DATA & METRICS
metrics_data = load_metrics()
raw_df = load_raw_dataset()

# ==========================================
# 1. HOME PAGE
# ==========================================
if page == "Home":
    st.markdown("<div class='main-title'>🧬 ThyroScan AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Intelligent Hypothyroid Disease Prediction System</div>", unsafe_allow_html=True)
    
    st.markdown("### Executive Overview")
    st.write(
        "ThyroScan AI is an advanced clinical decision-support system designed to predict and screen patients for "
        "hypothyroidism. By leveraging state-of-the-art machine learning, the system evaluates laboratory blood assay measurements "
        "and patient clinical indicators to provide real-time risk assessment, confidence ratings, and feature-importance explanations."
    )
    
    # Grid of core statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-title'>Dataset Records</div>
            <div class='metric-value'>3,772</div>
            <div class='metric-delta delta-positive'>100% Patient Cohort</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-title'>Minority Class (Hypothyroid)</div>
            <div class='metric-value'>291</div>
            <div class='metric-delta delta-negative'>7.84% Imbalance</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-title'>Clinical Features</div>
            <div class='metric-value'>28</div>
            <div class='metric-delta delta-positive'>Demographics & Lab Panel</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-title'>Production Model (RF)</div>
            <div class='metric-value'>99.86%</div>
            <div class='metric-delta delta-positive'>Recall: 100% | F1: 99.14%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("### The Business & Clinical Problem")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Healthcare Relevance")
        st.write(
            "Hypothyroidism is a highly prevalent endocrine disorder characterized by insufficient thyroid hormone production. "
            "Delays in diagnosis can lead to cardiovascular complications, metabolic slowdown, mental health disorders, or developmental risks in pregnancy. "
            "ThyroScan AI flags patients at high risk in seconds, enabling prompt clinical referrals."
        )
    with c2:
        st.markdown("#### Handling Class Imbalance in Medicine")
        st.write(
            "In clinical environments, healthy patients heavily outnumber sick ones. A naive model can achieve 92% accuracy by simply predicting "
            "'Normal' for all patients, which fails to detect any actual cases. ThyroScan AI explicitly uses balanced class weights and "
            "evaluates models using **Recall** and **F1 Score** to guarantee that hypothyroid patients are correctly identified without high false-negative rates."
        )
        
    st.markdown("### System Workflow")
    st.markdown("""<div style='display: flex; flex-direction: column; align-items: center; gap: 10px; width: 100%; margin-top: 15px; margin-bottom: 25px;'>
<!-- Step 1 -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 320px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>📋</span> <b>Step 1: Patient Clinical Entry</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Demographics, lab assays & medical history flags.</div>
</div>
<!-- Arrow -->
<div style='font-size: 1.2rem; color: #2E7D32;'>⬇️</div>
<!-- Step 2 -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 320px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>🧹</span> <b>Step 2: Preprocessing & Cleaning</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Outlier handling, missing value imputation & scaling.</div>
</div>
<!-- Arrow -->
<div style='font-size: 1.2rem; color: #2E7D32;'>⬇️</div>
<!-- Step 3 -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 320px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>🧠</span> <b>Step 3: RF Machine Learning Model</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Balanced Class Random Forest executes inference.</div>
</div>
<!-- Arrow -->
<div style='font-size: 1.2rem; color: #2E7D32;'>⬇️</div>
<!-- Step 4 (Split) -->
<div style='display: flex; gap: 20px; justify-content: center; align-items: stretch; flex-wrap: wrap;'>
<!-- Step 4a -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 220px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>📈</span> <b>Step 4a: Risk Scoring</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Probability score & confidence rating.</div>
</div>
<!-- Plus/And sign -->
<div style='font-size: 1.5rem; color: #2E7D32; align-self: center;'>➕</div>
<!-- Step 4b -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 220px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>🔍</span> <b>Step 4b: SHAP Explainer</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Local feature contribution waterfall chart.</div>
</div>
</div>
<!-- Arrow -->
<div style='font-size: 1.2rem; color: #2E7D32;'>⬇️</div>
<!-- Step 5 -->
<div style='background-color: var(--secondary-background-color); border: 1px solid #2E7D32; border-radius: 8px; padding: 12px; width: 320px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);'>
<span style='font-size: 1.2rem;'>📋</span> <b>Step 5: Clinical PDF & Logs</b>
<div style='font-size: 0.8rem; color: #4B6E5B; margin-top: 4px;'>Diagnostic PDF report compiled & prediction stored in SQLite database.</div>
</div>
</div>""", unsafe_allow_html=True)
    st.info("💡 Note: Review the flowchart above to trace the automated clinical data flow from patient input to final diagnostic report.")

# ==========================================
# 2. DATASET INSIGHTS PAGE
# ==========================================
elif page == "Dataset Insights":
    st.markdown("<div class='main-title'>📊 Dataset Insights</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Exploratory Data Analysis and Clinical Cohort Distribution</div>", unsafe_allow_html=True)
    
    if raw_df.empty:
        st.warning("Raw dataset file not found.")
    else:
        st.markdown("### Cohort Characteristics")
        
        tab1, tab2, tab3 = st.tabs(["Class Imbalance & Demographics", "Lab Test Distributions", "Correlation Analysis"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                # Class Pie Chart
                class_counts = raw_df['Class'].value_counts()
                fig_pie = px.pie(
                    names=class_counts.index,
                    values=class_counts.values,
                    title="Class Distribution (Original Multi-class Labels)",
                    color_discrete_sequence=["#0F3B26", "#2D7A55", "#5CBE8E", "#A4E4C3"],
                    hole=0.4
                )
                fig_pie.update_layout(template="plotly_white")
                st.plotly_chart(fig_pie, use_container_width=True)
            with col2:
                # Sex Count Bar Chart
                sex_counts = raw_df['sex'].value_counts(dropna=False).rename({np.nan: "Missing"})
                fig_sex = px.bar(
                    x=sex_counts.index,
                    y=sex_counts.values,
                    labels={"x": "Patient Sex", "y": "Record Count"},
                    title="Gender Demographics",
                    color=sex_counts.index,
                    color_discrete_sequence=["#0F3B26", "#5CBE8E", "#A4E4C3"]
                )
                fig_sex.update_layout(template="plotly_white")
                st.plotly_chart(fig_sex, use_container_width=True)
                
            # Missing value bar plot
            st.markdown("#### Missing Value Analysis")
            missing_series = raw_df.isna().sum()
            missing_series = missing_series[missing_series > 0].sort_values(ascending=False)
            fig_miss = px.bar(
                x=missing_series.index,
                y=missing_series.values,
                labels={"x": "Feature", "y": "Missing Record Count (NaN)"},
                title="Missing Test / Feature Value Count",
                color_discrete_sequence=["#EF4444"]
            )
            fig_miss.update_layout(template="plotly_white")
            st.plotly_chart(fig_miss, use_container_width=True)
            
        with tab2:
            st.markdown("#### Distribution of Numerical Lab Assays")
            feature_to_plot = st.selectbox(
                "Select Lab Measurement to Visualize:",
                ["TSH", "T3", "TT4", "T4U", "FTI", "age"]
            )
            
            # Histogram colored by class
            clean_df = raw_df.copy()
            clean_df['Target'] = clean_df['Class'].apply(lambda x: "Hypothyroid" if 'hypothyroid' in str(x) else "Normal")
            # Handle outlier age for plotting
            if feature_to_plot == "age":
                clean_df = clean_df[clean_df["age"] < 120]
                
            fig_hist = px.histogram(
                clean_df,
                x=feature_to_plot,
                color="Target",
                barmode="overlay",
                marginal="box",
                title=f"Distribution of {feature_to_plot} across Thyroid Diagnoses",
                color_discrete_sequence=["#10B981", "#EF4444"],
                nbins=50
            )
            fig_hist.update_layout(template="plotly_white")
            st.plotly_chart(fig_hist, use_container_width=True)
            
            # Clinical indicator notes
            st.markdown("""
            > [!NOTE]
            > * **TSH** (Thyroid Stimulating Hormone) is significantly elevated in patients with primary/compensated hypothyroidism.
            > * **T3, TT4, FTI** levels show a strong negative shift (lower values) in hypothyroid patients.
            """)
            
        with tab3:
            st.markdown("#### Correlation Heatmap (Continuous Features)")
            num_cols = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']
            corr_df = raw_df[num_cols].copy()
            corr_df = corr_df.apply(pd.to_numeric, errors='coerce').corr()
            
            fig_heat = go.Figure(data=go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.index,
                colorscale="Greens",
                zmin=-1, zmax=1,
                text=np.round(corr_df.values, 2),
                texttemplate="%{text}"
            ))
            fig_heat.update_layout(
                title="Feature Correlation Matrix",
                template="plotly_white",
                height=500
            )
            st.plotly_chart(fig_heat, use_container_width=True)

# ==========================================
# 3. MODEL PERFORMANCE PAGE
# ==========================================
elif page == "Model Performance":
    st.markdown("<div class='main-title'>🏆 Model Performance</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Rigorous Model Comparison and Diagnostic Validation Metrics</div>", unsafe_allow_html=True)
    
    if not metrics_data:
        st.warning("Model evaluation metrics not found. Run model training script first.")
    else:
        # Comparison Table
        metrics_df = pd.DataFrame(metrics_data["metrics"]).T
        metrics_df.index.name = "Classifier"
        metrics_df = metrics_df.reset_index()
        
        # Display summary table styled nicely
        st.markdown("### Model Comparison Dashboard")
        st.dataframe(
            metrics_df.style.format({
                "accuracy": "{:.4%}",
                "precision": "{:.4%}",
                "recall": "{:.4%}",
                "f1_score": "{:.4%}",
                "roc_auc": "{:.5f}"
            }).background_gradient(cmap="Greens", subset=["recall", "f1_score", "roc_auc"]),
            use_container_width=True
        )
        
        # Bar Chart Comparison
        st.markdown("### Classifier Performance Trade-offs")
        melted_df = metrics_df.melt(id_vars="Classifier", value_vars=["accuracy", "precision", "recall", "f1_score"])
        fig_bar = px.bar(
            melted_df,
            x="Classifier",
            y="value",
            color="variable",
            barmode="group",
            labels={"value": "Score (0 to 1)", "variable": "Metric"},
            title="Comparison of Classifiers Across Standard Evaluation Metrics",
            color_discrete_sequence=["#0F3B26", "#2D7A55", "#5CBE8E", "#A4E4C3"]
        )
        fig_bar.update_layout(template="plotly_white", yaxis_range=[0.7, 1.05])
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # Confusion Matrices and Curves
        st.markdown("### Production Model Diagnostics (Random Forest)")
        c1, c2 = st.columns(2)
        
        curves = metrics_data["curves"]
        rf_curve = curves.get("Random Forest", {})
        
        with c1:
            # Confusion Matrix Heatmap
            if "confusion_matrix" in rf_curve:
                cm = np.array(rf_curve["confusion_matrix"])
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=["Predicted Normal (0)", "Predicted Hypothyroid (1)"],
                    y=["Actual Normal (0)", "Actual Hypothyroid (1)"],
                    colorscale="Greens",
                    text=cm,
                    texttemplate="%{text}",
                    showscale=False
                ))
                fig_cm.update_layout(
                    title="Random Forest Confusion Matrix",
                    template="plotly_white",
                    height=300,
                    margin=dict(t=40, b=40, l=40, r=40)
                )
                st.plotly_chart(fig_cm, use_container_width=True)
                
        with c2:
            # ROC Curve
            if "fpr" in rf_curve and "tpr" in rf_curve:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=rf_curve["fpr"],
                    y=rf_curve["tpr"],
                    mode="lines",
                    name="Random Forest",
                    line=dict(color="#0F3B26", width=3)
                ))
                # Add diagonal random guess line
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color="grey"),
                    showlegend=False
                ))
                fig_roc.update_layout(
                    title="Receiver Operating Characteristic (ROC) Curve",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    template="plotly_white",
                    height=300,
                    margin=dict(t=40, b=40, l=40, r=40)
                )
                st.plotly_chart(fig_roc, use_container_width=True)

        # Decision Threshold Simulator
        st.markdown("### 🎛 Clinical Decision Threshold Simulator")
        st.write(
            "In clinical screening, we trade off sensitivity (capturing all sick patients) and specificity (minimizing false alarms). "
            "By adjusting the decision threshold below, you can simulate how the classification behavior of the Random Forest model changes."
        )
        
        if "y_test" in rf_curve and "y_prob" in rf_curve:
            y_test_arr = np.array(rf_curve["y_test"])
            y_prob_arr = np.array(rf_curve["y_prob"])
            
            threshold = st.slider("Select Diagnostic Decision Threshold (cut-off probability):", 0.05, 0.95, 0.50, 0.05)
            
            # Recalculate predictions
            y_pred_custom = (y_prob_arr >= threshold).astype(int)
            
            # Metrics
            from sklearn.metrics import recall_score, precision_score, accuracy_score, f1_score, confusion_matrix
            rec_c = recall_score(y_test_arr, y_pred_custom, zero_division=0)
            prec_c = precision_score(y_test_arr, y_pred_custom, zero_division=0)
            acc_c = accuracy_score(y_test_arr, y_pred_custom)
            f1_c = f1_score(y_test_arr, y_pred_custom, zero_division=0)
            cm_c = confusion_matrix(y_test_arr, y_pred_custom)
            
            sc1, sc2 = st.columns([1, 1])
            with sc1:
                # Custom Confusion Matrix
                fig_cm_c = go.Figure(data=go.Heatmap(
                    z=cm_c,
                    x=["Predicted Normal (0)", "Predicted Hypothyroid (1)"],
                    y=["Actual Normal (0)", "Actual Hypothyroid (1)"],
                    colorscale="Greens",
                    text=cm_c,
                    texttemplate="%{text}",
                    showscale=False
                ))
                fig_cm_c.update_layout(
                    title=f"Confusion Matrix at Threshold {threshold:.2f}",
                    template="plotly_white",
                    height=260,
                    margin=dict(t=40, b=40, l=40, r=40)
                )
                st.plotly_chart(fig_cm_c, use_container_width=True)
                
            with sc2:
                st.markdown(f"#### Performance at Threshold `{threshold:.2f}`")
                st.write(f"* **Recall (Sensitivity):** `{rec_c:.2%}`  *(percentage of sick patients identified)*")
                st.write(f"* **Precision:** `{prec_c:.2%}`  *(percentage of positive alarms that are true)*")
                st.write(f"* **F1 Score:** `{f1_c:.2%}`")
                st.write(f"* **Overall Accuracy:** `{acc_c:.2%}`")
                
                # Clinical insight box based on threshold
                if threshold < 0.3:
                    st.success("🔎 **Screening Mode:** Highly sensitive. Excellent for early screening to catch all potential cases, although false positive rate is slightly higher.")
                elif threshold > 0.7:
                    st.warning("🎯 **Diagnostic Mode:** High specificity. Minimizes false alarms, ensuring only highly confident cases are diagnosed, at the cost of missing some mild cases.")
                else:
                    st.info("⚖ **Balanced Mode:** Standard balanced trade-off between recall and precision.")
        else:
            st.info("Additional test predictions data not loaded for threshold simulation.")

# ==========================================
# 4. HYPOTHROID RISK PREDICTOR PAGE
# ==========================================
elif page == "Hypothyroid Risk Predictor":
    st.markdown("<div class='main-title'>🩺 Hypothyroid Risk Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Interactive Diagnostic Assistant & Patient Evaluation Form</div>", unsafe_allow_html=True)
    
    st.markdown("### Patient Clinical Entry Form")
    
    # Split form layout into 3 columns
    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("##### 👥 Patient Demographics")
            age = st.slider("Patient Age (Years):", min_value=1, max_value=100, value=50)
            sex = st.selectbox("Patient Sex:", ["F", "M"])
            referral_source = st.selectbox(
                "Referral Source / Channel:",
                ["other", "SVI", "SVHC", "WEST", "STMW", "SVHD"]
            )
            
            st.markdown("##### 🧪 Optional Lab Assays")
            tsh_val = st.number_input("TSH Level (mIU/L) - Normal: 0.4-4.0", min_value=0.0, max_value=100.0, value=4.0, format="%.2f")
            t3_val = st.number_input("T3 Level (nmol/L) - Normal: 1.2-3.1", min_value=0.0, max_value=10.0, value=1.8, format="%.2f")
            
        with col2:
            st.markdown("##### 🧪 Thyroid Panel Results")
            tt4_val = st.number_input("TT4 Level (nmol/L) - Normal: 66-181", min_value=0.0, max_value=300.0, value=100.0, format="%.2f")
            t4u_val = st.number_input("T4U Level (ratio) - Normal: 0.78-1.26", min_value=0.0, max_value=2.0, value=1.0, format="%.2f")
            fti_val = st.number_input("FTI Level (index) - Normal: 70-150", min_value=0.0, max_value=300.0, value=105.0, format="%.2f")
            
            st.markdown("##### 🔬 Active Endocrine Flags")
            hypopituitary = st.checkbox("Hypopituitary Disease History")
            tumor = st.checkbox("Active Tumor or Adenoma")
            goitre = st.checkbox("Presence of Goitre / Swelling")
            
        with col3:
            st.markdown("##### 🏥 Medical History Flags")
            on_thyroxine = st.checkbox("Currently on Thyroxine Therapy")
            query_on_thyroxine = st.checkbox("Query on Thyroxine Intake")
            on_antithyroid_med = st.checkbox("On Antithyroid Medication")
            sick = st.checkbox("Patient is Clinically Sick")
            pregnant = st.checkbox("Patient is Pregnant")
            thyroid_surgery = st.checkbox("History of Thyroid Surgery")
            i131_treatment = st.checkbox("Received Radioiodine (I131) Treatment")
            query_hypothyroid = st.checkbox("Query Hypothyroid Symptoms")
            query_hyperthyroid = st.checkbox("Query Hyperthyroid Symptoms")
            lithium = st.checkbox("Taking Lithium Medication")
            psych = st.checkbox("Psychiatric Medical History")
            
        submit_btn = st.form_submit_button("Run AI Diagnostics Evaluation", use_container_width=True)
        
    if submit_btn:
        # Construct patient dictionary
        patient_data = {
            'age': float(age),
            'sex': sex,
            'on_thyroxine': on_thyroxine,
            'query_on_thyroxine': query_on_thyroxine,
            'on_antithyroid_medication': on_antithyroid_med,
            'sick': sick,
            'pregnant': pregnant,
            'thyroid_surgery': thyroid_surgery,
            'I131_treatment': i131_treatment,
            'query_hypothyroid': query_hypothyroid,
            'query_hyperthyroid': query_hyperthyroid,
            'lithium': lithium,
            'goitre': goitre,
            'tumor': tumor,
            'hypopituitary': hypopituitary,
            'psych': psych,
            'TSH': tsh_val,
            'T3': t3_val,
            'TT4': tt4_val,
            'T4U': t4u_val,
            'FTI': fti_val,
            'referral_source': referral_source
        }
        
        # Run prediction
        res = engine.predict(patient_data)
        
        # Save to SQLite database
        save_prediction(patient_data, res)
        
        # Store in session state for explainability and PDF downloads
        st.session_state.last_prediction = res
        st.session_state.last_patient = patient_data
        
    # Show prediction results if present
    if st.session_state.last_prediction is not None:
        st.markdown("### AI Diagnostic Diagnostic Outcome")
        res = st.session_state.last_prediction
        patient = st.session_state.last_patient
        
        c1, c2 = st.columns([2, 1])
        
        with c1:
            if res["prediction"] == 1:
                st.markdown(f"<div class='risk-box'><h3>{res['prediction_label']}</h3>Risk Level: <b>{res['risk_level']}</b> | Confidence Score: <b>{res['confidence']:.2%}</b></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='normal-box'><h3>{res['prediction_label']}</h3>Risk Level: <b>{res['risk_level']}</b> | Confidence Score: <b>{res['confidence']:.2%}</b></div>", unsafe_allow_html=True)
                
            # Risk gauge
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = res["probability"] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "AI Risk Probability Score (%)", 'font': {'size': 16}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkgreen"},
                    'bar': {'color': "#0F3B26"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#D1FAE5'},
                        {'range': [30, 70], 'color': '#FEF3C7'},
                        {'range': [70, 100], 'color': '#FEE2E2'}
                    ],
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=40, b=0, l=40, r=40))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        with c2:
            st.markdown("#### Clinical Documentation & Exports")
            # PDF Generation
            pdf_bytes = bytes(generate_pdf_report(patient, res))
            
            st.download_button(
                label="📥 Download Clinical PDF Report",
                data=pdf_bytes,
                file_name=f"ThyroScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
            
            st.success("Log added to history. You can view the Local Explanations on the 'Explainable AI (SHAP)' page.")

        # Display the lab values grid and clinical recommendation below the two-column gauge block
        st.markdown("### 📊 Clinical Hormone Panel & Assay Status")
        
        # Create 5 columns for the 5 continuous hormone measurements
        h_cols = st.columns(5)
        
        assays = [
            ("TSH", patient.get("TSH"), "0.4 - 4.0 mIU/L", "mIU/L"),
            ("T3", patient.get("T3"), "1.2 - 3.1 nmol/L", "nmol/L"),
            ("TT4", patient.get("TT4"), "66 - 181 nmol/L", "nmol/L"),
            ("T4U", patient.get("T4U"), "0.78 - 1.26 ratio", "ratio"),
            ("FTI", patient.get("FTI"), "70 - 150 index", "index")
        ]
        
        for idx, (name, val, ref, unit) in enumerate(assays):
            with h_cols[idx]:
                status = "Normal"
                color_class = "delta-positive"
                icon = "✅"
                
                if val is not None:
                    if name == "TSH":
                        if val > 4.0:
                            status = "High"
                            color_class = "delta-negative"
                            icon = "🔺"
                        elif val < 0.4:
                            status = "Low"
                            color_class = "delta-negative"
                            icon = "🔻"
                    elif name == "T3":
                        if val > 3.1:
                            status = "High"
                            color_class = "delta-negative"
                            icon = "🔺"
                        elif val < 1.2:
                            status = "Low"
                            color_class = "delta-negative"
                            icon = "🔻"
                    elif name == "TT4":
                        if val > 181.0:
                            status = "High"
                            color_class = "delta-negative"
                            icon = "🔺"
                        elif val < 66.0:
                            status = "Low"
                            color_class = "delta-negative"
                            icon = "🔻"
                    elif name == "T4U":
                        if val > 1.26:
                            status = "High"
                            color_class = "delta-negative"
                            icon = "🔺"
                        elif val < 0.78:
                            status = "Low"
                            color_class = "delta-negative"
                            icon = "🔻"
                    elif name == "FTI":
                        if val > 150.0:
                            status = "High"
                            color_class = "delta-negative"
                            icon = "🔺"
                        elif val < 70.0:
                            status = "Low"
                            color_class = "delta-negative"
                            icon = "🔻"
                else:
                    status = "Not Measured"
                    color_class = ""
                    icon = "⚪"
                
                val_display = f"{val:.2f} {unit}" if val is not None else "N/A"
                
                st.markdown(f"""
                <div class='metric-card' style='padding: 1rem; text-align: center;'>
                    <div class='metric-title' style='margin-bottom: 0.25rem;'>{name} Assay</div>
                    <div style='font-size: 1.15rem; font-weight: 700; color: var(--text-color);'>{val_display}</div>
                    <div class='metric-delta {color_class}' style='font-size: 0.8rem; margin-top: 0.5rem;'>
                        {icon} {status}<br>
                        <span style='color: #8D9EAE; font-size: 0.75rem;'>Ref: {ref}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        # Clinical Recommendation / Action Plan
        st.markdown("### 📋 Clinical Recommendation & Action Plan")
        pred = res["prediction"]
        risk_level = res["risk_level"]
        prob = res["probability"]
        
        if pred == 1:
            st.markdown(f"""
            <div style='background-color: #FEF2F2; border-left: 5px solid #EF4444; padding: 1.5rem; border-radius: 8px; color: #2D3748;'>
                <h4 style='color: #991B1B; margin-top: 0;'>⚠️ High Risk Action Plan (AI Diagnostic Outcome)</h4>
                <p>The patient exhibits clinical biochemistry indicators strongly consistent with <b>hypothyroidism</b> (Probability: <b>{prob:.2%}</b>).</p>
                <ul style='margin-bottom: 0;'>
                    <li><b>Urgent Referral:</b> Recommend booking a consult with a board-certified endocrinologist.</li>
                    <li><b>Confirmatory Testing:</b> Suggest repeating thyroid panel assays and checking for anti-thyroid peroxidase (anti-TPO) antibodies to verify autoimmune etiology (Hashimoto's thyroiditis).</li>
                    <li><b>Thyroid Therapy Assessment:</b> If confirmed, evaluate patient's eligibility for hormone replacement therapy (Levothyroxine).</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        elif risk_level == "Moderate Risk":
            st.markdown(f"""
            <div style='background-color: #FFFDF5; border-left: 5px solid #D97706; padding: 1.5rem; border-radius: 8px; color: #2D3748;'>
                <h4 style='color: #B45309; margin-top: 0;'>⚖️ Moderate/Borderline Risk Action Plan</h4>
                <p>The patient has borderline thyroid levels (Probability: <b>{prob:.2%}</b>). Although they fall in the normal range, mild signs of subclinical hypothyroidism may be present.</p>
                <ul style='margin-bottom: 0;'>
                    <li><b>Symptom Review:</b> Correlate laboratory results with clinical symptoms (e.g. chronic fatigue, unexplained weight gain, cold intolerance).</li>
                    <li><b>Active Surveillance:</b> Avoid immediate medication. Recommend a follow-up thyroid panel screening (TSH & Free T4) in 3 to 6 months to check for progression.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style='background-color: #ECFDF5; border-left: 5px solid #10B981; padding: 1.5rem; border-radius: 8px; color: #2D3748;'>
                <h4 style='color: #065F46; margin-top: 0;'>✅ Normal/Healthy Action Plan</h4>
                <p>The thyroid hormone levels and clinical indicators fall within normal clinical reference boundaries (Probability: <b>{prob:.2%}</b>).</p>
                <ul style='margin-bottom: 0;'>
                    <li><b>Routine Monitoring:</b> No clinical intervention required. Continue regular annual wellness screenings.</li>
                    <li><b>Symptomatic Check:</b> If patient experiences unexplained fatigue or weight changes, verify other endocrine pathways (e.g., Vitamin D, B12, or iron levels).</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# 5. EXPLAINABLE AI (SHAP) PAGE
# ==========================================
elif page == "Explainable AI (SHAP)":
    st.markdown("<div class='main-title'>🔍 Explainable AI (SHAP)</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Waterfall Feature Attributions and Individual Local Explanations</div>", unsafe_allow_html=True)
    
    if st.session_state.last_prediction is None:
        st.info("ℹ Please run a prediction on the 'Hypothyroid Risk Predictor' page first to see the SHAP explainability analysis.")
    else:
        patient = st.session_state.last_patient
        res = st.session_state.last_prediction
        
        st.markdown(f"#### Explaining Diagnostic Risk: `{res['risk_level']}` ({res['probability']:.2%} probability)")
        
        # Calculate SHAP values
        with st.spinner("Calculating SHAP feature attributions..."):
            shap_exp = engine.explain(patient)
            
        if shap_exp is None:
            st.error("SHAP explainability is only available for the Random Forest model.")
        else:
            # Matplotlib waterfall plot
            fig, ax = plt.subplots(figsize=(10, 5))
            shap.plots.waterfall(shap_exp, max_display=10, show=False)
            plt.title("SHAP Waterfall Feature Contribution Plot", fontsize=14, fontweight="bold", pad=20)
            plt.tight_layout()
            
            st.pyplot(fig)
            plt.close()
            
            st.markdown("### How to Read the SHAP Plot")
            st.write(
                "SHAP (SHapley Additive exPlanations) values decompose the model's prediction score into "
                "the additive contributions of each patient feature. "
            )
            st.write(
                "* **Base Value (E[f(X)])**: Represents the average prediction probability (approx. 7.84% positive) across the entire clinical training cohort."
            )
            st.write(
                "* **Red Bars (Positive Values)**: Indicate features that increased the patient's risk of hypothyroidism (e.g., elevated TSH levels, pregnant flag)."
            )
            st.write(
                "* **Blue Bars (Negative Values)**: Indicate features that decreased the patient's risk of hypothyroidism (e.g., normal range FTI, taking thyroxine medication)."
            )

# ==========================================
# 6. ABOUT / MLOPS MONITORING PAGE
# ==========================================
elif page == "About / MLOps Monitoring":
    st.markdown("<div class='main-title'>⚙ System About & MLOps</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>System Architecture, Historical Logs, and Real-time Model Monitoring</div>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["MLOps Monitoring Dashboard", "System Database Logs", "Architecture & Stack"])
    
    with tab1:
        st.markdown("### Live Model Performance & Shift Monitoring")
        stats = get_monitoring_stats()
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total System Inferences Logged", stats["total_predictions"])
        with c2:
            st.metric("Hypothyroidism Positivity Rate", f"{stats['positivity_rate']:.2f}%")
        with c3:
            st.metric("Cohort Mean TSH Level", f"{stats['tsh_stats']['avg']:.3f} mIU/L")
            
        # Draw risk category distribution bar plot
        dist = stats["risk_distribution"]
        fig_dist = px.bar(
            x=list(dist.keys()),
            y=list(dist.values()),
            labels={"x": "Risk Category", "y": "Patients Logged"},
            title="Real-time Patient Cohort Risk Classification Distribution",
            color=list(dist.keys()),
            color_discrete_map={"Low Risk": "#10B981", "Moderate Risk": "#FBBF24", "High Risk": "#EF4444"}
        )
        fig_dist.update_layout(template="plotly_white")
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with tab2:
        st.markdown("### Historical Runs & Logs Database")
        hist_df = get_history()
        
        if hist_df.empty:
            st.info("No prediction history logged yet.")
        else:
            st.dataframe(hist_df, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                # CSV Export button
                csv_bytes = hist_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📤 Export Database Logs to CSV",
                    data=csv_bytes,
                    file_name="ThyroScan_History.csv",
                    mime="text/csv"
                )
            with col2:
                # Clear database
                if st.button("🗑 Clear Prediction History Database", type="secondary"):
                    clear_history()
                    st.success("Database history cleared.")
                    st.rerun()
                    
            # Batch Prediction section
            st.markdown("---")
            st.markdown("### CSV Batch Diagnostic predictions")
            st.write("Upload a CSV file containing batch patient data (matching raw column schema) to generate predictions in bulk.")
            
            uploaded_file = st.file_uploader("Choose a clinical batch CSV file:", type=["csv"])
            if uploaded_file is not None:
                try:
                    df_upload = pd.read_csv(uploaded_file)
                    st.write("Loaded Data Preview:", df_upload.head(3))
                    
                    if st.button("Process Bulk Diagnostic predictions"):
                        df_res = batch_predict(df_upload, engine)
                        st.write("Batch Prediction Output:", df_res.head(5))
                        
                        # Export Batch Results
                        res_csv = df_res.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Batch Prediction Results CSV",
                            data=res_csv,
                            file_name="ThyroScan_Batch_Predictions.csv",
                            mime="text/csv"
                        )
                except Exception as e:
                    st.error(f"Error processing CSV: {e}")
                    
    with tab3:
        st.markdown("### System Architecture & Technical Specifications")
        st.write(
            "ThyroScan AI is built using a clean decoupling architecture of Python, Scikit-learn, and SQLite."
        )
        st.markdown("""
        #### Technical Stack
        * **Frontend & Presentation Layer:** Streamlit (with custom CSS style overrides)
        * **Visualisation:** Plotly Interactive Graphic Engine
        * **Model Backend:** Scikit-Learn Classifiers (Random Forest, Gradient Boosting, SVM, etc.)
        * **Explainable AI (XAI):** SHAP (Shapley Additive exPlanations) TreeExplainer
        * **Database Layer:** SQLite3 for persistent history logs
        * **Reporting Utility:** FPDF2 PDF document compilation engine
        """)
        
        st.markdown("#### Future Clinical Enhancements")
        st.write(
            "1. **Dynamic Model Re-training:** Periodic automatic model fitting triggered by dataset drift alarms."
        )
        st.write(
            "2. **DICOM Integration:** Allowing direct intake of ultrasound imagery alongside blood panels."
        )
