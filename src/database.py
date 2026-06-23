import os
import sqlite3
import json
import pandas as pd
from datetime import datetime

# Paths
SRC_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.dirname(SRC_DIR)
DB_PATH = os.path.join(BASE_DIR, "data", "thyroscan_history.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """
    Initializes the SQLite database and creates prediction history table.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create prediction history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            age REAL,
            sex TEXT,
            tsh REAL,
            t3 REAL,
            tt4 REAL,
            t4u REAL,
            fti REAL,
            referral_source TEXT,
            clinical_flags TEXT,
            risk_probability REAL,
            risk_level TEXT,
            prediction_label TEXT
        )
    """)
    
    conn.commit()
    conn.close()

def save_prediction(patient_data, results):
    """
    Saves a patient prediction and clinical inputs to prediction history.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Exclude numeric lab tests and demographic fields to group flags separately
    flag_keys = [
        'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication',
        'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment',
        'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
        'tumor', 'hypopituitary', 'psych'
    ]
    clinical_flags = {k: patient_data.get(k, False) for k in flag_keys}
    
    cursor.execute("""
        INSERT INTO predictions (
            timestamp, age, sex, tsh, t3, tt4, t4u, fti, referral_source,
            clinical_flags, risk_probability, risk_level, prediction_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        patient_data.get('age'),
        patient_data.get('sex'),
        patient_data.get('TSH'),
        patient_data.get('T3'),
        patient_data.get('TT4'),
        patient_data.get('T4U'),
        patient_data.get('FTI'),
        patient_data.get('referral_source', 'other'),
        json.dumps(clinical_flags),
        results.get('probability'),
        results.get('risk_level'),
        results.get('prediction_label')
    ))
    
    conn.commit()
    conn.close()

def get_history(limit=100):
    """
    Queries prediction history and returns a Pandas DataFrame.
    """
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
        
    conn = get_db_connection()
    query = f"SELECT * FROM predictions ORDER BY timestamp DESC LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def clear_history():
    """
    Clears all prediction logs.
    """
    if not os.path.exists(DB_PATH):
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()

def get_monitoring_stats():
    """
    Computes MLOps/monitoring metrics based on prediction logs.
    """
    if not os.path.exists(DB_PATH):
        return {
            "total_predictions": 0,
            "positivity_rate": 0.0,
            "avg_probability": 0.0,
            "risk_distribution": {"Low Risk": 0, "Moderate Risk": 0, "High Risk": 0},
            "age_stats": {"avg": 0.0, "min": 0.0, "max": 0.0},
            "tsh_stats": {"avg": 0.0}
        }
        
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    
    total = len(df)
    if total == 0:
        return {
            "total_predictions": 0,
            "positivity_rate": 0.0,
            "avg_probability": 0.0,
            "risk_distribution": {"Low Risk": 0, "Moderate Risk": 0, "High Risk": 0},
            "age_stats": {"avg": 0.0, "min": 0.0, "max": 0.0},
            "tsh_stats": {"avg": 0.0}
        }
        
    # Stats calculations
    high_risk_count = len(df[df['risk_level'] == 'High Risk'])
    positivity_rate = (high_risk_count / total) * 100.0
    avg_prob = df['risk_probability'].mean()
    
    risk_counts = df['risk_level'].value_counts()
    risk_dist = {
        "Low Risk": int(risk_counts.get("Low Risk", 0)),
        "Moderate Risk": int(risk_counts.get("Moderate Risk", 0)),
        "High Risk": int(risk_counts.get("High Risk", 0))
    }
    
    age_avg = df['age'].mean()
    age_min = df['age'].min()
    age_max = df['age'].max()
    
    tsh_avg = df['tsh'].dropna().mean() if 'tsh' in df.columns else 0.0
    
    return {
        "total_predictions": total,
        "positivity_rate": float(positivity_rate),
        "avg_probability": float(avg_prob),
        "risk_distribution": risk_dist,
        "age_stats": {"avg": float(age_avg), "min": float(age_min), "max": float(age_max)},
        "tsh_stats": {"avg": float(tsh_avg)}
    }

# Initialize database upon module import
init_db()
