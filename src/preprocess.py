import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

class ThyroidPreprocessor:
    """
    Custom preprocessor class for ThyroScan AI to handle data cleaning,
    missing values, scaling, and feature encoding.
    """
    def __init__(self):
        # Numerical features
        self.num_cols = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']
        # Binary features (categorical columns with 't' and 'f' values)
        self.bin_cols = [
            'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication',
            'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment',
            'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
            'tumor', 'hypopituitary', 'psych', 'TSH_measured', 'T3_measured',
            'TT4_measured', 'T4U_measured', 'FTI_measured'
        ]
        self.sex_col = 'sex'
        self.ref_col = 'referral_source'
        
        # Encoders and Imputers
        self.num_imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.sex_imputer = SimpleImputer(strategy='most_frequent')
        self.bin_imputer = SimpleImputer(strategy='most_frequent')
        self.ref_imputer = SimpleImputer(strategy='most_frequent')
        self.ref_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
        self.feature_names = None
        
    def fit(self, X, y=None):
        X = X.copy()
        
        # 1. Fit numerical columns (handle age outlier 455.0)
        X_num = X[self.num_cols].copy()
        # Convert to numeric first to ensure no string representation issues
        for col in self.num_cols:
            X_num[col] = pd.to_numeric(X_num[col], errors='coerce')
            
        if 'age' in X_num.columns:
            # Replace age outliers with NaN to let the imputer handle them
            X_num.loc[X_num['age'] > 100, 'age'] = np.nan
            
        self.num_imputer.fit(X_num)
        X_num_imp = self.num_imputer.transform(X_num)
        self.scaler.fit(X_num_imp)
        
        # 2. Fit sex imputer
        X_sex = X[[self.sex_col]].copy()
        self.sex_imputer.fit(X_sex)
        
        # 3. Fit binary imputer
        X_bin = X[self.bin_cols].copy()
        self.bin_imputer.fit(X_bin)
        
        # 4. Fit referral source imputer and encoder
        X_ref = X[[self.ref_col]].copy()
        self.ref_imputer.fit(X_ref)
        X_ref_imp = self.ref_imputer.transform(X_ref)
        self.ref_encoder.fit(X_ref_imp)
        
        # Store feature names for model explanation / SHAP
        ref_encoded_names = list(self.ref_encoder.get_feature_names_out([self.ref_col]))
        self.feature_names = self.num_cols + [self.sex_col] + self.bin_cols + ref_encoded_names
        return self
        
    def transform(self, X):
        X = X.copy()
        
        # 1. Transform numerical features
        X_num = X[self.num_cols].copy()
        for col in self.num_cols:
            X_num[col] = pd.to_numeric(X_num[col], errors='coerce')
        if 'age' in X_num.columns:
            X_num.loc[X_num['age'] > 100, 'age'] = np.nan
        X_num_imp = self.num_imputer.transform(X_num)
        X_num_scaled = self.scaler.transform(X_num_imp)
        
        # 2. Transform sex ('F' -> 0, 'M' -> 1)
        X_sex = X[[self.sex_col]].copy()
        X_sex_imp = self.sex_imputer.transform(X_sex)
        X_sex_encoded = np.where(X_sex_imp == 'M', 1, 0).reshape(-1, 1)
        
        # 3. Transform binary features ('t' -> 1, 'f' -> 0)
        X_bin = X[self.bin_cols].copy()
        X_bin_imp = self.bin_imputer.transform(X_bin)
        X_bin_encoded = np.where(X_bin_imp == 't', 1, 0)
        
        # 4. Transform referral source
        X_ref = X[[self.ref_col]].copy()
        X_ref_imp = self.ref_imputer.transform(X_ref)
        X_ref_encoded = self.ref_encoder.transform(X_ref_imp)
        
        # Combine all processed features
        X_preprocessed = np.hstack([X_num_scaled, X_sex_encoded, X_bin_encoded, X_ref_encoded])
        return X_preprocessed
        
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

def clean_raw_data(data_path_or_df):
    """
    Cleans raw dataset, maps classes, drops TBG columns, and drops duplicates.
    Accepts either a string file path or a pandas DataFrame directly.
    """
    if isinstance(data_path_or_df, pd.DataFrame):
        df = data_path_or_df.copy()
    else:
        df = pd.read_csv(data_path_or_df)
    
    # 1. Drop duplicates
    df = df.drop_duplicates()
    
    # 2. Replace "?" with NaN (usually openml loader converts it, but just in case)
    df = df.replace('?', np.nan)
    
    # 3. Drop TBG and TBG measured
    tbg_cols = ['TBG', 'TBG_measured']
    df = df.drop(columns=[col for col in tbg_cols if col in df.columns], errors='ignore')
    
    # 4. Map Target: binaryClass (1 if hypothyroid, 0 if negative)
    if 'Class' in df.columns:
        df['binaryClass'] = df['Class'].apply(lambda x: 1 if 'hypothyroid' in str(x) else 0)
        df = df.drop(columns=['Class'])
        
    return df
