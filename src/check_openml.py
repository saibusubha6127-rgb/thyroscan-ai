from sklearn.datasets import fetch_openml
import pandas as pd

try:
    print("Fetching hypothyroid dataset from OpenML (ID 57 or name 'hypothyroid')...")
    # Fetching by name 'hypothyroid' (corresponds to OpenML ID 57)
    dataset = fetch_openml('hypothyroid', version=1, as_frame=True, parser='auto')
    df = dataset.frame
    print("Successfully fetched from OpenML!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution:\n{df['binaryClass'].value_counts() if 'binaryClass' in df.columns else 'No binaryClass'}")
    
    # Save a copy as our raw data
    import os
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/hypothyroid.csv', index=False)
    print("Saved to data/hypothyroid.csv")
except Exception as e:
    print(f"Error fetching from OpenML: {e}")
