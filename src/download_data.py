import os
import pandas as pd
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DATA_PATH = os.path.join(DATA_DIR, "hypothyroid.csv")
DATA_URL = "https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/hypothyroid.csv"

def download_dataset():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created data directory at: {DATA_DIR}")
        
    print(f"Downloading dataset from: {DATA_URL}")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print(f"Dataset successfully saved to: {DATA_PATH}")
        
        # Load and verify
        df = pd.read_csv(DATA_PATH)
        print(f"Dataset loaded successfully.")
        print(f"Shape: {df.shape}")
        print(f"Target column distribution:\n{df.iloc[:, 0].value_counts() if df.shape[1] > 0 else 'No columns'}")
        print(f"Columns:\n{list(df.columns)}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    download_dataset()
