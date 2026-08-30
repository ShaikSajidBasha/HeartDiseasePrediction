import os
import requests
import pandas as pd

RAW_DATA_PATH = "data/raw/processed.cleveland.data"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

def download_data():
    """Downloads the UCI Cleveland dataset if it doesn't exist."""
    os.makedirs("data/raw", exist_ok=True)
    if not os.path.exists(RAW_DATA_PATH):
        print("Downloading dataset...")
        response = requests.get(DATA_URL)
        with open(RAW_DATA_PATH, "wb") as f:
            f.write(response.content)
        print("Download complete.")
    else:
        print("Dataset already exists.")

def load_data():
    """Loads dataset into a Pandas DataFrame."""
    colnames = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
                "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    df = pd.read_csv(RAW_DATA_PATH, header=None, names=colnames, na_values='?')
    return df

if __name__ == "__main__":
    download_data()
    df = load_data()
    print(f"Data shape: {df.shape}")