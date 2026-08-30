import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_data, download_data

PROCESSED_DATA_PATH = "data/processed/heart_clean.csv"
FIGURES_PATH = "reports/figures"

def clean_data(df):
    """Handles missing values and formats the target variable."""
    # Drop rows with missing values (only ~6 rows in this dataset)
    df = df.dropna().reset_index(drop=True)
    
    # Convert multi-class target to binary (0 = no disease, 1 = disease)
    df['target'] = (df['target'] > 0).astype(int)
    return df

def generate_eda(df):
    """Generates basic EDA plots and saves them."""
    os.makedirs(FIGURES_PATH, exist_ok=True)
    
    # 1. Distribution of Target
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='target')
    plt.title('Target Distribution')
    plt.savefig(f"{FIGURES_PATH}/target_distribution.png")
    plt.close()
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(12,8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(f"{FIGURES_PATH}/correlation_heatmap.png")
    plt.close()

    # 3. Distributions of important features
    features = ['age', 'chol', 'thalach', 'trestbps']
    df[features].hist(bins=15, figsize=(10, 8), layout=(2, 2))
    plt.suptitle("Distributions of Important Features")
    plt.savefig(f"{FIGURES_PATH}/feature_distributions.png")
    plt.close()
    print(f"EDA plots saved to {FIGURES_PATH}")

if __name__ == "__main__":
    download_data()
    df = load_data()
    df_clean = clean_data(df)
    
    generate_eda(df_clean)
    
    os.makedirs("data/processed", exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned data saved to {PROCESSED_DATA_PATH}")