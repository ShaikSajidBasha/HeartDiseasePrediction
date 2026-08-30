import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

PROCESSED_DATA_PATH = "data/processed/heart_clean.csv"
MODEL_PATH = "models/heart_model.joblib"

def get_preprocessor():
    """Builds the column transformer for preprocessing features."""
    numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    return preprocessor

def train_model():
    # Load processed data
    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Build Pipeline
    preprocessor = get_preprocessor()
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])
    
    # Hyperparameter tuning using GridSearchCV
    param_grid = [
        {
            'classifier': [RandomForestClassifier(random_state=42)],
            'classifier__n_estimators': [50, 100],
            'classifier__max_depth': [None, 5, 10]
        },
        {
            'classifier': [LogisticRegression(max_iter=1000, random_state=42)],
            'classifier__C': [0.1, 1.0, 10.0]
        }
    ]
    
    print("Training and tuning model. This may take a moment...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best model selected: {best_model.named_steps['classifier']}")
    
    # Save the model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    
    # Save test data for evaluate.py
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()