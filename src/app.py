import os
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
MODEL_PATH = os.path.join(BASE_DIR, "models", "heart_model.joblib")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# Load model upon app startup
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"Warning: Model not found at {MODEL_PATH}. Train the model first.")
    model = None

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded"}), 500
        
    try:
        # Parse JSON request
        data = request.get_json(force=True)
        # Convert dictionary to DataFrame (expects a list of records or a single record)
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
            
        # Predict
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)[:, 1]
        
        response = {
            "predicted_class": int(predictions[0]),
            "predicted_proba": float(probabilities[0]),
            "input_features": data
        }
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "Healthy"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)