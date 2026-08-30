import requests
import json

# URL of the local Flask API
url = "http://localhost:5000/predict"

# Sample patient data (matching Cleveland dataset feature names)
sample_patient = {
    "age": 63.0,
    "sex": 1.0,
    "cp": 1.0,
    "trestbps": 145.0,
    "chol": 233.0,
    "fbs": 1.0,
    "restecg": 2.0,
    "thalach": 150.0,
    "exang": 0.0,
    "oldpeak": 2.3,
    "slope": 3.0,
    "ca": 0.0,
    "thal": 6.0
}

if __name__ == "__main__":
    print(f"Sending POST request to {url}...\n")
    headers = {"Content-Type": "application/json"}
    
    response = requests.post(url, data=json.dumps(sample_patient), headers=headers)
    
    if response.status_code == 200:
        print("Success! Prediction Response:")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"Error {response.status_code}: {response.text}")