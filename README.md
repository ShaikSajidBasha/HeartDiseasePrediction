# Heart Disease Prediction System

An end-to-end Machine Learning web application and API for predicting the presence of heart disease using the UCI Cleveland dataset.

## 🚀 Features
- **Data Ingestion & Cleaning:** Downloads dataset, drops missing records, maps target labels to binary.
- **Exploratory Data Analysis (EDA):** Generates distribution and correlation heatmaps in `reports/figures/`.
- **Machine Learning Pipeline:** Implements a `scikit-learn` Pipeline (`StandardScaler` + `OneHotEncoder`) with hyperparameter tuning via `GridSearchCV` across `LogisticRegression` and `RandomForestClassifier`.
- **Evaluation:** Computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics.
- **Web UI & RESTful API:** Interactive web dashboard at `http://localhost:5000` and REST API endpoints (`/predict`, `/health`).
- **Dockerized:** Ready for containerized deployment.

---

## 🛠️ Setup & Installation

### Option A: Local Python Environment
1. **Clone the repository:**
   ```bash
   git clone https://github.com/ShaikSajidBasha/HeartDiseasePrediction.git
   cd HeartDiseasePrediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📊 Pipeline Workflow

### 1. Data Preprocessing & EDA
Download dataset and generate figures:
```bash
python src/preprocess.py
```

### 2. Model Training
Train and tune the best classification model:
```bash
python src/train.py
```

### 3. Model Evaluation
Evaluate the model on unseen test data:
```bash
python src/evaluate.py
```

---

## 🌐 Running the Web Application & API

Start the Flask server:
```bash
python src/app.py
```

- **Interactive Web Interface:** Open [http://localhost:5000](http://localhost:5000) in your browser.
- **Health Check:** `GET http://localhost:5000/health`
- **Prediction API:** `POST http://localhost:5000/predict`

### Test with Client Script:
```bash
python src/predict_client.py
```

### Example API Request (cURL):
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

---

## 🐳 Docker Deployment

Build and run using Docker:
```bash
docker build -t heart-disease-prediction .
docker run -p 5000:5000 heart-disease-prediction
```