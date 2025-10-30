# Health Predictor Web App (Lung Cancer + Heart Disease)

A Flask web app to run ML predictions for:
- Lung Cancer risk (YES/NO)
- Heart Disease presence (0/1)

Includes training notebooks, a simple frontend, and a Flask backend.

## Tech Stack
- Python 3.10+ (Windows)
- Flask
- scikit-learn, pandas, numpy, matplotlib, seaborn
- joblib

## Repository Contents
- app.py — Flask backend (expects model.joblib in project root)
- frontend/index.html — Basic UI wired to the backend
- requirements.txt — Python dependencies
- 05_Lung_Cancer_Prediction_saved.ipynb — Train/evaluate/save Lung model
- 03_Heart_Disease_Prediction.ipynb — Train/evaluate/save Heart model
- Frontend/data/ — Place CSV datasets here (see below)
- Frontend/models/ — Saved model artifacts (created by notebooks)

Note on paths: notebooks save to “./Frontend/...”; dataset load for heart uses “./frontend/...”. On Windows this casing is fine. If deploying on Linux, keep folder names consistent.

## Quick Start (Run Existing App)
1) Create and activate a virtual environment (Windows CMD or PowerShell):
```
python -m venv .venv
.venv\Scripts\activate
```

2) Install dependencies:
```
pip install -r requirements.txt
```

3) Ensure there is a trained model at project root:
- Run the lung cancer notebook (see “Train Models”) — it includes a helper cell that saves model.joblib to root.
- Alternatively, copy your trained pipeline to:
```
model.joblib
```

4) Start the server:
```
python app.py
```

5) Open the UI:
- http://localhost:5000

## Data
Place datasets here:
- Lung cancer CSV: `./Frontend/data/lung_cancer.csv`
- Heart disease CSV: `./Frontend/data/heart.csv`

Expected columns (from notebooks):
- Lung: GENDER, AGE, SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, CHRONIC_DISEASE, FATIGUE, ALLERGY, WHEEZING, ALCOHOL_CONSUMING, COUGHING, SHORTNESS_OF_BREATH, SWALLOWING_DIFFICULTY, CHEST_PAIN, LUNG_CANCER
- Heart: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target

## Train Models

### Lung Cancer (05_Lung_Cancer_Prediction_saved.ipynb)
1) Open the notebook and run all cells.
2) What it does:
   - Loads dataset from `./Frontend/data/lung_cancer.csv`
   - Label-encodes categorical features; splits (80/20, stratified)
   - Trains Random Forest and Gradient Boosting; selects best by test accuracy
   - Evaluates with classification report, confusion matrix, ROC (if available)
   - Saves artifacts to:
     - `./Frontend/models/lung_cancer_model.sav`
     - `./Frontend/models/lung_cancer_encoders.sav`
     - `./Frontend/models/lung_cancer_target_encoder.sav`
   - Helper cell also tries to save a fitted estimator to:
     - `./model.joblib` (used by app.py)

3) For deployment with app.py:
   - Prefer saving an end-to-end pipeline to `model.joblib` so preprocessing is included.
   - If you only save a raw estimator, ensure the backend applies the same encoders as in training.

### Heart Disease (03_Heart_Disease_Prediction.ipynb)
1) Ensure dataset exists at `./frontend/data/heart.csv` (or update the path in the notebook).
2) Run all cells.
3) What it does:
   - Fills missing values (median), splits (80/20, stratified)
   - Standardizes features with `StandardScaler`
   - Trains Logistic Regression, Random Forest, SVM (RBF), Gradient Boosting; selects best by test accuracy
   - Evaluates with classification report, confusion matrix, ROC-AUC
   - Saves artifacts to:
     - `./Frontend/models/heart_disease_model.sav`
     - `./Frontend/models/heart_disease_scaler.sav`
     - `./Frontend/models/heart_disease_features.json`

4) Integration:
   - The base app.py loads `model.joblib`. To add heart disease to the web app, extend the backend to also load the heart model + scaler and add a new route (e.g., `/predict-heart`). Keep the same UI styling.

## API (Base App)
The shipped UI calls the backend’s predict route. If you post JSON directly:
- Endpoint: likely `POST /predict` (see app.py)
- Body: keys must match the training columns used by your saved pipeline.
- Recommendation: save the entire preprocessing + model as a single pipeline in `model.joblib` to avoid mismatches.

Example payload (Lung) — adjust to your pipeline’s expected schema:
```json
{
  "GENDER": "Male",
  "AGE": 58,
  "SMOKING": "Yes",
  "YELLOW_FINGERS": "No",
  "ANXIETY": "Yes",
  "PEER_PRESSURE": "No",
  "CHRONIC_DISEASE": "No",
  "FATIGUE": "Yes",
  "ALLERGY": "No",
  "WHEEZING": "Yes",
  "ALCOHOL_CONSUMING": "No",
  "COUGHING": "Yes",
  "SHORTNESS_OF_BREATH": "Yes",
  "SWALLOWING_DIFFICULTY": "No",
  "CHEST_PAIN": "Yes"
}
```

## Adding Heart Disease Predictor to the Web App (Optional)
- Load `heart_disease_model.sav` + `heart_disease_scaler.sav` in app.py.
- Add a form page similar to `frontend/index.html` for heart inputs (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal).
- New route ideas:
  - GET `/heart-disease` — returns the heart predictor page
  - POST `/predict-heart` — accepts JSON, applies scaler, predicts with heart model
- Keep navbar links to Home, Lung, Heart for consistent styling.

## Poster Tips
- Report: Accuracy, Precision, Recall (Sensitivity), F1, ROC-AUC.
- Show confusion matrix (counts and normalized).
- Include top-5 features if using tree-based best model.
- Note limitations: single hold-out split, no calibration, potential class imbalance.

## Troubleshooting
- “model.joblib not found”: Run the lung notebook; confirm the helper cell created `model.joblib` at repo root.
- Port in use: change Flask port or stop other processes using 5000.
- Case sensitivity: unify “Frontend” vs “frontend” if deploying to Linux.
- Version issues: re-create venv and reinstall via requirements.txt.

## License
For internal/educational use unless otherwise specified.