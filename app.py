from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import numpy as np
import os
import json

app = Flask(__name__, static_folder='frontend')

MODEL_PATH = os.path.join(os.getcwd(), 'model.joblib')

# Try to load lung cancer model
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print('Loaded lung cancer model from', MODEL_PATH)
    except Exception as e:
        print('Error loading lung cancer model:', e)
else:
    print('No model.joblib found in working directory. Please run the notebook to create model.joblib.')

# Load heart disease models
heart_model = None
heart_scaler = None
heart_features = None

HEART_MODEL_PATH = os.path.join('frontend', 'models', 'heart_disease_model.sav')
HEART_SCALER_PATH = os.path.join('frontend', 'models', 'heart_disease_scaler.sav')
HEART_FEATURES_PATH = os.path.join('frontend', 'models', 'heart_disease_features.json')

if os.path.exists(HEART_MODEL_PATH):
    try:
        heart_model = joblib.load(HEART_MODEL_PATH)
        print('Loaded heart disease model from', HEART_MODEL_PATH)
    except Exception as e:
        print('Error loading heart disease model:', e)
else:
    print('No heart disease model found.')

if os.path.exists(HEART_SCALER_PATH):
    try:
        heart_scaler = joblib.load(HEART_SCALER_PATH)
        print('Loaded heart disease scaler from', HEART_SCALER_PATH)
    except Exception as e:
        print('Error loading heart disease scaler:', e)

if os.path.exists(HEART_FEATURES_PATH):
    try:
        with open(HEART_FEATURES_PATH, 'r') as f:
            heart_features = json.load(f)
        print('Loaded heart disease features:', heart_features)
    except Exception as e:
        print('Error loading heart disease features:', e)

def encode_data(data):
    """Encode incoming data to match training format"""
    # Load the training dataset to get the exact column order
    train_df = pd.read_csv('Frontend/data/lung_cancer.csv')
    X_train = train_df.drop('LUNG_CANCER', axis=1)
    
    # Get the exact column order from training data
    feature_order = X_train.columns.tolist()
    
    # Create a DataFrame with a single row filled with 0s
    df = pd.DataFrame([[0]*len(feature_order)], columns=feature_order)
    
    # Apply same encoding as training
    from sklearn.preprocessing import LabelEncoder
    
    # Fill in the values from incoming data
    for col in feature_order:
        if col in data:
            value = data[col]
            
            # Skip None values
            if value is None or str(value).strip() == '':
                if X_train[col].dtype == object:
                    df.loc[0, col] = 0
                else:
                    df.loc[0, col] = 0.0
                continue
            
            # Check if column needs encoding
            if X_train[col].dtype == object:
                # Encode categorical columns using LabelEncoder
                le = LabelEncoder()
                # Fit on training data
                le.fit(X_train[col].astype(str))
                # Transform the incoming value
                try:
                    encoded_value = le.transform([str(value)])[0]
                    df.loc[0, col] = encoded_value
                except ValueError:
                    # If value not seen during training, use default
                    df.loc[0, col] = 0
            else:
                # Numeric column, use value directly
                try:
                    df.loc[0, col] = float(value)
                except (ValueError, TypeError):
                    df.loc[0, col] = 0.0
        else:
            # Missing column, use 0
            if X_train[col].dtype == object:
                df.loc[0, col] = 0
            else:
                df.loc[0, col] = 0.0
    
    return df

@app.route('/')
def home():
    return send_from_directory('frontend', 'home.html')

@app.route('/predictor')
def predictor():
    return send_from_directory('frontend', 'index.html')

@app.route('/heart-disease')
def heart_disease():
    return send_from_directory('frontend', 'heart_disease.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not available. Please generate model.joblib from the notebook.'}), 500
    data = request.get_json()
    try:
        # Encode the data to match training format
        df = encode_data(data)
        
        # Ensure columns are in the exact same order as training
        train_df = pd.read_csv('Frontend/data/lung_cancer.csv')
        X_train = train_df.drop('LUNG_CANCER', axis=1)
        df = df[X_train.columns]
        
        pred = model.predict(df)[0]
        
        # Get probability if available
        proba = None
        if hasattr(model, 'predict_proba'):
            proba = float(model.predict_proba(df)[0,1])
        elif hasattr(model, 'named_steps') and 'model' in model.named_steps and hasattr(model.named_steps['model'], 'predict_proba'):
            proba = float(model.named_steps['model'].predict_proba(df)[0,1])
        
        # Decode prediction
        mapping = {0: 'NO', 1: 'YES'}
        prediction_label = mapping.get(pred, 'UNKNOWN')
        
        return jsonify({
            'prediction': prediction_label,
            'prediction_code': int(pred),
            'probability': proba
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/predict-heart-disease', methods=['POST'])
def predict_heart_disease():
    if heart_model is None:
        return jsonify({'error': 'Heart disease model not available.'}), 500
    
    data = request.get_json()
    try:
        # Create DataFrame with the correct feature order
        if heart_features is None:
            return jsonify({'error': 'Heart disease features not loaded.'}), 500
        
        # Create a DataFrame with features in the correct order
        df = pd.DataFrame([data], columns=heart_features)
        
        # Scale the features if scaler is available
        if heart_scaler is not None:
            df_scaled = heart_scaler.transform(df)
        else:
            df_scaled = df.values
        
        # Make prediction
        pred = heart_model.predict(df_scaled)[0]
        
        # Get probability if available
        proba = None
        if hasattr(heart_model, 'predict_proba'):
            proba = float(heart_model.predict_proba(df_scaled)[0, 1])
        
        return jsonify({
            'prediction': int(pred),
            'probability': proba
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
