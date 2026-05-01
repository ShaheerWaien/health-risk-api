# ================================================================
#  api.py — Flask REST API for Health Risk Prediction
#  FYP: Smart Remote Health Monitoring System — CUST Islamabad
#
#  SETUP:
#    pip install flask joblib pandas scikit-learn
#
#  RUN LOCALLY:
#    python api.py
#    → runs at http://localhost:5000
#
#  DEPLOY FREE:
#    Railway.app or Render.com — push this file + model files
#
#  FILES NEEDED IN SAME FOLDER:
#    health_risk_model.pkl
#    label_encoder.pkl
# ================================================================

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
MODEL_URL = "https://drive.google.com/uc?export=download&id=12UGpRpwUytdxgypAR_7b0SAAOtka1HjM"
# Load model once at startup
model = joblib.load('health_risk_model.pkl')
le    = joblib.load('label_encoder.pkl')

FEATURES = [
    'Age',
    'Heart Rate',
    'Systolic Blood Pressure',
    'Diastolic Blood Pressure',
    'BMI',
]

ALERTS = {
    'Normal': {
        'title':   'All Good',
        'message': 'Vitals are within a healthy range.',
        'color':   '#10B981',
        'notify':  False
    },
    'Warning': {
        'title':   'Warning: Vitals Elevated',
        'message': 'Your BP or heart rate is elevated. Please rest and monitor.',
        'color':   '#F59E0B',
        'notify':  True
    },
    'Critical': {
        'title':   'Critical: Seek Help Now',
        'message': 'Dangerous reading detected! Contact a doctor immediately.',
        'color':   '#EF4444',
        'notify':  True
    },
}

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body (JSON):
    {
        "age":          70,
        "heart_rate":   88,
        "systolic_bp":  130,
        "diastolic_bp": 84,
        "weight":       80,
        "height":       1.70
    }
    Returns:
    {
        "risk_level":    "Warning",
        "confidence":    87.3,
        "probabilities": {"Critical": 5.1, "Normal": 7.6, "Warning": 87.3},
        "alert_title":   "Warning: Vitals Elevated",
        "alert_message": "...",
        "alert_color":   "#F59E0B",
        "should_notify": true
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON body provided'}), 400

        # Required fields
        required = ['age', 'heart_rate', 'systolic_bp', 'diastolic_bp', 'weight', 'height']
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        age    = float(data['age'])
        hr     = float(data['heart_rate'])
        sbp    = float(data['systolic_bp'])
        dbp    = float(data['diastolic_bp'])
        weight = float(data['weight'])
        height = float(data['height'])

        # Auto-compute BMI from weight and height
        if height <= 0:
            return jsonify({'error': 'Height must be greater than 0'}), 400
        bmi = weight / (height ** 2)

        # Build input dataframe
        inp = pd.DataFrame([{
            'Age':                      age,
            'Heart Rate':               hr,
            'Systolic Blood Pressure':  sbp,
            'Diastolic Blood Pressure': dbp,
            'BMI':                      bmi,
        }])

        # Predict
        pred       = model.predict(inp)[0]
        proba      = model.predict_proba(inp)[0]
        risk_level = le.inverse_transform([pred])[0]
        confidence = round(float(max(proba)) * 100, 1)
        prob_dict  = {
            le.classes_[i]: round(float(proba[i]) * 100, 1)
            for i in range(len(le.classes_))
        }

        alert = ALERTS[risk_level]

        return jsonify({
            'risk_level':    risk_level,
            'confidence':    confidence,
            'probabilities': prob_dict,
            'bmi_computed':  round(bmi, 2),
            'alert_title':   alert['title'],
            'alert_message': alert['message'],
            'alert_color':   alert['color'],
            'should_notify': alert['notify'],
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status':  'ok',
        'model':   'Extra Trees',
        'classes': list(le.classes_),
    })


if __name__ == '__main__':
    print("Starting Health Risk API...")
    print("Endpoint: POST http://localhost:5000/predict")
    app.run(debug=False, host='0.0.0.0', port=5000)
