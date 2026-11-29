from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import cv2
import os

app = Flask(__name__)

# Define paths for the model and label mapping
MODEL_PATH = 'plant_disease_rf_model.pkl'
LABELS_PATH = 'label_mapping.pkl'

# Load assets safely
try:
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        rf_model = joblib.load(MODEL_PATH)
        label_mapping = joblib.load(LABELS_PATH)
        print("Flask Server: Model and Label mapping loaded successfully.")
    else:
        rf_model = None
        label_mapping = None
        print("Flask Server Warning: Model or Label mapping file not found!")
except Exception as e:
    rf_model = None
    label_mapping = None
    print(f"Flask Server Error loading assets: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if rf_model is None:
        return jsonify({
            'status': 'error',
            'message': 'Model assets are not loaded on the server side.'
        }), 500

    # Check if image file is uploaded
    if 'file' not in request.files:
        return jsonify({
            'status': 'error',
            'message': 'No image file uploaded.'
        }), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({
            'status': 'error',
            'message': 'No selected image file.'
        }), 400

    try:
        # Read image from stream directly into OpenCV format
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({
                'status': 'error',
                'message': 'Invalid image file or format.'
            }), 400

        # Convert image to HSV space
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Segment healthy leaf and disease using the defined OpenCV parameters
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(img_hsv, lower_green, upper_green)

        lower_disease = np.array([10, 30, 30])
        upper_disease = np.array([30, 255, 200])
        disease_mask = cv2.inRange(img_hsv, lower_disease, upper_disease)

        # Calculate areas
        total_leaf_pixels = np.sum(green_mask > 0) + np.sum(disease_mask > 0)
        disease_pixels = np.sum(disease_mask > 0)

        if total_leaf_pixels > 0:
            severity = float((disease_pixels / total_leaf_pixels) * 100)
        else:
            severity = 0.0

        # Extract Mean HSV values of the combined leaf region
        combined_mask = cv2.bitwise_or(green_mask, disease_mask)
        mean_hsv = cv2.mean(img_hsv, mask=combined_mask)[:3]

        hue = float(mean_hsv[0])
        sat = float(mean_hsv[1])
        val = float(mean_hsv[2])

        # Predict severity class using our ML model
        features = np.array([[hue, sat, val, severity]])
        prediction = rf_model.predict(features)[0]

        return jsonify({
            'status': 'success',
            'prediction': str(prediction),
            'extracted_features': {
                'mean_hue': round(hue, 2),
                'mean_saturation': round(sat, 2),
                'mean_value': round(val, 2),
                'severity_percentage': round(severity, 2)
            }
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Server Error: {str(e)}'
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
