from flask import Flask, render_template, request, redirect, url_for
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

# Flask app setup
app = Flask(__name__)

# Config
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load your trained model
MODEL_PATH = 'model/cnn_model.h5'  # make sure your model is saved here
model = load_model(MODEL_PATH)

# Helper: check allowed file types
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Home Page
@app.route('/')
def home():
    return render_template('index.html')

# About Page
@app.route('/about')
def about():
    return render_template('about.html')

# Upload Page
@app.route('/upload')
def upload_page():
    return render_template('upload.html')

# Predict Route
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(request.url)

    file = request.files['image']

    if file.filename == '':
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess image for model
        # IMPORTANT: model expects 128x128 grayscale images
        img = load_img(filepath, color_mode='grayscale', target_size=(128, 128))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0  # normalize

        # Prediction
        prediction = model.predict(img_array)
        # Assuming binary classification: prediction[0][0] = probability of tumor
        result = 'Tumor' if prediction[0][0] > 0.5 else 'Healthy'

        return render_template('result.html', result=result, filename=filename)
    else:
        return "Invalid file type"
# Contact Page
@app.route('/contact')
def contact():
    return render_template('contact.html')
@app.route('/faq')
def faq():
    return render_template('faq.html')

@app.route('/history')
def history():
    return render_template('history.html')

if __name__ == "__main__":
    app.run(debug=True)