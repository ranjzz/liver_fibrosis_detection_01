# app.py
from flask import Flask, request, render_template
from PIL import Image
import torch
from torchvision import transforms
import os
import random

# ====== CONFIG ======
CLASSES = ['F0', 'F1', 'F2', 'F3', 'F4']

# ====== FLASK APP ======
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def transform_image(image):
    """Dummy transform - no real model used"""
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    return preprocess(image).unsqueeze(0)

def get_prediction(image):
    """Dummy prediction: randomly choose a class"""
    return random.choice(CLASSES)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded", 400
        file = request.files['file']
        if file.filename == '':
            return "No selected file", 400
        image = Image.open(file.stream).convert('RGB')
        prediction = get_prediction(image)
    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
