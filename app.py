# app.py
from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import io
import base64
import joblib

app = Flask(__name__)
model = joblib.load(r"C:\Users\80888\Hand Digit Detection using SVM\digits_model.pkl")  # Load the trained model

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    image_data = data['image'].split(',')[1]
    img_bytes = io.BytesIO(base64.b64decode(image_data))
    img = Image.open(img_bytes).convert('L')

    # Invert colors (so strokes are white on black like sklearn digits)
    img = Image.eval(img, lambda x: 255 - x)

    # Resize to 8x8
    img = img.resize((8, 8), Image.LANCZOS)

    # Convert to numpy array
    img_data = np.array(img)

    # Scale pixels to 0–16 like sklearn digits
    img_data = (img_data / 255.0) * 16

    # Flatten
    img_data = img_data.flatten().reshape(1, -1)

    prediction = model.predict(img_data)[0]
    return jsonify({'prediction': int(prediction)})


if __name__ == "__main__":
    app.run(debug=True)
