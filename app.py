from flask import Flask, request, render_template
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Load model
model = load_model("crop_disease_model.h5")

# Correct class names (15 classes)
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    # Save image
    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    # Preprocess image (MUST match training size)
    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    prediction = model.predict(img_array)
    index = np.argmax(prediction)

    # Safety check (prevents crash)
    if index >= len(class_names):
        return "Error: Class mismatch. Check model and class_names."

    result = class_names[index]

    # Format result properly
    if "___" in result:
        result = result.split("___")[-1]
    else:
        result = result.split("_", 1)[-1]

    result = result.replace("_", " ")
    result = result.title()

    if "healthy" in result.lower():
        result = "Healthy Plant"
    else:
        result = result + " disease"

    # Confidence
    confidence = round(np.max(prediction) * 100, 2)

    return render_template('index.html', prediction=result, confidence=confidence)


# Run app
if __name__ == '__main__':
    app.run(debug=True)