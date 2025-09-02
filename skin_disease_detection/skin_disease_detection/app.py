from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import os

# Disable oneDNN optimizations for compatibility
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = load_model("model/skin_disease_classifier_model.h5")

# Define the disease class names
class_names = [
    "Cellulitis", "Impetigo", "Athelete-Foot", "Nail-Fungus", 
    "Ringworm", "Cutaneous-larva-migrans", "Chickenpox", "Shingles"
]

# Preprocess uploaded image
def preprocess_image(img, target_size):
    img = img.convert("RGB")  # Ensure image has 3 channels
    img = img.resize(target_size)
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img

# Route for home page (upload + prediction)
@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            image = Image.open(file.stream)
            processed_image = preprocess_image(image, target_size=(150, 150))

            # Perform prediction
            prediction = model.predict(processed_image)
            predicted_class = class_names[np.argmax(prediction)]
            confidence = round(100 * np.max(prediction), 2)

            # Save image for display
            image_name = "uploaded_image.jpg"
            image.save(f"static/{image_name}")

            return render_template("result.html", predicted_class=predicted_class, confidence=confidence, image_name=image_name)

    return render_template("index.html")

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
