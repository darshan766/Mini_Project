from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model
model = tf.keras.models.load_model("pea_disease_model.keras")

classes = ['DOWNY MILDEW','HEALTHY','LEAF MINAR','POWDER MILDEW']


@app.route("/")
def home():
    return "Pea Disease Detection API is running"


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "Image not provided"}), 400

    file = request.files["image"]

    try:
        img = Image.open(file).convert("RGB")
        img = img.resize((224,224))

        img_array = np.array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)

        index = int(np.argmax(prediction))
        disease = classes[index]
        confidence = float(prediction[0][index]) * 100

        return jsonify({
            "disease": disease,
            "confidence": round(confidence,2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)