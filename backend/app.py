import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
import keras

from custom_layers import AttentionBlock


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "cotton_custom_cnn_final.keras")
CLASSES = ["Aphids", "Army worm", "Bacterial Blight", "Healthy", "Powdery Mildew", "Target spot"]
RECOMMENDATIONS = {
    "Healthy": "No disease treatment indicated. Continue regular field monitoring.",
    "Mild": "Monitor nearby plants and remove heavily affected leaves before irrigation.",
    "Moderate": "Inspect nearby plants, isolate the affected area, and follow local treatment guidance.",
    "Severe": "Isolate the affected plants and contact an agricultural specialist for immediate treatment advice.",
}


class CompatibleDense(keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):
        config.pop("quantization_config", None)
        return cls(**config)


_dense_init = keras.layers.Dense.__init__


def _compatible_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    _dense_init(self, *args, **kwargs)


keras.layers.Dense.__init__ = _compatible_dense_init


app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


def load_model():
    inputs = keras.Input(shape=(224, 224, 3))
    x = keras.layers.Conv2D(32, 3, strides=2, padding="same")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.LeakyReLU()(x)
    x = keras.layers.Conv2D(64, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.LeakyReLU()(x)
    x = keras.layers.MaxPooling2D()(x)
    x = AttentionBlock(64, name="disease_attention")(x)
    x = keras.layers.Conv2D(128, 3, padding="same")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.LeakyReLU()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(6, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.load_weights(MODEL_PATH)
    return model


model = load_model()


def calculate_infected_area(image_array):
    """Match the notebook's HSV mask used for severity estimation."""
    hsv = tf.image.rgb_to_hsv(image_array / 255.0).numpy()
    hue = hsv[..., 0] * 180.0
    saturation = hsv[..., 1] * 255.0
    value = hsv[..., 2] * 255.0

    leaf_mask = (
        (hue >= 10) & (hue <= 100) &
        (saturation >= 20) & (value >= 20)
    )
    white_mask = (
        (saturation <= 60) & (value >= 150)
    )
    leaf_mask = leaf_mask | white_mask

    healthy_mask = (
        (hue >= 35) & (hue <= 85) &
        (saturation >= 40) & (value >= 40)
    ) & leaf_mask
    infected_mask = leaf_mask & ~healthy_mask
    leaf_area = int(np.count_nonzero(leaf_mask))
    infected_area = int(np.count_nonzero(infected_mask))
    return (infected_area / leaf_area * 100) if leaf_area else 0.0


def get_severity(affected_percent, label):
    if label == "Healthy":
        return 0, "Healthy"
    if affected_percent < 20:
        return 1, "Mild"
    if affected_percent < 45:
        return 2, "Moderate"
    return 3, "Severe"


@app.get("/health")
def health():
    return jsonify({"status": "online", "model": os.path.basename(MODEL_PATH)})


@app.post("/predict")
def predict():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"error": "Upload an image in the file field."}), 400

    try:
        image_bytes = uploaded_file.read()
        decoded_image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image = tf.image.resize(decoded_image, (224, 224))
        image_array = np.expand_dims(np.asarray(image, dtype=np.float32) / 255.0, axis=0)
        probabilities = model.predict(image_array, verbose=0)[0]
        class_index = int(np.argmax(probabilities))
        label = CLASSES[class_index]
        confidence = float(probabilities[class_index] * 100)
        affected_percent = calculate_infected_area(np.asarray(image, dtype=np.float32))
        severity_level, severity_label = get_severity(affected_percent, label)
        return jsonify({
            "label": label,
            "confidence": confidence,
            "severity": {
                "level": severity_level,
                "label": severity_label,
                "affected_percent": affected_percent,
            },
            "recommendation": RECOMMENDATIONS[severity_label],
            "top3": [
                {"label": CLASSES[int(index)], "confidence": float(probabilities[index] * 100)}
                for index in np.argsort(probabilities)[-3:][::-1]
            ],
        })
    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)