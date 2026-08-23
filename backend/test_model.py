import os
import sys
import tensorflow as tf
import keras
from keras import layers


print("===== TEST FILE IS RUNNING =====")
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)


# ============================================================
# CUSTOM ATTENTION BLOCK
# ============================================================

@keras.saving.register_keras_serializable(package="Custom")
class AttentionBlock(layers.Layer):

    def __init__(self, channels=64, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels

    def build(self, input_shape):
        self.attention_conv = layers.Conv2D(
            filters=1,
            kernel_size=1,
            padding="same",
            activation="sigmoid"
        )
        super().build(input_shape)

    def call(self, inputs):
        attention = self.attention_conv(inputs)
        return inputs * attention

    def get_config(self):
        config = super().get_config()
        config.update({
            "channels": self.channels
        })
        return config


# ============================================================
# COMPATIBLE DENSE LAYER
# Removes the unsupported quantization_config argument
# ============================================================

class CompatibleDense(layers.Dense):

    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):

        # Keras versions differ in whether Dense accepts this
        config.pop("quantization_config", None)

        return cls(**config)


# ============================================================
# MODEL PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "cotton_custom_cnn_final.keras"
)

print("Model path:", MODEL_PATH)


# ============================================================
# CHECK MODEL FILE
# ============================================================

if not os.path.exists(MODEL_PATH):
    print("\n===== MODEL FILE NOT FOUND =====")
    print("Expected location:")
    print(MODEL_PATH)
    sys.exit(1)


# ============================================================
# LOAD MODEL
# ============================================================

try:

    print("Loading model...\n")

    custom_objects = {
        "AttentionBlock": AttentionBlock,
        "Dense": CompatibleDense
    }

    model = keras.models.load_model(
        MODEL_PATH,
        custom_objects=custom_objects,
        compile=False,
        safe_mode=False
    )

    print("========================================")
    print("      MODEL LOADED SUCCESSFULLY")
    print("========================================")

    print("\nModel name:", model.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    print("\nModel summary:")
    model.summary()

except Exception as e:

    print("\n========================================")
    print("       MODEL LOADING FAILED")
    print("========================================")

    print("Error type:", type(e).__name__)
    print("Error:", str(e))

    import traceback
    traceback.print_exc()

    sys.exit(1)