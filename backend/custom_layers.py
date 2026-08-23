import tensorflow as tf
import keras
from keras import layers


@keras.saving.register_keras_serializable(package="Custom")
class AttentionBlock(layers.Layer):

    def __init__(self, channels=64, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels

        self.W = layers.Conv2D(channels, 7, strides=1, padding="same", use_bias=False)
        self.theta = layers.Conv2D(channels // 8, 1, use_bias=False)
        self.phi = layers.Conv2D(channels // 8, 1, use_bias=False)
        self.f = layers.Conv2D(channels, 1, use_bias=False)

    def call(self, inputs):
        g = self.W(inputs)
        theta = self.theta(inputs)
        phi = self.phi(inputs)
        _ = tf.nn.softmax(tf.matmul(theta, phi, transpose_b=True))
        attention = tf.nn.sigmoid(self.f(g))
        return inputs * attention

    def get_config(self):
        config = super().get_config()
        config.update({
            "channels": self.channels
        })
        return config