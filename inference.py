"""Fast single-image inference: one compiled graph instead of model.predict()."""
import tensorflow as tf

from config import IMG_SIZE
from preprocess import preprocess_bytes


def make_predictor(model):
    @tf.function(input_signature=[tf.TensorSpec((1, IMG_SIZE, IMG_SIZE, 1), tf.float32)])
    def forward(x):
        return model(x, training=False)

    def predict(raw):
        x = preprocess_bytes(raw)[tf.newaxis]
        return float(forward(x)[0, 0])

    return predict
