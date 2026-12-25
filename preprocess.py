"""Image preprocessing used by training, the app and the benchmark, so they cannot drift apart."""
import tensorflow as tf

from config import IMG_SIZE


def preprocess_bytes(raw):
    """Encoded JPEG/PNG bytes -> float32 tensor (IMG_SIZE, IMG_SIZE, 1) in [0, 255]."""
    img = tf.io.decode_image(raw, channels=1, expand_animations=False)
    img = tf.image.resize_with_pad(img, IMG_SIZE, IMG_SIZE, antialias=True)
    img.set_shape((IMG_SIZE, IMG_SIZE, 1))
    return img
