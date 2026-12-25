"""Custom CNN, built from scratch (no pretrained weights)."""
import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMG_SIZE


def conv_block(x, filters, separable=True):
    Conv = layers.SeparableConv2D if separable else layers.Conv2D
    for _ in range(2):
        x = Conv(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return layers.MaxPooling2D()(x)


def build_model():
    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 1))
    x = layers.Rescaling(1 / 255.0)(inputs)
    # Augmentation layers are active only during training.
    x = layers.RandomRotation(0.03)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.RandomContrast(0.1, value_range=(0, 1))(x)

    x = conv_block(x, 32, separable=False)
    for filters in (64, 128, 256):
        x = conv_block(x, filters)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model
