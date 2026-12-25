"""Train and evaluate one detector:  python train.py --task pneumonia"""
import argparse
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             recall_score, roc_auc_score, roc_curve)

from config import MODEL_DIR, SEED, TASKS
from data import load_splits, make_dataset
from model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    train, val, test = load_splits(args.task)
    train_ds = make_dataset(*train, args.batch_size, training=True)
    val_ds = make_dataset(*val, args.batch_size)
    test_ds = make_dataset(*test, args.batch_size)

    counts = np.bincount(train[1], minlength=2)
    class_weight = {i: len(train[1]) / (2 * c) for i, c in enumerate(counts)}

    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{args.task}.keras"
    model = build_model()
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
              callbacks=[
                  tf.keras.callbacks.ModelCheckpoint(path, monitor="val_auc", mode="max",
                                                     save_best_only=True),
                  tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=7),
                  tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3),
              ])
    model = tf.keras.models.load_model(path)

    # Pick the decision threshold on validation data only, never on test.
    val_prob = model.predict(val_ds, verbose=0).ravel()
    fpr, tpr, thresholds = roc_curve(val[1], val_prob)
    threshold = float(np.clip(thresholds[np.argmax(tpr - fpr)], 0.0, 1.0))

    prob = model.predict(test_ds, verbose=0).ravel()
    pred = (prob >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "test_images": int(len(test[1])),
        "accuracy": accuracy_score(test[1], pred),
        "balanced_accuracy": balanced_accuracy_score(test[1], pred),
        "sensitivity": recall_score(test[1], pred, pos_label=1),
        "specificity": recall_score(test[1], pred, pos_label=0),
        "roc_auc": roc_auc_score(test[1], prob),
        "confusion_matrix": confusion_matrix(test[1], pred).tolist(),
    }
    (MODEL_DIR / f"{args.task}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
