"""Loads data/<task>/{train,test}/<class>/ (and val/ if it is reasonably large)."""
import hashlib
import io

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split

from config import DATA_DIR, SEED, TASKS
from preprocess import preprocess_bytes

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_split(task, split, seen):
    """Return (paths, labels), skipping unreadable files and exact duplicates already in `seen`."""
    paths, labels = [], []
    for label, name in enumerate(TASKS[task]["classes"]):
        folder = DATA_DIR / task / split / name
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() not in EXTENSIONS:
                continue
            raw = p.read_bytes()
            digest = hashlib.md5(raw).hexdigest()
            if digest in seen:
                continue
            try:
                Image.open(io.BytesIO(raw)).load()
                preprocess_bytes(raw)
            except Exception:
                print(f"Skipping unreadable image: {p}")
                continue
            seen.add(digest)
            paths.append(str(p))
            labels.append(label)
    return paths, np.array(labels, dtype="int32")


def make_dataset(paths, labels, batch_size, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: (preprocess_bytes(tf.io.read_file(p)), y),
                num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_splits(task):
    seen = set()
    # Test is read first, so a duplicate is removed from training rather than from test.
    test = list_split(task, "test", seen)
    val = list_split(task, "val", seen)
    train = list_split(task, "train", seen)

    # Some datasets ship a tiny val set (the chest set has 16 images), so carve one from train.
    if len(val[0]) < 200:
        paths = train[0] + val[0]
        labels = np.concatenate([train[1], val[1]])
        tr_p, va_p, tr_y, va_y = train_test_split(
            paths, labels, test_size=0.15, stratify=labels, random_state=SEED)
        train, val = (tr_p, tr_y), (va_p, va_y)

    for name, (_, y) in {"train": train, "val": val, "test": test}.items():
        if len(set(y.tolist())) < 2:
            raise SystemExit(f"'{name}' split for {task} needs images of both classes. "
                             f"Check the folders under {DATA_DIR / task}.")
        print(f"{name}: {len(y)} images, {int(y.sum())} positive")
    return train, val, test
