"""Shared code: same data split, preprocessing and models as the training notebook."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import applications as apps

ROOT = Path(__file__).resolve().parent
if not (ROOT / "outputs_plant").is_dir():
    ROOT = ROOT.parent
OUT_DIR = ROOT / "outputs_plant"
EXP_DIR = OUT_DIR / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "Indian Medicinal Leaves Image Datasets" / "Medicinal plant dataset"

PREPROCESS = {
    "MobileNetV2": apps.mobilenet_v2.preprocess_input,
    "ResNet50V2": apps.resnet_v2.preprocess_input,
    "DenseNet121": apps.densenet.preprocess_input,
    "EfficientNetB0": apps.efficientnet.preprocess_input,
    "InceptionV3": apps.inception_v3.preprocess_input,
    "Xception": apps.xception.preprocess_input,
}
META = json.loads((OUT_DIR / "meta.json").read_text())
CLASSES, TOP3 = META["classes"], META["top3"]

def splits():
    rows = []
    for folder in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for f in folder.rglob("*"):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                with Image.open(f) as im:
                    assert im.format in {"JPEG", "PNG", "MPO"}
                    im.verify()
                rows.append((str(f), folder.name))
            except Exception:
                pass
    df = pd.DataFrame(rows, columns=["path", "label"])
    df["y"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
    train, temp = train_test_split(df, test_size=0.30, stratify=df.y, random_state=42)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp.y, random_state=42)
    return train, val, test

def load_image(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize_with_pad(img, 224, 224)

def load_model(name):
    return tf.keras.models.load_model(OUT_DIR / f"{name}.keras", compile=False)

def predict(model, name, frame, change=None):
    ds = tf.data.Dataset.from_tensor_slices(frame.path.values).map(load_image)
    if change:
        ds = ds.map(change)
    return model.predict(ds.batch(32).map(PREPROCESS[name]), verbose=1)

def all_probs(split):
    """Predictions of all six models, cached so they are computed only once."""
    _, val, test = splits()
    frame = val if split == "val" else test
    cache = EXP_DIR / f"probs_{split}.npz"
    if cache.exists():
        saved = np.load(cache)
        if np.array_equal(saved["y"], frame.y.values):
            return frame, {n: saved[n] for n in PREPROCESS}
    probs = {n: predict(load_model(n), n, frame) for n in PREPROCESS}
    np.savez(cache, y=frame.y.values, **probs)
    return frame, probs
