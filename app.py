import json
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import applications as apps

OUT_DIR = Path(__file__).parent / "outputs_plant"
IMG_SIZE = 224
MODEL_URL = "https://github.com/UjjwalCS1/MinorProject/releases/download/models/"
PREPROCESS = {
    "MobileNetV2": apps.mobilenet_v2.preprocess_input,
    "ResNet50V2": apps.resnet_v2.preprocess_input,
    "DenseNet121": apps.densenet.preprocess_input,
    "EfficientNetB0": apps.efficientnet.preprocess_input,
    "InceptionV3": apps.inception_v3.preprocess_input,
    "Xception": apps.xception.preprocess_input,
}

st.set_page_config(page_title="Medicinal Plant Identifier", page_icon="🌿")


def model_path(name):
    """Use the local model file, or download it from the GitHub Release."""
    path = OUT_DIR / f"{name}.keras"
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL + path.name, part)
        part.rename(path)
    return path


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    meta = json.loads((OUT_DIR / "meta.json").read_text())
    models = {n: tf.keras.models.load_model(model_path(n), compile=False)
              for n in meta["top3"]}
    return meta, models


def prepare(image, name):
    x = tf.image.resize_with_pad(np.array(image), IMG_SIZE, IMG_SIZE)
    return PREPROCESS[name](x[None])


def grad_cam(image, name, model, class_index):
    features = model.layers[1](model.input, training=False)
    preds = features
    for layer in model.layers[2:]:
        preds = layer(preds, training=False)
    grad_model = tf.keras.Model(model.input, [features, preds])
    with tf.GradientTape() as tape:
        features, preds = grad_model(prepare(image, name), training=False)
        score = preds[:, class_index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    heat = tf.nn.relu(tf.reduce_sum(weights[:, None, None, :] * features, axis=-1))[0]
    heat = (heat / (tf.reduce_max(heat) + 1e-8)).numpy()

    # undo the padding so the heatmap lines up with the photo
    w, h = image.size
    side = max(w, h)
    big = tf.image.resize(heat[..., None], (side, side)).numpy()[..., 0]
    top, left = (side - h) // 2, (side - w) // 2
    colored = matplotlib.colormaps["jet"](big[top:top + h, left:left + w])[..., :3]
    return np.clip(0.6 * np.array(image) / 255 + 0.4 * colored, 0, 1)


st.title("🌿 Medicinal Plant Identifier")
st.caption("Ensemble of deep learning models trained on 40 Indian medicinal plants")

if not (OUT_DIR / "meta.json").exists():
    st.error(f"meta.json not found in {OUT_DIR}. Put app.py next to the outputs_plant folder.")
    st.stop()
meta, models = load_models()

with st.sidebar:
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.60, 0.05)
    show_cam = st.checkbox("Show Grad-CAM", value=True)
    source = st.radio("Image source", ["Upload", "Camera"])
    with st.expander(f"Supported plants ({len(meta['classes'])})"):
        st.write(", ".join(c.replace("_", " ") for c in meta["classes"]))

if source == "Upload":
    file = st.file_uploader("Upload a plant photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of the plant")

if file:
    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("This file could not be read as an image.")
        st.stop()
    image.thumbnail((1200, 1200))
    st.image(image)

    with st.spinner("Identifying..."):
        per_model = {n: m.predict(prepare(image, n), verbose=0)[0] for n, m in models.items()}
    probs = np.mean(list(per_model.values()), axis=0)
    top = probs.argsort()[::-1][:3]
    names = [c.replace("_", " ") for c in meta["classes"]]

    if probs[top[0]] >= threshold:
        st.success(f"**{names[top[0]]}** ({probs[top[0]]:.1%})")
    else:
        st.warning(f"Not sure. Closest match: **{names[top[0]]}** ({probs[top[0]]:.1%})")

    st.subheader("Top 3")
    for i in top:
        st.progress(float(probs[i]), text=f"{names[i]}: {probs[i]:.1%}")

    st.subheader("What each model says")
    st.table([{"Model": n, "Plant": names[p.argmax()], "Confidence": f"{p.max():.1%}"}
              for n, p in per_model.items()])

    if show_cam:
        best = meta["best"]
        st.subheader(f"Grad-CAM ({best})")
        try:
            st.image(grad_cam(image, best, models[best], int(top[0])), clamp=True)
        except Exception as exc:
            st.info(f"Heatmap not available: {exc}")

    st.caption("Do not eat or use any plant as medicine based only on this result.")