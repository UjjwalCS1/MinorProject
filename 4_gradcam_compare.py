"""Grad-CAM from all six models on the same test images.
Optional: python 4_gradcam_compare.py photo1.jpg photo2.jpg"""
import sys
import matplotlib.pyplot as plt
from common import *

def gradcam(model, name, image):
    """Heatmap for the class that this model predicts."""
    features = model.layers[1](model.input, training=False)
    preds = features
    for layer in model.layers[2:]:
        preds = layer(preds, training=False)
    grad_model = tf.keras.Model(model.input, [features, preds])
    with tf.GradientTape() as tape:
        features, preds = grad_model(PREPROCESS[name](tf.identity(image)[None]), training=False)
        k = int(tf.argmax(preds[0]))
        score = preds[:, k]
    w = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    heat = tf.nn.relu(tf.reduce_sum(w[:, None, None, :] * features, axis=-1))[0]
    heat = heat / (tf.reduce_max(heat) + 1e-8)
    return tf.image.resize(heat[..., None], (224, 224))[..., 0].numpy(), k, float(preds[0, k])

if len(sys.argv) > 1:
    items = [(p, "unlabelled") for p in sys.argv[1:]]
else:
    test = splits()[2]
    wanted = [c for c in ["Neem", "Henna", "Nagadali", "Tulasi"] if c in CLASSES]
    items = [(test[test.label == c].path.iloc[0], c) for c in wanted]

names = list(PREPROCESS)
fig, ax = plt.subplots(len(items), 7, figsize=(21, 3.3 * len(items)), squeeze=False)
images = [load_image(p) for p, _ in items]
for r, (_, label) in enumerate(items):
    ax[r, 0].imshow(images[r].numpy().astype("uint8")); ax[r, 0].set_title(f"True: {label}")
for c, name in enumerate(names, 1):
    model = load_model(name)
    for r, image in enumerate(images):
        heat, k, conf = gradcam(model, name, image)
        ax[r, c].imshow(image.numpy().astype("uint8")); ax[r, c].imshow(heat, cmap="jet", alpha=0.4)
        ax[r, c].set_title(f"{name}\n{CLASSES[k]} ({conf:.0%})", fontsize=10)
for a in ax.flat:
    a.axis("off")
plt.tight_layout(); plt.savefig(EXP_DIR / "gradcam_compare.png", dpi=200)
print("Saved", EXP_DIR / "gradcam_compare.png")
