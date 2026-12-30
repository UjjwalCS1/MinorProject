"""Robustness to lighting and background changes.
Real photos (optional): put them in field_photos/<SpeciesName>/ using the dataset's class names."""
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from common import *

def clip(x):
    return tf.clip_by_value(x, 0.0, 255.0)

def shadow(x):                       # darker towards the left
    return x * tf.reshape(tf.linspace(0.3, 1.0, 224), (1, 224, 1))

def replace_background(colour):
    """Rough method: keeps greenish pixels and repaints the rest (padding too)."""
    def change(x):
        hsv = tf.image.rgb_to_hsv(x / 255.0)
        plant = (hsv[..., 0] > 0.17) & (hsv[..., 0] < 0.45) & (hsv[..., 1] > 0.2)
        return tf.where(plant[..., None], x, tf.constant(colour, tf.float32))
    return change

CHANGES = {
    "original": None,
    "darker": lambda x: x * 0.5,
    "brighter": lambda x: clip(x * 1.5),
    "low contrast": lambda x: clip((x - 127.5) * 0.5 + 127.5),
    "warm light": lambda x: clip(x * tf.constant([1.2, 1.0, 0.75])),
    "cool light": lambda x: clip(x * tf.constant([0.8, 1.0, 1.25])),
    "shadow": shadow,
    "noise": lambda x: clip(x + tf.random.stateless_normal(tf.shape(x), seed=(1, 2), stddev=20.0)),
    "white background": replace_background([255.0, 255.0, 255.0]),
    "black background": replace_background([0.0, 0.0, 0.0]),
}

models = {n: load_model(n) for n in TOP3}
def evaluate(frame, change=None):
    p = {n: predict(m, n, frame, change) for n, m in models.items()}
    p["Ensemble"] = np.mean(list(p.values()), axis=0)
    return {n: accuracy_score(frame.y, v.argmax(1)) for n, v in p.items()}

test = splits()[2]
rows = {label: evaluate(test, change) for label, change in CHANGES.items()}
field = ROOT / "field_photos"
photos = [(str(f), f.parent.name) for f in field.glob("*/*")
          if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and f.parent.name in CLASSES]
if photos:
    frame = pd.DataFrame(photos, columns=["path", "label"])
    frame["y"] = frame.label.map(CLASSES.index)
    rows[f"real field photos (n={len(frame)})"] = evaluate(frame)
res = pd.DataFrame(rows).T
res.to_csv(EXP_DIR / "robustness.csv")
print(res.round(4))

res.plot.barh(figsize=(9, 8), xlim=(0, 1))
plt.gca().invert_yaxis(); plt.xlabel("accuracy"); plt.title("Robustness"); plt.tight_layout()
plt.savefig(EXP_DIR / "robustness.png", dpi=300)
sample = load_image(test.path.iloc[0])
fig, ax = plt.subplots(2, 5, figsize=(15, 6))
for a, (label, change) in zip(ax.flat, CHANGES.items()):
    a.imshow((change(sample) if change else sample).numpy().astype("uint8"))
    a.set_title(label); a.axis("off")
plt.tight_layout(); plt.savefig(EXP_DIR / "robustness_examples.png", dpi=200)
