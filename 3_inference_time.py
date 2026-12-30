"""Inference time for one image (preprocessing + model, image loading excluded)."""
import platform, time
import matplotlib.pyplot as plt
from common import *

image = load_image(splits()[2].path.iloc[0])[None]
rows = []
for name, prep in PREPROCESS.items():
    model = load_model(name)
    run = tf.function(lambda x: model(prep(x), training=False))
    for _ in range(5):                      # warm-up, not timed
        run(tf.identity(image)).numpy()
    times = []
    for _ in range(50):
        start = time.perf_counter()
        run(tf.identity(image)).numpy()
        times.append((time.perf_counter() - start) * 1000)
    rows.append({"model": name, "median_ms": np.median(times), "p95_ms": np.percentile(times, 95),
                 "params_millions": model.count_params() / 1e6,
                 "file_MB": (OUT_DIR / f"{name}.keras").stat().st_size / 1e6})
res = pd.DataFrame(rows).sort_values("median_ms")
total = res[res.model.isin(TOP3)].median_ms.sum()
res.to_csv(EXP_DIR / "inference_time.csv", index=False)
print(res.to_string(index=False))
print(f"\nFastest: {res.model.iloc[0]} | Ensemble (top 3, one after another): about {total:.1f} ms")
print("Device:", "GPU" if tf.config.list_physical_devices("GPU") else "CPU", platform.processor())
res.plot.bar(x="model", y="median_ms", legend=False, figsize=(8, 4))
plt.ylabel("milliseconds per image"); plt.title("Inference time"); plt.tight_layout()
plt.savefig(EXP_DIR / "inference_time.png", dpi=300)
