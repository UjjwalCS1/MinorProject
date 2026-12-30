"""Ablation study: single models vs ensembles."""
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from common import *

val, pv = all_probs("val")
test, pt = all_probs("test")
configs = {n: [n] for n in PREPROCESS}
configs["Ensemble top 3"] = TOP3
for n in TOP3:
    configs[f"Top 3 without {n}"] = [m for m in TOP3 if m != n]
configs["Ensemble all 6"] = list(PREPROCESS)

rows = []
for label, members in configs.items():
    v = np.mean([pv[m] for m in members], axis=0).argmax(1)
    t = np.mean([pt[m] for m in members], axis=0).argmax(1)
    rows.append({"configuration": label, "val_acc": accuracy_score(val.y, v),
                 "test_acc": accuracy_score(test.y, t),
                 "test_macro_f1": f1_score(test.y, t, average="macro")})
res = pd.DataFrame(rows)
res.to_csv(EXP_DIR / "ablation.csv", index=False)
print(res.to_string(index=False))
res.set_index("configuration")[["test_acc", "test_macro_f1"]].plot.barh(figsize=(9, 7), xlim=(0.7, 1))
plt.gca().invert_yaxis(); plt.title("Ablation study"); plt.tight_layout()
plt.savefig(EXP_DIR / "ablation.png", dpi=300)
