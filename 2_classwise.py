"""Class-wise analysis: which species are hardest?"""
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from common import *

test, probs = all_probs("test")
labels = range(len(CLASSES))
def report(p):
    return classification_report(test.y, p.argmax(1), labels=labels, target_names=CLASSES,
                                 output_dict=True, zero_division=0)

ens = np.mean([probs[m] for m in TOP3], axis=0)
r = report(ens)
table = pd.DataFrame({c: r[c] for c in CLASSES}).T.sort_values("f1-score")
for n in probs:
    rn = report(probs[n])
    table[f"f1_{n}"] = [rn[c]["f1-score"] for c in table.index]
table.to_csv(EXP_DIR / "classwise.csv")
print("Hardest species:\n", table[["precision", "recall", "f1-score"]].head(10))

cm = confusion_matrix(test.y, ens.argmax(1), labels=labels)
np.fill_diagonal(cm, 0)
pairs = pd.DataFrame([(CLASSES[i], CLASSES[j], cm[i, j]) for i, j in zip(*cm.nonzero())],
                     columns=["true", "predicted_as", "count"]).sort_values("count", ascending=False)
pairs.to_csv(EXP_DIR / "confused_pairs.csv", index=False)
print("\nMost confused pairs:\n", pairs.head(10).to_string(index=False))
table["f1-score"].head(10).plot.barh(figsize=(8, 5), xlim=(0, 1))
plt.gca().invert_yaxis(); plt.title("10 hardest species (ensemble F1)"); plt.tight_layout()
plt.savefig(EXP_DIR / "hardest_species.png", dpi=300)
