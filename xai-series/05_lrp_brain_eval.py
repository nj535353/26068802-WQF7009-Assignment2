"""Stage 4: test-set metrics, confusion matrices and calibration from saved predictions."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, balanced_accuracy_score

d = np.load("outputs/test_predictions.npz")
prob, pred, y, dup = d["prob"], d["pred"], d["y"], d["dup"]
classes = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
short = ["glioma", "meningioma", "no tumour", "pituitary"]

def ece(prob, y, bins=10):
    conf = prob.max(1); correct = prob.argmax(1) == y; e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)

res = {}
for name, m in [("full", np.ones_like(dup, bool)), ("dedup", ~dup)]:
    yy, pp, pr = y[m], pred[m], prob[m]
    rep = classification_report(yy, pp, labels=range(4), target_names=classes, output_dict=True, zero_division=0)
    tumour = yy != 2
    res[name] = dict(n=int(m.sum()), accuracy=accuracy_score(yy, pp), macro_f1=f1_score(yy, pp, average="macro"),
                     balanced_acc=balanced_accuracy_score(yy, pp),
                     per_class={c: dict(precision=rep[c]["precision"], recall=rep[c]["recall"], f1=rep[c]["f1-score"],
                                        support=int(rep[c]["support"])) for c in classes},
                     cm=confusion_matrix(yy, pp, labels=range(4)).tolist(),
                     # binary view: any tumour vs no tumour
                     tumour_sensitivity=float((pp[tumour] != 2).mean()),
                     no_tumour_specificity=float((pp[~tumour] == 2).mean()) if (~tumour).any() else None,
                     false_negatives_tumour_as_none=int(((pp == 2) & tumour).sum()),
                     false_positives_none_as_tumour=int(((pp != 2) & ~tumour).sum()),
                     tumour_type_confusions=int(((pp != yy) & tumour & (pp != 2)).sum()),
                     mean_confidence=float(pr.max(1).mean()),
                     mean_conf_correct=float(pr.max(1)[pp == yy].mean()),
                     mean_conf_wrong=float(pr.max(1)[pp != yy].mean()) if (pp != yy).any() else None,
                     ece_10bin=ece(pr, yy))
json.dump(res, open("outputs/test_metrics.json", "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in res.items()}, indent=1))
for k in res: print(k, {c: {a: round(b, 3) for a, b in v.items()} for c, v in res[k]["per_class"].items()})

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, name, title in zip(axs, ["full", "dedup"], ["(a) Full test set", "(b) Test set without train duplicates"]):
    cm = np.array(res[name]["cm"])
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks(range(4)); ax.set_xticklabels(short, rotation=20); ax.set_yticks(range(4)); ax.set_yticklabels(short)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Dataset label (true)")
    ax.set_title(f"{title}, n={res[name]['n']}, acc={res[name]['accuracy']:.3f}", fontsize=10)
plt.suptitle("Confusion matrices (counts). Rows = dataset label, columns = prediction", fontsize=10)
plt.tight_layout(); plt.savefig("outputs/fig3_confusion.png", dpi=180)

h = json.load(open("outputs/train_history.json"))
e = [r["epoch"] for r in h["history"]]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(e, [r["train_loss"] for r in h["history"]], "o-", label="train (fit split)")
ax[0].plot(e, [r["val_loss"] for r in h["history"]], "s-", label="validation")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy"); ax[0].legend()
ax[1].plot(e, [r["val_acc"] for r in h["history"]], "s-", color="C1"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation accuracy")
ax[1].axvline(h["best_epoch"], ls="--", color="grey"); ax[1].set_title(f"selected epoch {h['best_epoch']}", fontsize=9)
plt.tight_layout(); plt.savefig("outputs/fig_training_curves.png", dpi=160)
