"""Render Figures 1 and 2 (dataset storage / loading evidence) from real command outputs."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import os, sys

def terminal(ax, text, title):
    ax.set_facecolor("#1e1e1e"); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.01, 0.98, text, family="monospace", fontsize=7.2, color="#d4d4d4", va="top", ha="left", transform=ax.transAxes)
    ax.set_title(title, fontsize=9, loc="left")

t1 = open(sys.argv[1]).read()
fig = plt.figure(figsize=(12, 5.0))
ax = fig.add_axes([0.02, 0.47, 0.96, 0.47]); terminal(ax, t1, "(a) Download and storage record on the student PC (shell on the student PC; folder Desktop\\7009-as2)")
classes = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
for k, c in enumerate(classes):
    d = f"data/brain_mri/training/{c}"; f = sorted(os.listdir(d))[0]
    a = fig.add_axes([0.02 + k * 0.245, 0.02, 0.2, 0.38]); a.imshow(Image.open(os.path.join(d, f)).convert("L"), cmap="gray"); a.axis("off")
    a.set_title(f"(b) Training/{c}/{f}", fontsize=7.5)
plt.savefig("outputs/fig1_dataset_evidence.png", dpi=170)

t2 = open(sys.argv[2]).read()
fig = plt.figure(figsize=(12, 3.9))
ax = fig.add_axes([0.02, 0.02, 0.96, 0.9]); terminal(ax, t2, "Folder layout under xai-series/data/brain_mri and loader output of 05_lrp_brain_train_gpu.py")
plt.savefig("outputs/fig2_loading_evidence.png", dpi=170)
