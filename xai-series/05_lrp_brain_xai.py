"""Stage 5: LRP + Grad-CAM explanations, case figures, gallery, and quantitative explanation metrics."""
import json, os, sys, time
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr
from scipy import ndimage
from skimage.filters import threshold_otsu
from brain_common import *

torch.set_num_threads(2)
seed_all()
_, test_dataset = datasets()
classes = test_dataset.classes
short = ["glioma", "meningioma", "no tumour", "pituitary"]
model = CNNModel(pretrained=False).to(device)
model.load_state_dict(torch.load("outputs/best_model.pt")); model.eval()
d = np.load("outputs/test_predictions.npz", allow_pickle=True)
prob, pred, y, dup, files = d["prob"], d["pred"], d["y"], d["dup"], d["files"]


def raw_img(i):
    from PIL import Image
    return TF_RAW(Image.open(test_dataset.samples[i][0]).convert("RGB"))  # 3x255x255 in [0,1]


def brain_mask(raw):
    g = raw.mean(0).numpy()
    m = g > threshold_otsu(g) * 0.5
    m = ndimage.binary_closing(m, iterations=3); m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (np.argmax(sizes) + 1)
    return m


def explain(i, target):
    x = test_dataset[i][0]
    R, logits, _ = apply_lrp_on_vgg16(model, x, target)
    lrp = R[0].sum(0).cpu().numpy()  # sum over RGB channels (greyscale replicated)
    cam, cam_raw, logits2, _ = grad_cam(model, x, target)
    return x, lrp, cam, cam_raw, logits[0].cpu().numpy()


def lrp_display(lrp, q=99.5):
    v = np.percentile(np.abs(lrp), q) + 1e-12
    return np.clip(lrp / v, -1, 1), v


def panel_figure(i, target, fname, title_extra=""):
    x, lrp, cam, cam_raw, logit = explain(i, target)
    raw = raw_img(i).permute(1, 2, 0).numpy()
    L, v = lrp_display(lrp)
    camn = cam / (cam.max() + 1e-12)
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.5))
    axs[0].imshow(raw, cmap="gray"); axs[0].set_title("A  Original MRI (resized 255x255)", fontsize=10)
    axs[1].imshow(raw.mean(2), cmap="gray")
    im1 = axs[1].imshow(L, cmap="seismic", norm=TwoSlopeNorm(0, -1, 1), alpha=0.65)
    axs[1].set_title("B  LRP overlay (red = supports, blue = against)", fontsize=10)
    cb = plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.02); cb.set_label("relevance / P99.5(|R|), clipped to [-1,1]", fontsize=8)
    axs[2].imshow(raw.mean(2), cmap="gray")
    im2 = axs[2].imshow(camn, cmap="jet", vmin=0, vmax=1, alpha=0.45)
    axs[2].set_title("C  Grad-CAM overlay (conv5_3, ReLU)", fontsize=10)
    cb2 = plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.02); cb2.set_label("Grad-CAM / max (0-1)", fontsize=8)
    for a in axs: a.axis("off")
    p = prob[i]
    fig.suptitle(f"{files[i]} | label: {short[y[i]]} | prediction: {short[pred[i]]} (softmax p={p[pred[i]]:.3f}) | "
                 f"target explained: {short[target]} (idx {target}) {title_extra}", fontsize=9.5)
    plt.tight_layout(); plt.savefig(fname, dpi=170); plt.close()
    return x, lrp, cam, cam_raw, logit


# ------------------------------------------------------------ metrics helpers
def patch_scores(attr, k=15):
    s = IMG_SIZE // k  # 17-pixel patches -> 15x15 grid, matching the conv5 grid
    a = attr[:s * k, :s * k].reshape(k, s, k, s).sum((1, 3))
    return a


def deletion_curve(x_norm, order, target, k=15, fracs=np.linspace(0, 0.5, 11)):
    """Most-relevant-first deletion: replace patches with black (raw intensity 0 = MRI background)."""
    s = IMG_SIZE // k
    batch = []
    black = LB[0].to(x_norm.device)
    for f in fracs:
        xx = x_norm.clone(); n = int(round(f * k * k))
        for idx in order[:n]:
            r, c = divmod(int(idx), k)
            xx[:, r * s:(r + 1) * s, c * s:(c + 1) * s] = black
        batch.append(xx)
    with torch.no_grad():
        p = torch.softmax(model(torch.stack(batch).to(device)), 1)[:, target].cpu().numpy()
    return fracs, p


def explanation_metrics(n_per_class=20):
    rng = np.random.RandomState(SEED)
    cand = np.where(~dup)[0]  # duplicates excluded so metrics are not computed on training images
    pick = []
    for c in range(4):
        cc = cand[y[cand] == c]
        pick += list(rng.choice(cc, min(n_per_class, len(cc)), replace=False))
    rows, curves = [], {"lrp": [], "gradcam": [], "random": []}
    t0 = time.time()
    for j, i in enumerate(pick):
        tgt = int(pred[i])
        x, lrp, cam, cam_raw, _ = explain(i, tgt)
        mask = brain_mask(raw_img(i))
        lp = np.clip(lrp, 0, None)
        r = dict(idx=int(i), file=str(files[i]), label=int(y[i]), pred=tgt, correct=bool(y[i] == tgt),
                 brain_area_frac=float(mask.mean()),
                 lrp_pos_in_brain=float(lp[mask].sum() / (lp.sum() + 1e-12)),
                 cam_in_brain=float(cam[mask].sum() / (cam.sum() + 1e-12)),
                 lrp_neg_share=float(-np.clip(lrp, None, 0).sum() / (np.abs(lrp).sum() + 1e-12)))
        P_l, P_c = patch_scores(lp), patch_scores(cam)
        r["spearman_patch"] = float(spearmanr(P_l.ravel(), P_c.ravel()).correlation) if P_c.std() > 0 else float("nan")
        tl = P_l.ravel() >= np.quantile(P_l, 0.9); tc = P_c.ravel() >= np.quantile(P_c, 0.9)
        r["top10_iou"] = float((tl & tc).sum() / max((tl | tc).sum(), 1))
        for name, order in [("lrp", np.argsort(-P_l.ravel())), ("gradcam", np.argsort(-P_c.ravel())),
                            ("random", rng.permutation(225))]:
            f, p = deletion_curve(x, order, tgt)
            curves[name].append(p)
            r[f"del_auc_{name}"] = float(np.trapezoid(p, f) if hasattr(np, "trapezoid") else np.trapz(p, f) / (f[-1] - f[0]))
            r[f"p_after50_{name}"] = float(p[-1])
        rows.append(r)
        if j % 10 == 0: print("metrics", j, len(pick), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(rows, open("outputs/xai_metrics_rows.json", "w"), indent=1)
    f = np.linspace(0, 0.5, 11)
    plt.figure(figsize=(5.6, 3.8))
    for name, lab in [("lrp", "LRP"), ("gradcam", "Grad-CAM"), ("random", "Random order")]:
        a = np.array(curves[name]); m = a.mean(0); se = a.std(0) / np.sqrt(len(a))
        plt.plot(f * 100, m, "o-", ms=3, label=f"{lab} (AUC {np.mean([r['del_auc_'+name] for r in rows]):.3f})")
        plt.fill_between(f * 100, m - se, m + se, alpha=0.2)
    plt.xlabel("% of 17x17 patches deleted (most relevant first, set to black)")
    plt.ylabel("mean softmax p(target)"); plt.legend(fontsize=8)
    plt.title(f"Deletion curves, n={len(rows)} non-duplicate test images, target = predicted class", fontsize=8.5)
    plt.tight_layout(); plt.savefig("outputs/fig_deletion_curves.png", dpi=170); plt.close()
    return rows


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    correct = pred == y
    if stage in ("cases", "all"):
        nd = ~dup
        def best(mask, key):
            idx = np.where(mask)[0]; return int(idx[np.argmax(key(idx))]) if len(idx) else None
        conf = prob.max(1)
        cases = {}
        # A: confident correct tumour prediction (non-duplicate), per tumour class pick the most confident meningioma
        cases["A"] = best(nd & correct & (y == 1), lambda i: conf[i])
        # B: clinically most serious error type available: tumour predicted as no tumour, else tumour-type confusion
        fn = nd & (y != 2) & (pred == 2)
        cases["B"] = best(fn, lambda i: prob[i, 2]) if fn.any() else best(nd & ~correct, lambda i: conf[i])
        # C: correct but least confident tumour prediction (uncertain case)
        cases["C"] = best(nd & correct & (y != 2), lambda i: -conf[i])
        reg = {}
        for k, i in cases.items():
            tgt = int(pred[i])
            x, lrp, cam, cam_raw, logit = panel_figure(i, tgt, f"outputs/fig4_case{k}.png")
            mask = brain_mask(raw_img(i)); lp = np.clip(lrp, 0, None)
            P_l, P_c = patch_scores(lp), patch_scores(cam)
            tl = P_l.ravel() >= np.quantile(P_l, 0.9); tc = P_c.ravel() >= np.quantile(P_c, 0.9)
            reg[k] = dict(idx=i, file=str(files[i]), label=classes[y[i]], pred=classes[tgt], target_idx=tgt,
                          prob=prob[i].round(4).tolist(), logits=np.round(logit, 3).tolist(),
                          lrp_sum=float(lrp.sum()), lrp_pos_in_brain=float(lp[mask].sum() / lp.sum()),
                          cam_in_brain=float(cam[mask].sum() / cam.sum()), brain_area=float(mask.mean()),
                          lrp_neg_share=float(-np.clip(lrp, None, 0).sum() / np.abs(lrp).sum()),
                          spearman=float(spearmanr(P_l.ravel(), P_c.ravel()).correlation),
                          top10_iou=float((tl & tc).sum() / max((tl | tc).sum(), 1)),
                          lrp_peak_rc=list(np.unravel_index(np.argmax(P_l), P_l.shape)),
                          cam_peak_rc=list(np.unravel_index(np.argmax(P_c), P_c.shape)),
                          lrp_shape=list(test_dataset[i][0].unsqueeze(0).shape), cam_raw_shape=list(cam_raw.shape))
            if k == "B":  # also explain the dataset-label class for the error case
                panel_figure(i, int(y[i]), f"outputs/fig4_caseB_truetarget.png", "(dataset-label class)")
        json.dump(reg, open("outputs/case_register.json", "w"), indent=1, default=int)
        print(json.dumps(reg, indent=1, default=int))
    if stage in ("gallery", "all"):
        rng = np.random.RandomState(1)
        fig, axs = plt.subplots(3, 4, figsize=(13, 10))
        for c in range(4):
            idx = np.where(~dup & correct & (y == c))[0]
            if len(idx) == 0: idx = np.where(correct & (y == c))[0]
            i = int(idx[np.argmax(prob[idx, c])])
            x, lrp, cam, _, _ = explain(i, c)
            raw = raw_img(i).permute(1, 2, 0).numpy().mean(2)
            L, _ = lrp_display(lrp)
            axs[0, c].imshow(raw, cmap="gray"); axs[0, c].set_title(f"{files[i]}\nlabel={short[y[i]]}, pred={short[pred[i]]} p={prob[i, c]:.2f}", fontsize=8)
            axs[1, c].imshow(raw, cmap="gray"); axs[1, c].imshow(L, cmap="seismic", norm=TwoSlopeNorm(0, -1, 1), alpha=0.65)
            axs[2, c].imshow(raw, cmap="gray"); axs[2, c].imshow(cam / cam.max(), cmap="jet", vmin=0, vmax=1, alpha=0.45)
        for a in axs.ravel(): a.axis("off")
        axs[1, 0].text(-20, 127, "LRP", rotation=90, va="center", fontsize=11)
        axs[2, 0].text(-20, 127, "Grad-CAM", rotation=90, va="center", fontsize=11)
        plt.suptitle("Most confident correct test image per class (target = predicted class). LRP: seismic, P99.5-scaled; Grad-CAM: jet, max-scaled", fontsize=9)
        plt.tight_layout(); plt.savefig("outputs/fig5_gallery.png", dpi=150); plt.close()
    if stage in ("metrics", "all"):
        rows = explanation_metrics(int(os.environ.get("N_PER_CLASS", "1000")))
        import pandas as pd
        df = pd.DataFrame(rows)
        summ = df[[c for c in df.columns if c not in ("idx", "file", "label", "pred", "correct")]].agg(["mean", "std", "median"]).T
        summ.to_csv("outputs/xai_metrics_summary.csv")
        print(summ)
        print(df.groupby("label")[["lrp_pos_in_brain", "cam_in_brain", "spearman_patch", "top10_iou", "del_auc_lrp", "del_auc_gradcam", "del_auc_random"]].mean())
        print(df.groupby("correct")[["del_auc_lrp", "del_auc_gradcam", "del_auc_random"]].mean())
