"""Read-only evidence run for the report screenshots.
Uses the saved checkpoint outputs/best_model.pt and never writes into outputs/ (new files go to outputs_evidence/).
Usage: python evidence_demo.py <section>   section in {dataset, loader, starter_eps, lrp, gradcam}"""
import datetime, hashlib, importlib.util, json, os, platform, socket, sys
import numpy as np
import torch

OUT = "outputs_evidence"
os.makedirs(OUT, exist_ok=True)


def header(title):
    print("=" * 96)
    print(f" {title}")
    print(f" time: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}   computer: {os.environ.get('COMPUTERNAME', socket.gethostname())}"
          f"   user: {os.environ.get('USERNAME', '')}   OS: {platform.platform()}")
    print(f" working folder: {os.getcwd()}")
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    print(f" python {sys.version.split()[0]}  torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}  device: {dev}")
    print("=" * 96)


def load_xai():
    """Import 05_lrp_brain_xai.py (loads best_model.pt and outputs/test_predictions.npz read-only)."""
    spec = importlib.util.spec_from_file_location("xai", "05_lrp_brain_xai.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def sec_dataset():
    header("[2] Dataset stored on this PC (Task 1)")
    root = os.path.abspath(os.path.join("..", "Brain-Tumor-Classification-DataSet"))
    print("dataset folder:", root)
    tot_n, tot_b = 0, 0
    for split in ["Training", "Testing"]:
        for c in sorted(os.listdir(os.path.join(root, split))):
            d = os.path.join(root, split, c)
            fs = [f for f in os.listdir(d) if f.lower().endswith(".jpg")]
            b = sum(os.path.getsize(os.path.join(d, f)) for f in fs)
            tot_n += len(fs); tot_b += b
            print(f"  {split}/{c:<18} {len(fs):5d} jpg  {b/1e6:7.1f} MB")
    print(f"  TOTAL {tot_n} jpg, {tot_b/1e6:.1f} MB")


def sec_loader():
    header("[3] Folder organisation and loader output (Task 2)")
    from brain_common import TRAIN_ROOT, TEST_ROOT, datasets
    print("TRAIN_ROOT =", TRAIN_ROOT, "->", os.path.abspath(TRAIN_ROOT))
    print("TEST_ROOT  =", TEST_ROOT, "->", os.path.abspath(TEST_ROOT))
    tr, te = datasets()
    print("class_to_idx train:", tr.class_to_idx)
    print("class_to_idx test :", te.class_to_idx)
    print("mappings identical:", tr.class_to_idx == te.class_to_idx)
    print("n_train", len(tr), " n_test", len(te))
    for name, ds in [("train", tr), ("test", te)]:
        cnt = np.bincount(ds.targets, minlength=4)
        print(f"  {name} per class:", {c: int(n) for c, n in zip(ds.classes, cnt)})
    x, y = te[0]
    print("example tensor:", tuple(x.shape), x.dtype, f"min {x.min():.2f} max {x.max():.2f}", "label", te.classes[y])


def _starter_eps_lrp(bc, model, image, target):
    """Same as apply_lrp_on_vgg16 but with the starter's stabiliser z + eps (not sign-aware)."""
    import copy
    src = open("brain_common.py", encoding="utf-8").read()
    s = src[src.index("def apply_lrp_on_vgg16"):src.index("# ---------------------------------------------------------------- Grad-CAM")]
    s = s.replace("def apply_lrp_on_vgg16", "def starter_lrp").replace("* sgn(z)", "")
    ns = dict(bc.__dict__); exec(s, ns)
    return ns["starter_lrp"](model, image, target)


def sec_starter_eps():
    header("[4] Why the stabiliser was changed: starter '+eps' vs sign-aware 'eps*sign(z)' (Table: Changes to the starter code)")
    m = load_xai(); import brain_common as bc
    n_img, nan_starter, nan_fixed = len(m.test_dataset), 0, 0
    rng = np.random.RandomState(0)
    idx = rng.choice(len(m.test_dataset), n_img, replace=False)
    for i in idx:
        x = m.test_dataset[int(i)][0]; t = int(m.pred[int(i)])
        R1, _, _ = _starter_eps_lrp(bc, m.model, x, t)
        R2, _, _ = bc.apply_lrp_on_vgg16(m.model, x, t)
        nan_starter += int(torch.isnan(R1).any()); nan_fixed += int(torch.isnan(R2).any())
    print(f"all {n_img} test images, target = predicted class, saved checkpoint")
    print(f"  starter stabiliser  z + eps       : images with NaN relevance = {nan_starter}")
    print(f"  fixed stabiliser    z + eps*sign(z): images with NaN relevance = {nan_fixed}")


def sec_lrp():
    header("[5] LRP on Case A with the saved checkpoint (Section 4.2 evidence)")
    m = load_xai(); import brain_common as bc
    ck = "outputs/best_model.pt"
    st = os.stat(ck)
    print(f"checkpoint {os.path.abspath(ck)}  {st.st_size/1e6:.1f} MB  modified {datetime.datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M}  md5 {md5(ck)}")
    reg = json.load(open("outputs/case_register.json"))
    i, tgt = reg["A"]["idx"], reg["A"]["target_idx"]
    x = m.test_dataset[i][0]
    R, logits, _ = bc.apply_lrp_on_vgg16(m.model, x, tgt)
    p = torch.softmax(logits, 1)[0]
    print(f"image: {m.files[i]}  label: {m.classes[m.y[i]]}  prediction: {m.classes[int(logits.argmax())]}  softmax p = {p[tgt]:.3f}")
    print(f"target class: {m.classes[tgt]} (index {tgt})  target logit = {logits[0, tgt]:.2f}")
    print(f"relevance tensor shape: {tuple(R.shape)}  NaN: {bool(torch.isnan(R).any())}  sum of relevance = {R.sum():.3f}")
    lrp = R[0].sum(0).cpu().numpy(); lp = np.clip(lrp, 0, None)
    mask = m.brain_mask(m.raw_img(i))
    print(f"negative share of |R| = {-np.clip(lrp, None, 0).sum() / np.abs(lrp).sum():.3f}   "
          f"positive relevance inside head mask = {lp[mask].sum() / lp.sum():.3f} (mask area {mask.mean():.3f})")
    f = os.path.join(OUT, "caseA_rerun.png"); m.panel_figure(i, tgt, f, "(evidence re-run)")
    print("figure written:", os.path.abspath(f))


def sec_gradcam():
    header("[6] Grad-CAM checks (Section 4.3 evidence)")
    m = load_xai(); import brain_common as bc
    reg = json.load(open("outputs/case_register.json"))
    i, tgt = reg["A"]["idx"], reg["A"]["target_idx"]
    x = m.test_dataset[i][0]
    cam, cam_raw, lg_cam, _ = bc.grad_cam(m.model, x, tgt)
    _, lg_lrp, _ = bc.apply_lrp_on_vgg16(m.model, x, tgt)
    print(f"Case A: Grad-CAM layer features[29] map {tuple(cam_raw.shape)} -> upsampled {cam.shape}")
    print(f"(i) logits of hooked forward == logits of LRP forward: {torch.allclose(lg_cam.cpu(), lg_lrp.cpu(), atol=1e-3)}")
    print(f"(ii) explained index passed explicitly: {tgt} ({m.classes[tgt]})")
    j = reg["B"]["idx"]; xb = m.test_dataset[j][0]
    c_pred, _, _, _ = bc.grad_cam(m.model, xb, reg["B"]["target_idx"])
    c_true, _, _, _ = bc.grad_cam(m.model, xb, int(m.y[j]))
    r = np.corrcoef(c_pred.ravel(), c_true.ravel())[0, 1]
    print(f"(iii) Case B {m.files[j]}: Grad-CAM for '{m.classes[reg['B']['target_idx']]}' vs '{m.classes[m.y[j]]}' -> "
          f"pixel correlation {r:.3f} (different maps => class-specific)")
    f = os.path.join(OUT, "caseB_truetarget_rerun.png"); m.panel_figure(j, int(m.y[j]), f, "(evidence re-run)")
    print("figure written:", os.path.abspath(f))


if __name__ == "__main__":
    {"dataset": sec_dataset, "loader": sec_loader, "starter_eps": sec_starter_eps, "lrp": sec_lrp,
     "gradcam": sec_gradcam}[sys.argv[1]]()
