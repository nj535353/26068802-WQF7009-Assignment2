"""Task 2 checks: readability, image sizes, exact and near-duplicate detection across splits."""
import hashlib, json, os, sys
from collections import defaultdict, Counter
from PIL import Image
import numpy as np

ROOT = "data/brain_mri"
rows = []
for split in ["training", "testing"]:
    for cls in sorted(os.listdir(os.path.join(ROOT, split))):
        d = os.path.join(ROOT, split, cls)
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            b = open(p, "rb").read()
            md5 = hashlib.md5(b).hexdigest()
            try:
                im = Image.open(p); im.load()
                size, mode = im.size, im.mode
                g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
                dh = "".join("1" if v else "0" for v in (g[:, 1:] > g[:, :-1]).flatten())
                ok = True
            except Exception as e:
                size, mode, dh, ok = None, None, None, False
            rows.append(dict(split=split, cls=cls, file=f, md5=md5, size=size, mode=mode, dhash=dh, ok=ok))

out = {}
out["unreadable"] = [r["file"] for r in rows if not r["ok"]]
out["modes"] = Counter(r["mode"] for r in rows)
sizes = Counter(tuple(r["size"]) for r in rows if r["size"])
out["n_distinct_sizes"] = len(sizes)
out["top_sizes"] = sizes.most_common(5)

def groups(key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return [v for v in g.values() if len(v) > 1]

for key in ["md5", "dhash"]:
    gs = groups(key)
    within_train = sum(1 for v in gs if all(r["split"] == "training" for r in v))
    within_test = sum(1 for v in gs if all(r["split"] == "testing" for r in v))
    cross = [v for v in gs if len({r["split"] for r in v}) == 2]
    conflict = [v for v in gs if len({r["cls"] for r in v}) > 1]
    test_imgs_with_train_dup = sum(1 for v in cross for r in v if r["split"] == "testing")
    out[key] = dict(dup_groups=len(gs), files_in_groups=sum(len(v) for v in gs),
                    groups_within_train=within_train, groups_within_test=within_test,
                    groups_cross_split=len(cross), test_files_with_train_duplicate=test_imgs_with_train_dup,
                    groups_label_conflict=len(conflict),
                    cross_examples=[[f"{r['split']}/{r['cls']}/{r['file']}" for r in v] for v in cross[:5]])
# list of test files that have exact duplicate in training (for sensitivity analysis)
md5_train = {r["md5"] for r in rows if r["split"] == "training"}
dh_train = {r["dhash"] for r in rows if r["split"] == "training"}
out["test_exact_dup_files"] = [f"{r['cls']}/{r['file']}" for r in rows if r["split"] == "testing" and r["md5"] in md5_train]
out["test_near_dup_files"] = [f"{r['cls']}/{r['file']}" for r in rows if r["split"] == "testing" and r["dhash"] in dh_train]
json.dump(out, open("outputs/data_check.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("test_exact_dup_files", "test_near_dup_files")}, indent=1, default=str))
print("test exact-dup count", len(out["test_exact_dup_files"]), "near-dup count", len(out["test_near_dup_files"]))
