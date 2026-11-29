"""Stage 1-3: load data, cache frozen pool4 features, fine-tune conv5 + classifier, evaluate on the full test set.
Adapted from deepfindr/xai-series 05_lrp.py (same CNNModel / VGG16 / data paths / Adam / CE loss)."""
import json, os, sys, time
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from brain_common import *

torch.set_num_threads(2)
seed_all()
os.makedirs("outputs", exist_ok=True)
train_dataset, test_dataset = datasets()
print("class_to_idx train:", train_dataset.class_to_idx)
print("class_to_idx test :", test_dataset.class_to_idx)
print("n_train", len(train_dataset), "n_test", len(test_dataset))
classes = train_dataset.classes

# ---- validation split from TRAINING only, grouped by MD5 so duplicate copies never straddle train/val
tr_md5 = [md5(p) for p, _ in train_dataset.samples]
te_md5 = [md5(p) for p, _ in test_dataset.samples]
groups = defaultdict(list)
for i, h in enumerate(tr_md5):
    groups[h].append(i)
rng = np.random.RandomState(SEED)
val_idx, fit_idx = [], []
by_cls = defaultdict(list)
for h, idx in groups.items():
    by_cls[train_dataset.targets[idx[0]]].append(idx)
for c, glist in sorted(by_cls.items()):
    order = rng.permutation(len(glist))
    n_val_target = int(round(0.15 * sum(len(g) for g in glist)))
    n = 0
    for o in order:
        (val_idx if n < n_val_target else fit_idx).extend(glist[o])
        if n < n_val_target: n += len(glist[o])
assert not (set(tr_md5[i] for i in val_idx) & set(tr_md5[i] for i in fit_idx))
train_md5_set = set(tr_md5)
test_dup = np.array([h in train_md5_set for h in te_md5])
split_info = dict(fit=len(fit_idx), val=len(val_idx),
                  fit_per_class={classes[c]: int(sum(train_dataset.targets[i] == c for i in fit_idx)) for c in range(4)},
                  val_per_class={classes[c]: int(sum(train_dataset.targets[i] == c for i in val_idx)) for c in range(4)},
                  test_exact_dup_of_train=int(test_dup.sum()))
print(split_info)
json.dump(split_info, open("outputs/split_info.json", "w"), indent=1)

# ---- cache frozen pool4 features (conv1-conv4 are not trained, so this is exact)
model = CNNModel().to(device)
frozen = model.vgg16.features[:SPLIT].eval()
for p in frozen.parameters():
    p.requires_grad = False

def extract(ds, name):
    f = f"outputs/cache_{name}.pt"
    if os.path.exists(f):
        return torch.load(f)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    feats, t0 = [], time.time()
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            feats.append(frozen(x.to(device)).half().cpu())
            if i % 10 == 0: print(name, i, len(loader), f"{time.time()-t0:.0f}s", flush=True)
    feats = torch.cat(feats)
    torch.save(feats, f)
    return feats

Ftr = extract(train_dataset, "train")
Fte = extract(test_dataset, "test")
Ytr = torch.tensor(train_dataset.targets); Yte = torch.tensor(test_dataset.targets)

# ---- train conv5 block + classifier (same loss/optimiser family as the starter)
trainable = list(model.vgg16.features[SPLIT:].parameters()) + list(model.vgg16.classifier.parameters())
optimizer = optim.Adam(trainable, lr=1e-4)
ce = nn.CrossEntropyLoss()
EPOCHS, BS = 10, 32
fit_idx_t = torch.tensor(fit_idx); val_idx_t = torch.tensor(val_idx)

def predict(F, bs=64):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            out.append(model.head(F[i:i+bs].float().to(device)).cpu())
    return torch.cat(out)

hist, best = [], (-1, None)
for ep in range(EPOCHS):
    model.train(); frozen.eval()
    perm = fit_idx_t[torch.randperm(len(fit_idx_t))]
    tot, t0 = 0.0, time.time()
    for i in range(0, len(perm), BS):
        b = perm[i:i+BS]
        optimizer.zero_grad()
        loss = ce(model.head(Ftr[b].float().to(device)), Ytr[b].to(device))
        loss.backward(); optimizer.step()
        tot += loss.item() * len(b)
    vl = predict(Ftr[val_idx_t])
    vacc = (vl.argmax(1) == Ytr[val_idx_t]).float().mean().item()
    vloss = ce(vl, Ytr[val_idx_t]).item()
    hist.append(dict(epoch=ep+1, train_loss=tot/len(perm), val_loss=vloss, val_acc=vacc, sec=time.time()-t0))
    print(hist[-1], flush=True)
    if vacc > best[0]:
        best = (vacc, ep+1)
        torch.save(model.state_dict(), "outputs/best_model.pt")
json.dump(dict(history=hist, best_val_acc=best[0], best_epoch=best[1]), open("outputs/train_history.json", "w"), indent=1)

# ---- evaluate best checkpoint on the FULL declared test set
model.load_state_dict(torch.load("outputs/best_model.pt"))
logits = predict(Fte)
prob = torch.softmax(logits, 1).numpy(); pred = prob.argmax(1); y = Yte.numpy()
np.savez("outputs/test_predictions.npz", prob=prob, pred=pred, y=y, dup=test_dup,
         files=np.array([os.path.relpath(p, TEST_ROOT) for p, _ in test_dataset.samples]))
print("test acc", (pred == y).mean(), "dedup acc", (pred[~test_dup] == y[~test_dup]).mean())
