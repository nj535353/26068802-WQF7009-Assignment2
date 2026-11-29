"""GPU version: full fine-tuning of VGG16 (all layers, as in the starter 05_lrp.py) with light augmentation.
Validation split from TRAINING only, grouped by MD5; best-val-accuracy checkpoint evaluated on the FULL test set."""
import json, os, time
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
import torchvision, torchvision.transforms as transforms
from brain_common import *

seed_all()
NW = int(os.environ.get("NUM_WORKERS", "2"))  # 0 on Windows (no fork)
torch.backends.cudnn.benchmark = False
os.makedirs("outputs", exist_ok=True)
print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
train_eval_ds, test_dataset = datasets()
TF_AUG = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(),
                             transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.1, contrast=0.1),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
train_aug_ds = torchvision.datasets.ImageFolder(root=TRAIN_ROOT, transform=TF_AUG)
print("class_to_idx train:", train_eval_ds.class_to_idx)
print("class_to_idx test :", test_dataset.class_to_idx)
print("n_train", len(train_eval_ds), "n_test", len(test_dataset))
classes = train_eval_ds.classes

tr_md5 = [md5(p) for p, _ in train_eval_ds.samples]
te_md5 = [md5(p) for p, _ in test_dataset.samples]
groups = defaultdict(list)
for i, h in enumerate(tr_md5): groups[h].append(i)
rng = np.random.RandomState(SEED)
by_cls = defaultdict(list)
for h, idx in groups.items(): by_cls[train_eval_ds.targets[idx[0]]].append(idx)
val_idx, fit_idx = [], []
for c, glist in sorted(by_cls.items()):
    order = rng.permutation(len(glist)); target_n = int(round(0.15 * sum(len(g) for g in glist))); n = 0
    for o in order:
        if n < target_n: val_idx.extend(glist[o]); n += len(glist[o])
        else: fit_idx.extend(glist[o])
assert not (set(tr_md5[i] for i in val_idx) & set(tr_md5[i] for i in fit_idx))
test_dup = np.array([h in set(tr_md5) for h in te_md5])
split_info = dict(fit=len(fit_idx), val=len(val_idx),
                  fit_per_class={classes[c]: int(sum(train_eval_ds.targets[i] == c for i in fit_idx)) for c in range(4)},
                  val_per_class={classes[c]: int(sum(train_eval_ds.targets[i] == c for i in val_idx)) for c in range(4)},
                  test_exact_dup_of_train=int(test_dup.sum()))
print(split_info); json.dump(split_info, open("outputs/split_info.json", "w"), indent=1)

g = torch.Generator().manual_seed(SEED)
BS = int(os.environ.get("BATCH", "32"))
AMP = os.environ.get("AMP", "0") == "1" and torch.cuda.is_available()
print("batch", BS, "amp", AMP, flush=True)
train_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_aug_ds, fit_idx), batch_size=BS, shuffle=True,
                                           num_workers=NW, generator=g)
val_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_eval_ds, val_idx), batch_size=64, num_workers=NW)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=NW)  # whole test set

model = CNNModel().to(device)
ce = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5)  # same optimiser / lr as the starter
scaler = torch.cuda.amp.GradScaler(enabled=AMP)  # mixed precision for training only (6 GB laptop GPU)
EPOCHS = 10

def run_eval(loader):
    model.eval(); L, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out = model(x.to(device))
            L.append(out.float().cpu()); Y.append(y)
    return torch.cat(L), torch.cat(Y)

hist, best = [], (-1, None)
for ep in range(EPOCHS):
    model.train(); tot, n, t0 = 0.0, 0, time.time()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            loss = ce(model(x), y)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        tot += loss.item() * len(y); n += len(y)
    vl, vy = run_eval(val_loader)
    vacc = (vl.argmax(1) == vy).float().mean().item()
    hist.append(dict(epoch=ep + 1, train_loss=tot / n, val_loss=ce(vl, vy).item(), val_acc=vacc, sec=time.time() - t0))
    print(hist[-1], flush=True)
    if torch.cuda.is_available(): print("max_mem_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
    if vacc > best[0]:
        best = (vacc, ep + 1); torch.save(model.state_dict(), "outputs/best_model.pt")
json.dump(dict(history=hist, best_val_acc=best[0], best_epoch=best[1], epochs=EPOCHS), open("outputs/train_history.json", "w"), indent=1)

model.load_state_dict(torch.load("outputs/best_model.pt"))
logits, yy = run_eval(test_loader)
prob = torch.softmax(logits, 1).numpy(); pred = prob.argmax(1); y = yy.numpy()
np.savez("outputs/test_predictions.npz", prob=prob, pred=pred, y=y, dup=test_dup, logits=logits.numpy(),
         files=np.array([os.path.relpath(p, TEST_ROOT) for p, _ in test_dataset.samples]))
print("test acc", (pred == y).mean(), "dedup acc", (pred[~test_dup] == y[~test_dup]).mean())
