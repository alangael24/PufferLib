"""Train a fast, level-agnostic enemy unit CNN classifier and export pure-NumPy weights.

Reads labeled enemy tracks from dataset/rec_111948/tracks.jsonl and
dataset/training_camp/tracks.jsonl (or any --datasets paths), masks out the level
digit inside red badges so the model can NEVER overfit to card levels, trains a
compact 4-block ConvNet (48x48 RGB -> 18+ classes) in PyTorch, evaluates BOTH
per-frame AND track-level temporal-fusion accuracy on a held-out track split, and
exports BatchNorm-folded float32 weights to templates/enemy_card_cnn.npz (~650 KB)
for ~1 ms/frame pure-NumPy inference in units.py.

Usage:
    python3 deploy/clash26/train_unit_classifier.py
"""
import argparse
import collections
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

IN_SIZE = 48
CROP_SIZE = 64


def mask_badge_digits(bgr64: np.ndarray) -> np.ndarray:
    """Erase the white level digit inside enemy red badges in the upper half of a 64x64 crop.

    Prevents the CNN from memorizing card levels (e.g. lvl 1 = Cannon, lvl 6 = Barbarians)
    while preserving the unit sprite and HP bar width. Runs in <0.03 ms.
    """
    out = bgr64.copy()
    top = out[:36]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((H >= 164) | (H <= 6)) & (S >= 105) & (V >= 95)
    # Dilate red slightly to enclose the white digit inside the 12x14 crimson badge frame
    red_u8 = red.astype(np.uint8)
    closed = cv2.morphologyEx(red_u8, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        # Match a 12x14 badge (or badge + attached HP bar on its right: badge is leftmost 12 px)
        if bh >= 10 and bh <= 22 and bw >= 9 and area >= 80:
            bx0 = x + 2
            bx1 = min(x + 12, x + bw - 1)
            by0 = y + 2
            by1 = min(y + 13, y + bh - 1)
            if bx1 > bx0 and by1 > by0:
                out[by0:by1, bx0:bx1] = (55, 42, 185)  # uniform crimson fill over the digit
    return out


def preprocess_crop(bgr64: np.ndarray, augment: bool = False, rng: np.random.Generator = None) -> np.ndarray:
    """Return (3, 48, 48) float32 normalized RGB image from a 64x64 BGR crop."""
    img = mask_badge_digits(bgr64)
    if augment and rng is not None:
        # Random shift crop (48..64 -> jitter center by up to ±5 px)
        dx = int(rng.integers(-5, 6))
        dy = int(rng.integers(-5, 6))
        scale = float(rng.uniform(0.90, 1.12))
        crop_s = int(round(56 / scale))
        crop_s = max(40, min(64, crop_s))
        cx = np.clip(32 + dx, crop_s // 2, 64 - crop_s // 2)
        cy = np.clip(32 + dy, crop_s // 2, 64 - crop_s // 2)
        x0, y0 = int(cx - crop_s // 2), int(cy - crop_s // 2)
        img = img[y0:y0 + crop_s, x0:x0 + crop_s]
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
        img = cv2.resize(img, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_LINEAR)
        # Random brightness/contrast + occasional orange-tint / arena-floor color jitter
        alpha = float(rng.uniform(0.84, 1.16))
        beta = float(rng.uniform(-16.0, 16.0))
        img_f = img.astype(np.float32) * alpha + beta
        if rng.random() < 0.25:
            # Simulate enemy-half orange drag tint
            img_f[..., 0] *= float(rng.uniform(0.62, 0.85))
            img_f[..., 1] *= float(rng.uniform(0.65, 0.88))
            img_f[..., 2] = img_f[..., 2] * float(rng.uniform(0.88, 1.05)) + float(rng.uniform(10, 32))
        if rng.random() < 0.20:
            # Mild random cutout (simulates partial occlusion by swarms/projectiles)
            eh = int(rng.integers(6, 15))
            ew = int(rng.integers(6, 15))
            ey = int(rng.integers(0, IN_SIZE - eh))
            ex = int(rng.integers(0, IN_SIZE - ew))
            img_f[ey:ey + eh, ex:ex + ew] = rng.uniform(60, 190, size=(1, 1, 3))
        img_f = np.clip(img_f, 0.0, 255.0)
    else:
        # Deterministic tight 56x56 center crop -> 48x48
        img = cv2.resize(img[4:60, 4:60], (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_AREA)
        img_f = img.astype(np.float32)

    # BGR -> RGB, scale to [-1, 1]
    rgb = img_f[..., ::-1] / 127.5 - 1.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


class CropDataset(Dataset):
    def __init__(self, samples, class_to_idx, augment=False, seed=0):
        self.samples = samples  # list of (bgr64_uint8, label_idx)
        self.class_to_idx = class_to_idx
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, y = self.samples[idx]
        x = preprocess_crop(img, augment=self.augment, rng=self.rng)
        return torch.from_numpy(x), y


class EnemyCardNet(nn.Module):
    """Compact 4-block CNN (48->24->12->6->3 -> GAP 128 -> MLP 64 -> num_classes).

    Every Conv2d+BatchNorm2d folds cleanly into a single (W, b) pair for ~1 ms pure-NumPy
    inference with zero PyTorch dependency at deploy time.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(24)
        self.conv2 = nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(48)
        self.conv3 = nn.Conv2d(48, 96, 3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(96)
        self.conv4 = nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(128)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = x.mean(dim=(2, 3))
        x = self.drop(x)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    w = conv.weight.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_f = w * scale[:, None, None, None]
    b_f = beta - mean * scale
    return w_f.astype(np.float32), b_f.astype(np.float32)


def export_numpy_npz(model: EnemyCardNet, classes: list, out_path: str):
    model.eval()
    arrays = {"classes": np.array(classes)}
    for idx in (1, 2, 3, 4):
        w, b = _fold_conv_bn(getattr(model, f"conv{idx}"), getattr(model, f"bn{idx}"))
        arrays[f"c{idx}_w"] = w
        arrays[f"c{idx}_b"] = b
    arrays["fc1_w"] = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    arrays["fc1_b"] = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    arrays["fc2_w"] = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    arrays["fc2_b"] = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, **arrays)


def load_tracks(dataset_dirs):
    """Load all labeled enemy tracks (excluding junk/skip) with their 64x64 BGR crops."""
    tracks = []
    for d in dataset_dirs:
        tp = os.path.join(d, "tracks.jsonl")
        if not os.path.exists(tp):
            continue
        for line in open(tp):
            r = json.loads(line)
            lab = r.get("label")
            if not lab or lab in ("junk", "skip") or r.get("owner") != "enemy":
                continue
            imgs = []
            for cname in r["crops"]:
                if "match" in r:
                    p = os.path.join(d, "crops", f"match{r['match']}", r["track"], cname)
                else:
                    p = os.path.join(d, "crops", r["track"], cname)
                im = cv2.imread(p)
                if im is not None and im.shape[:2] == (CROP_SIZE, CROP_SIZE):
                    imgs.append(im)
            if imgs:
                group = f"m{r['match']}" if "match" in r else r.get("rec", "tc")
                tracks.append({"id": f"{group}/{r['track']}", "group": group, "label": lab, "imgs": imgs})
    return tracks


def split_tracks(tracks, val_frac=0.22, seed=42):
    """Stratified track-level train/val split (entire tracks held out; never leaks frames!)."""
    rng = random.Random(seed)
    by_cls = collections.defaultdict(list)
    for tr in tracks:
        by_cls[tr["label"]].append(tr)
    train_tr, val_tr = [], []
    for cls, tlist in sorted(by_cls.items()):
        tlist = list(tlist)
        rng.shuffle(tlist)
        if len(tlist) == 1:
            # Put single-track class in train only
            train_tr.extend(tlist)
        else:
            n_val = max(1, int(round(len(tlist) * val_frac)))
            val_tr.extend(tlist[:n_val])
            train_tr.extend(tlist[n_val:])
    return train_tr, val_tr


def build_balanced_train_samples(train_tr, class_to_idx, target_per_class=420, seed=42):
    """Cap over-represented classes (skeletons) and oversample rare classes (cannon/mega_minion/cage)."""
    rng = random.Random(seed)
    by_cls = collections.defaultdict(list)
    for tr in train_tr:
        # Cap per-track crops so one 170-frame tombstone doesn't dominate over 8 other tracks
        imgs = tr["imgs"]
        if len(imgs) > 40:
            step = max(1, len(imgs) // 40)
            imgs = imgs[::step]
        for im in imgs:
            by_cls[tr["label"]].append(im)

    samples = []
    for cls, imgs in sorted(by_cls.items()):
        cidx = class_to_idx[cls]
        if len(imgs) >= target_per_class:
            chosen = rng.sample(imgs, target_per_class)
        else:
            # Repeat rare classes (different random augs every epoch!)
            chosen = list(imgs)
            while len(chosen) < target_per_class:
                chosen.append(rng.choice(imgs))
        for im in chosen:
            samples.append((im, cidx))
    rng.shuffle(samples)
    return samples


def eval_tracks(model, val_tr, class_to_idx, device):
    model.eval()
    frame_ok, frame_tot = 0, 0
    track_ok, track_tot = 0, 0
    per_cls = collections.defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for tr in val_tr:
            y = class_to_idx[tr["label"]]
            xs = np.stack([preprocess_crop(im, augment=False) for im in tr["imgs"]], axis=0)
            logits = model(torch.from_numpy(xs).to(device)).cpu().numpy()
            preds = logits.argmax(axis=1)
            frame_ok += int((preds == y).sum())
            frame_tot += len(preds)
            # Track-level temporal logit fusion (mean logits across frames of the track)
            tr_pred = int(logits.mean(axis=0).argmax())
            track_ok += int(tr_pred == y)
            track_tot += 1
            per_cls[tr["label"]][0] += int(tr_pred == y)
            per_cls[tr["label"]][1] += 1
    return frame_ok / max(1, frame_tot), track_ok / max(1, track_tot), per_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=[
        os.path.join(HERE, "dataset/rec_111948"),
        os.path.join(HERE, "dataset/training_camp"),
    ])
    ap.add_argument("--out", default=os.path.join(HERE, "templates/enemy_card_cnn.npz"))
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    tracks = load_tracks(args.datasets)
    classes = sorted({tr["label"] for tr in tracks})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"Loaded {len(tracks)} labeled enemy tracks ({sum(len(t['imgs']) for t in tracks)} crops) "
          f"across {len(classes)} classes:")
    print(" ", classes)

    train_tr, val_tr = split_tracks(tracks, val_frac=0.22, seed=args.seed)
    print(f"Split: {len(train_tr)} train tracks, {len(val_tr)} val tracks (zero frame leakage)")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on {device}...")

    # 1. Train + evaluate on held-out validation tracks to verify true generalization!
    train_samples = build_balanced_train_samples(train_tr, class_to_idx, target_per_class=420, seed=args.seed)
    ds_train = CropDataset(train_samples, class_to_idx, augment=True, seed=args.seed)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = EnemyCardNet(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t0 = time.time()
    best_tr_acc = -1.0
    best_state = None
    best_per_cls = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_b = 0.0, 0
        for xb, yb in dl_train:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.06)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep % 4 == 0 or ep == args.epochs:
            f_acc, tr_acc, per_cls = eval_tracks(model, val_tr, class_to_idx, device)
            print(f"  ep {ep:2d}/{args.epochs} loss={tot_loss/n_b:.3f} | "
                  f"val frame_acc={100*f_acc:5.1f}%  val track_acc={100*tr_acc:5.1f}% ({time.time()-t0:.1f}s)")
            if tr_acc >= best_tr_acc:
                best_tr_acc = tr_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_per_cls = per_cls

    print(f"\n=== Best Validation Track Accuracy: {100*best_tr_acc:.1f}% ({len(val_tr)} held-out tracks) ===")
    for c in classes:
        ok, tot = best_per_cls[c]
        print(f"  {c:16s}: {ok:2d}/{tot:2d} ({100*ok/max(1,tot):5.1f}%)")

    # 2. Refit final deploy model on 100% of verified tracks (same schedule) so rare classes
    #    like mega_minion / goblin_cage / cannon get every single labeled track!
    print("\nTraining final deploy model on 100% of verified tracks...")
    full_samples = build_balanced_train_samples(tracks, class_to_idx, target_per_class=460, seed=args.seed + 1)
    ds_full = CropDataset(full_samples, class_to_idx, augment=True, seed=args.seed + 1)
    dl_full = DataLoader(ds_full, batch_size=args.batch_size, shuffle=True, num_workers=0)

    final_model = EnemyCardNet(len(classes)).to(device)
    opt2 = torch.optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs)
    for ep in range(1, args.epochs + 1):
        final_model.train()
        for xb, yb in dl_full:
            xb, yb = xb.to(device), yb.to(device)
            opt2.zero_grad()
            loss = F.cross_entropy(final_model(xb), yb, label_smoothing=0.06)
            loss.backward()
            opt2.step()
        sched2.step()

    export_numpy_npz(final_model, classes, args.out)
    sz_kb = os.path.getsize(args.out) / 1024.0
    print(f"Exported pure-NumPy CNN weights ({sz_kb:.1f} KB, {len(classes)} classes) -> {args.out}")


if __name__ == "__main__":
    main()
