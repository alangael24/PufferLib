"""Label enemy unit tracks from collect_unit_dataset.py, a cluster at a time.

    python3 deploy/clash26/label_unit_tracks.py cluster deploy/clash26/dataset/rec_111948
    python3 deploy/clash26/label_unit_tracks.py apply   deploy/clash26/dataset/rec_111948 labels.json

cluster: keeps enemy tracks that are real units (>= 5 frames, not a static detection on a
tower), groups them per match with spherical k-means on the mean crop feature, and writes
one montage per match (out/clusters_matchN.png: a row per cluster, a tile per track) plus
clusters.json. Each cluster must be one of that opponent's 8 cards (decks.json).

apply: labels.json maps "match.cluster" -> card name (or "junk"), with optional per-track
overrides "match/track" -> card. Writes the label into tracks.jsonl and prints counts.
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOWERS = [(3.5, 25.5), (14.5, 25.5), (9, 29), (3.5, 6.5), (14.5, 6.5), (9, 3)]
MAX_TILES = 14


def keep(r):
    if r["owner"] != "enemy" or r["n"] < 5:
        return False
    x, y = np.median(np.array(r["xy"]), 0)
    on_tower = min(np.hypot(x - tx, y - ty) for tx, ty in TOWERS) < 2.6
    return not (r["moved"] < 0.6 and on_tower)


def kmeans(x, k, seed=0, iters=50, restarts=5):
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    best, best_score = None, -1e9
    rng = np.random.default_rng(seed)
    for _ in range(restarts):
        c = x[rng.choice(len(x), k, replace=False)]
        for _ in range(iters):
            a = np.argmax(x @ c.T, 1)
            for j in range(k):
                if (a == j).any():
                    c[j] = x[a == j].mean(0)
                    c[j] /= np.linalg.norm(c[j]) + 1e-8
        score = float((x * c[a]).sum())
        if score > best_score:
            best, best_score = a, score
    return best


def tile(base, r):
    im = cv2.imread(os.path.join(base, f"match{r['match']}", r["track"],
                                 r["crops"][len(r["crops"]) // 2]))
    im = cv2.resize(im, (80, 80), interpolation=cv2.INTER_NEAREST)
    cv2.putText(im, r["track"][-4:], (2, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
    return im


def cluster(ds):
    rows = [json.loads(line) for line in open(os.path.join(ds, "tracks.jsonl"))]
    out = {}
    for m in sorted({r["match"] for r in rows}):
        sel = [r for r in rows if r["match"] == m and keep(r)]
        k = min(16, max(2, len(sel) // 5))
        a = kmeans(np.array([r["feature"] for r in sel], dtype=np.float32), k, seed=m)
        lines = []
        for j in range(k):
            members = [r for r, c in zip(sel, a) if c == j]
            if not members:
                continue
            members.sort(key=lambda r: -r["n"])
            out[f"{m}.{j}"] = [r["track"] for r in members]
            tiles = [tile(os.path.join(ds, "crops"), r) for r in members[:MAX_TILES]]
            tiles += [np.zeros_like(tiles[0])] * (MAX_TILES - len(tiles))
            head = np.zeros((80, 70, 3), np.uint8)
            cv2.putText(head, f"{m}.{j}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(head, f"n={len(members)}", (4, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            lines.append(np.hstack([head] + tiles))
        cv2.imwrite(os.path.join(HERE, "out", f"clusters_match{m}.png"), np.vstack(lines))
        print(f"match {m}: {len(sel)} tracks in {k} clusters -> out/clusters_match{m}.png")
    json.dump(out, open(os.path.join(ds, "clusters.json"), "w"), indent=1)


def apply(ds, labels_path):
    labels = json.load(open(labels_path))
    clusters = json.load(open(os.path.join(ds, "clusters.json")))
    lab = {}
    for key, tracks in clusters.items():
        m = int(key.split(".")[0])
        for t in tracks:
            lab[(m, t)] = labels.get(key)
    for key, card in labels.items():
        if "/" in key:
            m, t = key.split("/")
            lab[(int(m), t)] = card
    path = os.path.join(ds, "tracks.jsonl")
    rows = [json.loads(line) for line in open(path)]
    counts = {}
    for r in rows:
        r["label"] = lab.get((r["match"], r["track"]))
        if r["label"]:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1]))))


if __name__ == "__main__":
    if sys.argv[1] == "cluster":
        cluster(sys.argv[2])
    else:
        apply(sys.argv[2], sys.argv[3])
