"""Collect card templates from a recording.

Step 1 (cluster): group the *coloured* (affordable) hand-card crops and the "Next" icon
crops of a recording into clusters and write one preview image per kind:

    python3 deploy/clash26/build_card_templates.py cluster out/rec_XXXX[,out/rec_YYYY]

Step 2 (save): after looking at the previews, map cluster numbers to card names in a JSON
file ({"hand": {"0": "valkyrie", ...}, "next": {...}}; use "empty"/"skip" for non-cards)
and save the templates:

    python3 deploy/clash26/build_card_templates.py save out/rec_XXXX labels.json
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import perception as P  # noqa: E402
import nav  # noqa: E402

SAT_MIN = 45     # Skeletons art is mostly white: keep this low
SIM_MIN = 0.9


def cluster(crops):
    reps, members = [], []
    for k, cr in enumerate(crops):
        v = P.card_feature(cr)
        sims = [float(v @ r) for r in reps]
        if sims and max(sims) > SIM_MIN:
            members[int(np.argmax(sims))].append(k)
        else:
            reps.append(v)
            members.append([k])
    return members


def collect(rec):
    calib = L.load_calib()
    hand, nxt = [], []
    for f in sorted(glob.glob(os.path.join(rec, "*.png"))):
        img = cv2.imread(f)
        if nav.screen_state(img) != "battle":    # results / menus are not hand cards
            continue
        for s in range(L.HAND_N):
            cr = P.hand_crop(img, s, calib)
            if P.is_coloured(cr, SAT_MIN):
                hand.append(cr)
        cr = P.next_crop(img, calib)
        if P.is_coloured(cr, SAT_MIN):
            nxt.append(cr)
    return {"hand": hand, "next": nxt}


def preview(crops, members, path):
    if not members:
        return
    tiles = []
    for k, m in enumerate(members):
        t = cv2.resize(crops[m[0]], (64, 70)).copy()
        cv2.putText(t, str(k), (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    big = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imwrite(path, cv2.resize(big, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def main():
    mode, rec = sys.argv[1], sys.argv[2]
    # Several recordings can be pooled: out/rec_A,out/rec_B
    data = {"hand": [], "next": []}
    for r in rec.split(","):
        r = r if os.path.isabs(r) else os.path.join(HERE, r)
        for kind, crops in collect(r).items():
            data[kind] += crops
    groups = {kind: cluster(crops) for kind, crops in data.items()}
    if mode == "cluster":
        for kind, crops in data.items():
            path = os.path.join(HERE, "out", f"clusters_{kind}.png")
            preview(crops, groups[kind], path)
            print(f"{kind}: {len(crops)} coloured crops, {len(groups[kind])} clusters "
                  f"{[len(m) for m in groups[kind]]} -> {path}")
        return
    with open(sys.argv[3]) as f:
        labels = json.load(f)
    for kind, crops in data.items():
        out_dir = os.path.join(P.TEMPLATE_DIR, "cards" if kind == "hand" else "next")
        os.makedirs(out_dir, exist_ok=True)
        for k, m in enumerate(groups[kind]):
            name = labels[kind].get(str(k), "skip")
            if name == "skip":
                continue
            # Medoid of the cluster: the member most similar to all others.
            feats = np.stack([P.card_feature(crops[i]) for i in m])
            best = m[int(np.argmax((feats @ feats.T).sum(1)))]
            cv2.imwrite(os.path.join(out_dir, f"{name}__{k}.png"), crops[best])
        print(f"saved {kind} templates -> {out_dir}")


if __name__ == "__main__":
    main()
