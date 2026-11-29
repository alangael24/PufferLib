"""Extract unit tracks and sprite crops from a recording, one match at a time.

    python3 deploy/clash26/collect_unit_dataset.py deploy/clash26/dataset/rec_111948/decks.json

decks.json names the recording, our deck, and per match the frame range and the
opponent's 8 cards (read from the in-game Battle Log). For each match a fresh
UnitDetector runs over the battle frames; every track gets a folder of 64x64 crops
(centred on the sprite above the unit's base) and one row in tracks.jsonl:

    {"match", "track", "owner", "frames": [first, last], "n", "class" (majority),
     "deck" (the 8 cards this track must be one of), "crops": [file names],
     "feature" (mean unit_crop_feature, for clustering), "label": null}

Labels are filled in afterwards (label_unit_tracks.py). Split train/val by match.
"""
import collections
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import nav  # noqa: E402
from units import UnitDetector, expand_deck_units, unit_crop_feature  # noqa: E402

CROP = 64
BODY_UP = 22          # sprite centre sits ~22 px (450x1000) above the unit's base
MIN_FRAMES = 3        # drop tracks seen in fewer frames (flicker)


def crop_at(img, cx, cy, size=CROP):
    h, w = img.shape[:2]
    half = size // 2
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    x, y = int(round(cx)) + half, int(round(cy)) + half
    return pad[y - half:y + half, x - half:x + half]


def main():
    spec_path = os.path.abspath(sys.argv[1])
    out_dir = os.path.dirname(spec_path)
    spec = json.load(open(spec_path))
    calib = L.load_calib()
    rows = []
    np.seterr(all="ignore")
    for m in spec["matches"]:
        # A recording holds several matches (record.py: frames + "frame"/"t" rows), or one
        # match per play.py run (out/play_*: raw/<step>.png + "step"/"wall" rows).
        rec = m.get("recording", spec.get("recording"))
        rec = os.path.join(ROOT, "deploy/clash26", rec) if not os.path.isabs(rec) else rec
        # play.py runs keep the clean frames in raw/ (the top-level ones are annotated).
        frames = sorted(glob.glob(os.path.join(rec, "raw", "*.png")) or glob.glob(os.path.join(rec, "*.png")))
        times = {}
        for line in open(os.path.join(rec, "log.jsonl")):
            r = json.loads(line)
            if "frame" in r:
                times[r["frame"]] = r["t"]
            elif "step" in r:
                times[r["step"]] = r["wall"]
        if "frames" not in m:
            m["frames"] = [0, len(frames) - 1]
        det = UnitDetector()
        tracks = collections.defaultdict(list)
        f0, f1 = m["frames"]
        for k in range(f0, f1 + 1):
            img = cv2.imread(frames[k])
            if img is None:
                continue
            # Only skip explicit non-battle screens (never drop final-10s blinking-timer 'unknown' frames!)
            if nav.screen_state(img) in ("results", "trophy_road", "menu", "rate_dialog"):
                continue
            img = cv2.resize(img, (450, 1000)) if img.shape[1] != 450 else img
            res = det.detect(img, t=times.get(k, k * 0.2))
            for u in res.units:
                if u.source == "predicted":
                    continue
                px, py = L.ego_to_px(u.x, u.y, 450, 1000, calib)
                tracks[(u.owner, u.id)].append((k, px, py - BODY_UP, u.unit_class,
                                                u.hp_frac, img, u.x, u.y, u.source))
        mdir = os.path.join(out_dir, "crops", f"match{m['match']}")
        kept = 0
        for (owner, tid), obs in tracks.items():
            if len(obs) < MIN_FRAMES:
                continue
            tdir = os.path.join(mdir, f"{owner}_{tid:04d}")
            os.makedirs(tdir, exist_ok=True)
            names, feats = [], []
            for k, cx, cy, _, _, img, *_ in obs:
                name = f"{k:05d}.png"
                cv2.imwrite(os.path.join(tdir, name), crop_at(img, cx, cy))
                names.append(name)
                feats.append(unit_crop_feature(img, cx, cy))
            cls = collections.Counter(o[3] for o in obs).most_common(1)[0][0]
            deck = spec["player_deck"] if owner == "ally" else m.get("opp_deck", [])
            rows.append({
                "match": m["match"], "track": f"{owner}_{tid:04d}", "owner": owner,
                "frames": [obs[0][0], obs[-1][0]], "n": len(obs), "class": cls,
                "deck": deck, "possible_units": expand_deck_units(deck),
                "crops": names, "feature": np.mean(feats, 0).round(4).tolist(),
                "xy": [[round(o[6], 2), round(o[7], 2)] for o in obs],
                "source": collections.Counter(o[8] for o in obs).most_common(1)[0][0],
                "moved": round(float(np.hypot(*(np.ptp([[o[6], o[7]] for o in obs], 0)))), 2),
                "label": None,
            })
            kept += 1
        print(f"match {m['match']} ({m['opponent']}): {len(tracks)} tracks, kept {kept} "
              f"(>= {MIN_FRAMES} frames)")
    with open(os.path.join(out_dir, "tracks.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = collections.Counter((r["owner"], r["class"]) for r in rows)
    print(f"{len(rows)} tracks -> {out_dir}/tracks.jsonl; by owner/class: {dict(by)}")


if __name__ == "__main__":
    main()
