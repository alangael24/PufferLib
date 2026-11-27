"""Automatically harvest labeled unit prototypes from rec_* recordings for card classification.

Uses each recording's log.jsonl (played slot + target cell + timestamp) together with
perception.CardMatcher to identify which card we deployed, then tracks the newly spawned
ally unit near cell_to_ego(cell) across the following ~3 seconds to collect multi-view
HOG+HSV sprite descriptors (unit_crop_feature).

Usage:
    python3 deploy/clash26/build_unit_prototypes.py
    python3 deploy/clash26/build_unit_prototypes.py --out templates/unit_prototypes.npz
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import nav  # noqa: E402
import perception as P  # noqa: E402
import units as U  # noqa: E402
from obs import CARD_IDS  # noqa: E402

SPELL_CARDS = {"fireball", "arrows", "zap", "poison", "log", "the_log", "lightning", "rocket", "goblin_barrel"}


def find_real_deploys(rec_dir: str, matcher: P.CardMatcher, calib: dict):
    """Return list of (card_name, deploy_t, deploy_frame, ex, ey) for plays that actually fired."""
    log_path = os.path.join(rec_dir, "log.jsonl")
    if not os.path.exists(log_path):
        return []
    frames, actions = {}, []
    with open(log_path) as f:
        for line in f:
            d = json.loads(line)
            if "frame" in d:
                frames[d["frame"]] = float(d["t"])
            elif "action" in d:
                actions.append(d)
    if not frames:
        return []
    max_f = max(frames)
    deploys = []
    for a in actions:
        fb = max((fr for fr, t in frames.items() if t <= a["t"]), default=0)
        imb = cv2.imread(os.path.join(rec_dir, f"{fb:04d}.png"))
        if imb is None or nav.screen_state(imb) != "battle":
            continue
        card, sim = matcher.match(P.hand_crop(imb, a["slot"], calib))
        if not card or card == "empty" or sim < 0.72 or card in SPELL_CARDS:
            continue
        # Confirm the card actually deployed (slot turned empty or changed within ~1.4 s)
        fired = False
        for ff in range(fb + 1, min(max_f + 1, fb + 14)):
            if frames.get(ff, 0.0) - a["t"] > 1.5:
                break
            imf = cv2.imread(os.path.join(rec_dir, f"{ff:04d}.png"))
            if imf is None:
                continue
            cf, _ = matcher.match(P.hand_crop(imf, a["slot"], calib))
            if cf == "empty" or cf != card:
                fired = True
                break
        if not fired:
            continue
        gx, gy = a["cell"]
        ex, ey = L.cell_to_ego(gy * L.GRID_X + gx)
        deploys.append((card, float(a["t"]), fb, ex, ey))
    return deploys


def harvest_recording(rec_dir: str, matcher: P.CardMatcher, calib: dict, max_frames: int = 0):
    """Run UnitDetector on a recording and collect labeled (card, owner, feat) from our deploys."""
    deploys = find_real_deploys(rec_dir, matcher, calib)
    if not deploys:
        return defaultdict(list)

    frames_t = {}
    with open(os.path.join(rec_dir, "log.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if "frame" in d:
                frames_t[d["frame"]] = float(d["t"])

    det = U.UnitDetector(calib=calib, prototype_path="/nonexistent")
    # Track IDs that have been linked to a known deployed card
    track_to_card = {}
    samples = defaultdict(list)
    max_f = min(max(frames_t) + 1, max_frames) if max_frames > 0 else max(frames_t) + 1

    for fn in range(max_f):
        fp = os.path.join(rec_dir, f"{fn:04d}.png")
        if not os.path.exists(fp):
            continue
        img = cv2.imread(fp)
        if fn % 10 == 0 and nav.screen_state(img) != "battle":
            break
        t = frames_t.get(fn, fn * 0.25)
        res = det.detect(img, t=t)
        bgr = det._normalize(img)

        # Link newly spawned ally tracks to deploys from 0.7..2.4 s ago near (ex, ey)
        for card, dt_play, _, dex, dey in deploys:
            age = t - dt_play
            if not (0.75 <= age <= 2.4):
                continue
            for u in res.units:
                if u.owner != "ally" or u.id in track_to_card or u.source == "predicted":
                    continue
                if math.hypot(u.x - dex, u.y - dey) <= 2.6:
                    track_to_card[u.id] = (card, dt_play)

        # Harvest sprite crop features for linked tracks (after deploy clock ends, for ~3.5 s)
        for u in res.units:
            if u.id not in track_to_card or u.source in ("clock", "predicted"):
                continue
            card, dt_play = track_to_card[u.id]
            age = t - dt_play
            if 1.4 <= age <= 5.0:
                x0, y0, x1, y1 = u.bbox_px
                if x1 > x0 and y1 > y0:
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1) + (6.0 if u.source == "badge" else 0.0)
                    feat = U.unit_crop_feature(bgr, cx, cy)
                    if float(np.linalg.norm(feat)) > 0.5:
                        samples[card].append(feat)

    return samples


def select_prototypes(feats: np.ndarray, k: int = 8) -> np.ndarray:
    """Select up to k diverse medoid/representative prototypes via greedy farthest-point + medoid."""
    n = len(feats)
    if n <= k:
        return feats
    # Start from the global medoid (most typical view)
    with np.errstate(all="ignore"):
        sims = feats @ feats.T
    chosen = [int(np.argmax(sims.sum(axis=1)))]
    while len(chosen) < k:
        max_sim = sims[:, chosen].max(axis=1)
        # Pick the sample least covered by current prototypes (skip extreme outliers)
        order = np.argsort(max_sim)
        # Take the 15th percentile least similar so single noisy crops aren't chosen
        pick = int(order[min(len(order) - 1, max(0, int(0.15 * len(order))))])
        if pick in chosen:
            for idx in order:
                if int(idx) not in chosen:
                    pick = int(idx)
                    break
        chosen.append(pick)
    return feats[chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "templates", "unit_prototypes.npz"))
    ap.add_argument("--per-card", type=int, default=8)
    args = ap.parse_args()

    calib = L.load_calib()
    m_new = P.CardMatcher("cards")
    m_old = P.CardMatcher("old_deck/cards")

    rec_specs = [
        ("rec_083919", m_new, 395),
        ("rec_084117", m_new, 56),
        ("rec_235156", m_old, 575),
        ("rec_233722", m_old, 355),
    ]

    all_samples = defaultdict(list)
    for rec, matcher, maxf in rec_specs:
        rdir = os.path.join(HERE, "out", rec)
        if not os.path.isdir(rdir):
            continue
        s = harvest_recording(rdir, matcher, calib, max_frames=maxf)
        counts = {k: len(v) for k, v in s.items()}
        print(f"{rec}: harvested {counts}")
        for k, v in s.items():
            all_samples[k].extend(v)

    cards_out, owners_out, feats_out = [], [], []
    for card, flist in sorted(all_samples.items()):
        if len(flist) < 3:
            continue
        arr = np.stack(flist).astype(np.float32)
        protos = select_prototypes(arr, k=args.per_card)
        for p in protos:
            cards_out.append(card)
            # Mark as "any" so visual appearance also generalizes to enemy counterparts
            # (with ally prototypes matching ally best and enemy matching shape/color)
            owners_out.append("ally")
            feats_out.append(p)
        print(f"  {card:16s}: {len(flist):4d} samples -> {len(protos)} prototypes (in CARD_IDS: {card in CARD_IDS})")

    if not feats_out:
        print("No prototypes collected.")
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        cards=np.array(cards_out),
        owners=np.array(owners_out),
        feats=np.stack(feats_out).astype(np.float32),
    )
    print(f"Saved {len(cards_out)} prototypes across {len(set(cards_out))} cards -> {args.out}")


if __name__ == "__main__":
    main()
