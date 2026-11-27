"""Build timer digit templates from a recording (record.py output).

The timer counts down by one second, so every change of the units digit means one
second less. Given the time shown on one anchor frame, every frame gets a label.

    python3 deploy/clash26/build_digit_templates.py out/rec_XXXX --anchor 8 --anchor-secs 166
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perception as P  # noqa: E402


def label_frames(crops, anchor, anchor_secs, thresh=0.08):
    changes, ref = [], None
    for i, c in enumerate(crops):
        if c is None:
            continue
        if ref is not None and np.abs(c[-1] - ref).mean() > thresh:
            changes.append(i)
        ref = c[-1] if ref is None or (changes and changes[-1] == i) else ref
    before = lambda i: sum(1 for c in changes if c <= i)  # noqa: E731
    base = anchor_secs + before(anchor)
    return [base - before(i) if c is not None else None for i, c in enumerate(crops)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--anchor", type=int, required=True)
    ap.add_argument("--anchor-secs", type=int, required=True)
    args = ap.parse_args()

    rec = args.rec if os.path.isabs(args.rec) else os.path.join(HERE, args.rec)
    files = sorted(glob.glob(os.path.join(rec, "*.png")))
    crops = [P.timer_digit_crops(cv2.imread(f)) for f in files]
    secs = label_frames(crops, args.anchor, args.anchor_secs)

    buckets = {d: [] for d in range(10)}
    for c, s in zip(crops, secs):
        if c is None or s is None or len(c) != 3:
            continue
        for img, d in zip(c, (s // 60, (s % 60) // 10, s % 10)):
            buckets[d].append(img)
    labels = [d for d in range(10) if buckets[d]]
    missing = [d for d in range(10) if not buckets[d]]
    templates = np.stack([np.mean(buckets[d], axis=0) for d in labels])
    os.makedirs(P.TEMPLATE_DIR, exist_ok=True)
    out = os.path.join(P.TEMPLATE_DIR, "digits.npz")
    np.savez(out, labels=np.array(labels), templates=templates)
    print(f"templates for digits {labels} (missing {missing}) -> {out}")

    reader = P.DigitReader(out)
    ok = sum(1 for f, s in zip(files, secs)
             if s is not None and reader.seconds_left(cv2.imread(f)) == s)
    print(f"self-check: {ok}/{sum(s is not None for s in secs)} frames read correctly")


if __name__ == "__main__":
    main()
