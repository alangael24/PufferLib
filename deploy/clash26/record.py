"""Record stream frames from a live match (optionally playing random cards) for perception work.

    python3 deploy/clash26/record.py --seconds 60 --fps 4 --random-play 2.5

Writes deploy/clash26/out/rec_<time>/NNNN.png (stream resolution) and log.jsonl with the
capture time of each frame and every swipe sent.
"""
import argparse
import json
import os
import random
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import nav  # noqa: E402
from device import Device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--random-play", type=float, default=0,
                    help="play a random hand slot on a random own-half cell every N s (0 = off)")
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    calib = L.load_calib()
    out = os.path.join(HERE, "out", time.strftime("rec_%H%M%S"))
    os.makedirs(out)
    dev = Device()
    st = dev.stream(scale=args.scale)
    st.latest()
    log = open(os.path.join(out, "log.jsonl"), "w")
    t0 = time.time()
    next_play = t0 + 1.0
    n = 0
    while time.time() - t0 < args.seconds:
        tick = time.time()
        img, t = st.latest()
        cv2.imwrite(os.path.join(out, f"{n:04d}.png"), img)
        log.write(json.dumps({"frame": n, "t": round(t - t0, 3)}) + "\n")
        n += 1
        # Never touch the screen outside a match: after the match ends, random swipes land
        # on the results screen and the menus (they once upgraded cards with gold).
        in_battle = nav.screen_state(img) == "battle"
        if args.random_play and in_battle and tick >= next_play:
            slot = random.randrange(L.HAND_N)
            gx, gy = random.randrange(L.GRID_X), random.randrange(1, 7)  # own half, not the back row
            action = 1 + slot * L.GRID_CELLS + gy * L.GRID_X + gx
            (x1, y1), (x2, y2) = L.action_to_swipe(action, dev.width, dev.height, calib)
            dev.swipe(x1, y1, x2, y2, calib["swipe_ms"])
            log.write(json.dumps({"t": round(time.time() - t0, 3), "action": action,
                                  "slot": slot, "cell": [gx, gy]}) + "\n")
            next_play = tick + args.random_play
        time.sleep(max(0.0, 1.0 / args.fps - (time.time() - tick)))
    log.close()
    st.close()
    dev.close()
    print(f"saved {n} frames to {out}")


if __name__ == "__main__":
    main()
