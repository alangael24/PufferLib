"""Tiny screen-state detection and navigation to a Training Camp match.

Only for the screens met while testing (results, trophy road, main menu, battle);
coordinates are fractions of the screen, measured on 900x2000.

    python3 deploy/clash26/nav.py        # get into a Training Camp battle
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perception as P  # noqa: E402
from device import Device  # noqa: E402

_digits = None


def _patch(hsv, xf, yf, r=6):
    h, w = hsv.shape[:2]
    x, y = int(xf * w), int(yf * h)
    return hsv[y - r:y + r, x - r:x + r].reshape(-1, 3).mean(0)


def screen_state(frame):
    global _digits
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if _digits is None:
        _digits = P.DigitReader()
    if P.read_elixir(frame, hsv) >= 0 and _digits.seconds_left(frame, hsv) is not None:
        return "battle"
    hue, sat, val = _patch(hsv, 0.42, 0.825)
    if 90 < hue < 110 and sat > 120 and val > 200:
        return "results"            # light-blue OK button mid-low
    hue, sat, val = _patch(hsv, 0.42, 0.965)
    if 90 < hue < 110 and sat > 120 and val > 200:
        return "trophy_road"        # light-blue OK button at the bottom
    hue, sat, val = _patch(hsv, 0.40, 0.79)
    if 15 < hue < 35 and sat > 120 and val > 180:
        return "menu"               # yellow Battle button
    hue, sat, val = _patch(hsv, 0.5, 0.47)
    h2, s2, v2 = _patch(hsv, 0.40, 0.79)
    if sat < 40 and val < 60 and 15 < h2 < 35 and v2 < 140:
        return "rate_dialog"        # dark "Rate Clash Royale" box over a dimmed menu
    return "unknown"


def start_training(dev, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        state = screen_state(dev.screenshot())
        if state == "battle":
            return True
        if state == "results":
            dev.tap(0.5 * dev.width, 0.825 * dev.height)
        elif state == "trophy_road":
            dev.tap(0.5 * dev.width, 0.965 * dev.height)
        elif state == "rate_dialog":
            dev.tap(0.167 * dev.width, 0.548 * dev.height)   # LATER
        elif state == "menu":
            dev.tap(0.911 * dev.width, 0.085 * dev.height)   # ≡ menu
            time.sleep(1.5)
            dev.tap(0.600 * dev.width, 0.260 * dev.height)   # Training Camp
            time.sleep(1.5)
            dev.tap(0.680 * dev.width, 0.562 * dev.height)   # OK
            time.sleep(6)
        time.sleep(1.5)
    return False


if __name__ == "__main__":
    np.seterr(all="ignore")
    d = Device()
    print("state:", screen_state(d.screenshot()))
    print("in battle:", start_training(d))
    d.close()
