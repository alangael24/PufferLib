"""Screen layout calibration: sim grid cells and hand slots <-> screen pixels.

Sim conventions (ocean/clash26/clash26.h), from our side (owner 0):
    arena 18 x 32 tiles, ego y = 0 is OUR back line (bottom of the screen),
    policy grid GRID_X x GRID_Y cells, cell = gy * GRID_X + gx: 9 x 16 cells of 2 x 2 tiles
    up to v3, 18 x 32 cells of 1 tile from v4 (set_grid() picks the checkpoint's grid),
    action 0 = wait, action 1 + slot * GRID_CELLS + cell = play hand slot `slot` on `cell`
    (v4 trains two heads, card then tile; the deploy keeps this flat index for both),
    hand slot i = i-th card from the left (a played slot is refilled in place).

All calibration values are fractions of the screen size, so they hold at any
resolution with the same aspect ratio. Defaults are rough guesses for a 9:16
portrait screen: check them with `python3 layout.py --live` and edit calib.json.
"""
import json
import os
import sys

import numpy as np

ARENA_W, ARENA_H = 18.0, 32.0
GRID_X, GRID_Y = 9, 16             # v3 default; set_grid(18, 32) for v4 checkpoints
GRID_CELLS = GRID_X * GRID_Y
HAND_N = 4
NUM_ACTIONS = 1 + HAND_N * GRID_CELLS
GRIDS = {"v3": (9, 16), "v4": (18, 32)}


def set_grid(gx, gy):
    """Switch every deploy module to a GRID_X x GRID_Y action/observation grid. Call it
    once, before building observations (load_policy() result has .grid). Modules read
    these as layout.GRID_X etc. at call time, so the change reaches all of them."""
    global GRID_X, GRID_Y, GRID_CELLS, NUM_ACTIONS
    GRID_X, GRID_Y = int(gx), int(gy)
    GRID_CELLS = GRID_X * GRID_Y
    NUM_ACTIONS = 1 + HAND_N * GRID_CELLS


def fine_grid():
    """True for the 1-tile grid (v4), whose sim legality has no half-tile river slack."""
    return GRID_X == 18
RIVER_Y0, RIVER_Y1 = 15.0, 17.0

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(HERE, "calib.json")

DEFAULT_CALIB = {
    "calibrated": False,
    # Outer edges of the 18 x 32 tile playfield (tile corners, not tower centers).
    "arena_left": 0.035,
    "arena_right": 0.965,
    "arena_top": 0.085,
    "arena_bottom": 0.790,
    # Centers of the 4 hand cards (left to right) and of the "next" card.
    "hand_x": [0.325, 0.495, 0.665, 0.835],
    "hand_y": 0.885,
    "next_xy": [0.115, 0.935],
    # Elixir bar (left/right ends and vertical center).
    "elixir_left": 0.270,
    "elixir_right": 0.965,
    "elixir_y": 0.960,
    "play_mode": "tap",
    "tap_delay_ms": 90,
    "swipe_ms": 220,
}


def load_calib(path=CALIB_PATH):
    calib = dict(DEFAULT_CALIB)
    if os.path.exists(path):
        with open(path) as f:
            calib.update(json.load(f))
    return calib


def save_calib(calib, path=CALIB_PATH):
    with open(path, "w") as f:
        json.dump(calib, f, indent=2)


def cell_to_ego(cell):
    gx, gy = cell % GRID_X, cell // GRID_X
    return (gx + 0.5) * (ARENA_W / GRID_X), (gy + 0.5) * (ARENA_H / GRID_Y)


def ego_to_px(ex, ey, w, h, c):
    """Ego tile coords (ours at the bottom) -> pixel coords in a w x h image."""
    x0, x1 = c["arena_left"] * w, c["arena_right"] * w
    y0, y1 = c["arena_top"] * h, c["arena_bottom"] * h
    return x0 + ex / ARENA_W * (x1 - x0), y1 - ey / ARENA_H * (y1 - y0)


def px_to_ego(px, py, w, h, c):
    """Pixel coords -> ego tile coords. Inverse of ego_to_px."""
    x0, x1 = c["arena_left"] * w, c["arena_right"] * w
    y0, y1 = c["arena_top"] * h, c["arena_bottom"] * h
    return (px - x0) / (x1 - x0) * ARENA_W, (y1 - py) / (y1 - y0) * ARENA_H


def cell_to_px(cell, w, h, c):
    return ego_to_px(*cell_to_ego(cell), w, h, c)


def hand_px(slot, w, h, c):
    return c["hand_x"][slot] * w, c["hand_y"] * h


def decode_action(action):
    """Action index -> None (wait) or (slot, cell)."""
    if action == 0:
        return None
    a = action - 1
    return a // GRID_CELLS, a % GRID_CELLS


# The game ignores touches in the lowest ~0.87 tile of our half (next to the bottom fence):
# calib_probe.py, 2026-11-28, rejected taps at ego y <= 0.85 and accepted them from 0.9,
# while the grass checkerboard and the river confirm the calibration itself (tile size and
# edges within ~2 px). So a play on the bottom row (1-tile grid, centre y = 0.5) is tapped
# at y = TAP_MIN_EGO_Y instead: still inside that row, so the troop lands on the same tile.
TAP_MIN_EGO_Y = 0.95


def cell_tap_px(cell, w, h, c):
    """Where to tap to play on `cell`: its centre, raised into the touchable part of the
    bottom row when needed."""
    ex, ey = cell_to_ego(cell)
    return ego_to_px(ex, max(ey, TAP_MIN_EGO_Y), w, h, c)


def action_to_swipe(action, w, h, c):
    """Action -> ((x1, y1), (x2, y2)) drag from the hand card to the cell, or None."""
    d = decode_action(action)
    if d is None:
        return None
    slot, cell = d
    return hand_px(slot, w, h, c), cell_tap_px(cell, w, h, c)


def draw_overlay(img, c, mask=None, action=None, label=None):
    """Draw the sim grid, river, hand slots and an optional action onto a copy of img."""
    import cv2

    out = img.copy()
    h, w = out.shape[:2]

    def P(ex, ey):
        x, y = ego_to_px(ex, ey, w, h, c)
        return int(round(x)), int(round(y))

    # Legal cells for any slot (union of the mask) tinted green.
    if mask is not None:
        legal = np.asarray(mask[1:], dtype=bool).reshape(HAND_N, GRID_CELLS).any(0)
        tint = out.copy()
        for cell in np.flatnonzero(legal):
            gx, gy = cell % GRID_X, cell // GRID_X
            cw, ch = ARENA_W / GRID_X, ARENA_H / GRID_Y
            cv2.rectangle(tint, P(gx * cw, (gy + 1) * ch), P((gx + 1) * cw, gy * ch),
                          (0, 200, 0), -1)
        out = cv2.addWeighted(tint, 0.25, out, 0.75, 0)

    for gx in range(GRID_X + 1):
        ex = gx * ARENA_W / GRID_X
        cv2.line(out, P(ex, 0), P(ex, ARENA_H), (255, 255, 0), 1)
    for gy in range(GRID_Y + 1):
        ey = gy * ARENA_H / GRID_Y
        cv2.line(out, P(0, ey), P(ARENA_W, ey), (255, 255, 0), 1)
    for ey in (RIVER_Y0, RIVER_Y1):
        cv2.line(out, P(0, ey), P(ARENA_W, ey), (255, 128, 0), 2)
    cv2.rectangle(out, P(0, ARENA_H), P(ARENA_W, 0), (0, 255, 255), 2)

    r = max(6, w // 40)
    for s in range(HAND_N):
        x, y = hand_px(s, w, h, c)
        cv2.circle(out, (int(x), int(y)), r, (255, 0, 255), 2)
        cv2.putText(out, str(s), (int(x) - r // 2, int(y) + r // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, r / 18, (255, 0, 255), 2)
    nx, ny = c["next_xy"]
    cv2.circle(out, (int(nx * w), int(ny * h)), r // 2, (200, 0, 200), 2)
    ey_px = int(c["elixir_y"] * h)
    cv2.line(out, (int(c["elixir_left"] * w), ey_px), (int(c["elixir_right"] * w), ey_px),
             (255, 0, 255), 2)

    sw = action_to_swipe(action, w, h, c) if action else None
    if sw:
        (x1, y1), (x2, y2) = sw
        cv2.arrowedLine(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3,
                        tipLength=0.05)
    if label or not c.get("calibrated"):
        text = label or "UNCALIBRATED: edit deploy/clash26/calib.json"
        cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def _selftest():
    """Round-trip and action-decoding checks that need no device."""
    c = dict(DEFAULT_CALIB)
    w, h = 720, 1280
    for cell in (0, 8, 67, 143):
        ex, ey = cell_to_ego(cell)
        bx, by = px_to_ego(*ego_to_px(ex, ey, w, h, c), w, h, c)
        assert abs(bx - ex) < 1e-6 and abs(by - ey) < 1e-6, cell
    assert decode_action(0) is None
    assert decode_action(1) == (0, 0)
    assert decode_action(NUM_ACTIONS - 1) == (3, GRID_CELLS - 1)
    # Cell 0 = our back-left corner: left edge, bottom of the arena.
    x, y = cell_to_px(0, w, h, c)
    assert x < w * 0.2 and y > h * 0.7, (x, y)
    # Cell 143 = enemy back-right corner: right edge, top of the arena.
    x, y = cell_to_px(143, w, h, c)
    assert x > w * 0.8 and y < h * 0.2, (x, y)
    print("layout selftest OK")


if __name__ == "__main__":
    import cv2

    args = sys.argv[1:]
    if not args or args[0] == "--selftest":
        _selftest()
        sys.exit(0)
    calib = load_calib()
    if args[0] == "--live":
        sys.path.insert(0, HERE)
        from device import Device

        dev = Device()
        st = dev.stream()
        img, _ = st.latest()
        st.close()
        dev.close()
    else:
        img = cv2.imread(args[0])
    out_path = os.path.join(HERE, "out", "overlay.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, draw_overlay(img, calib))
    print(f"saved {out_path}")
