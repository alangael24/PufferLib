"""Find where the playable area really starts and ends on screen, by placing cards.

    python3 deploy/clash26/calib_probe.py            (starts a Training Camp match)
    python3 deploy/clash26/calib_probe.py river:14.6,14.8,15.0,15.2 bottom:0.75,0.8

Taps troop cards at ego positions just inside / outside the edges of our deploy zone and
checks with the elixir bar whether the game accepted each play:
  - bottom edge (ego y = 0): taps from y = 0.1 to 1.3 in the corners;
  - river edge (ego y = 15): taps from y = 14.2 to 15.4 at the centre.
The game snaps a tap to a tile and rejects tiles outside the zone, so the lowest accepted
y and the highest accepted y show where layout.py's tile edges sit against the game's.
Training Camp only (nav.start_training); it never touches other screens.
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import nav  # noqa: E402
import perception as P  # noqa: E402
from device import Device  # noqa: E402
from obs import CARD_IDS  # noqa: E402

SPELLS = {"arrows", "fireball", "zap", "the_log", "log", "poison", "lightning", "rocket"}
PROBES = ([("bottom", x, y) for y in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3) for x in (1.0, 17.0)]
          + [("river", x, y) for y in (14.2, 14.5, 14.8, 15.1, 15.4) for x in (8.0, 10.0)])


def parse_probes(argv):
    """Optional args "edge:y1,y2,..." (x alternates per edge) to probe only those."""
    if not argv:
        return PROBES
    xs = {"bottom": (1.0, 9.0, 17.0), "river": (8.0, 10.0)}
    out = []
    for a in argv:
        if a.startswith("--"):
            continue
        edge, ys = a.split(":")
        for y in (float(v) for v in ys.split(",")):
            for x in xs[edge]:
                out.append((edge, x, y))
    return out


def frame(dev):
    return cv2.resize(dev.screenshot(), (450, 1000))


def elixir(dev, n=3):
    return float(np.median([P.read_elixir(frame(dev)) for _ in range(n)]))


def hand_now(dev, calib, n=4):
    """Hand read over n fresh frames (majority vote)."""
    ht = P.HandTracker(calib, window=n)
    for _ in range(n):
        hand, _ = ht.update(frame(dev))
    return hand


def main():
    np.seterr(all="ignore")
    calib = L.load_calib()
    specs = P.load_specs()
    cost = {name: specs["cards"][cid]["cost"] for name, cid in CARD_IDS.items()
            if cid < len(specs["cards"])}
    dev = Device()
    if nav.screen_state(frame(dev)) not in ("menu", "results", "battle"):
        sys.exit("not on the menu / results / battle screen; doing nothing")
    assert nav.start_training(dev), "could not start a Training Camp match"
    hands = P.HandTracker(calib)
    time.sleep(3)
    min_cost = 3 if "--min-cost-3" in sys.argv else 0
    results = []
    for edge, ex, ey in parse_probes(sys.argv[1:]):
        if nav.screen_state(frame(dev)) != "battle":
            print("match over")
            break
        # Wait for a troop card we can afford with some margin.
        slot = None
        for _ in range(60):
            img = frame(dev)
            hand, _ = hands.update(img)
            el = P.read_elixir(img)
            troops = [(cost.get(n, 9), s, n) for s, n in enumerate(hand)
                      if n and n not in SPELLS and n in cost and cost[n] >= min_cost]
            troops.sort()
            if troops and el >= troops[0][0] + 0.5:
                c, slot, name = troops[0]
                break
            time.sleep(0.5)
        if slot is None:
            print(f"{edge} y={ey}: no affordable troop, skipped")
            continue
        e0 = elixir(dev)
        before = hand_now(dev, calib)
        hx, hy = L.hand_px(slot, dev.width, dev.height, calib)
        tx, ty = L.ego_to_px(ex, ey, dev.width, dev.height, calib)
        t0 = time.time()
        dev.tap_play(hx, hy, tx, ty, delay_ms=calib.get("tap_delay_ms", 90))
        time.sleep(1.6)
        e1 = elixir(dev)
        after = hand_now(dev, calib)
        regen = (time.time() - t0) * 10.0 / 28.0
        spent = e0 + regen - e1
        by_elixir = spent > 0.6 * c
        by_hand = after[slot] != before[slot]      # the played slot refills with another card
        ok = by_elixir and by_hand
        unsure = by_elixir != by_hand
        results.append((edge, ex, ey, ok))
        print(f"{edge:6s} x={ex:4.1f} y={ey:4.2f} -> px ({tx:.0f}, {ty:.0f})  {name:10s} "
              f"cost {c}  elixir {e0:.1f} -> {e1:.1f}  slot {before[slot]} -> {after[slot]}  "
              f"{'ACCEPTED' if ok else 'rejected'}{'  (signals disagree)' if unsure else ''}")
        hands = P.HandTracker(calib)
        time.sleep(0.5)
    dev.close()
    for edge in ("bottom", "river"):
        acc = sorted(y for e, _, y, ok in results if e == edge and ok)
        rej = sorted(y for e, _, y, ok in results if e == edge and not ok)
        print(f"{edge}: accepted y {acc}  rejected y {rej}")


if __name__ == "__main__":
    main()
