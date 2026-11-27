"""Live Training Camp play-execution benchmark: send N test plays and count elixir drops.

Usage (start a Training Camp match in MuMu first):
    python3 deploy/clash26/bench_exec.py --plays 20 --play-mode tap --tap-delay-ms 90
    python3 deploy/clash26/bench_exec.py --plays 20 --play-mode swipe --swipe-ms 220

Waits until a battle screen is active, then plays N affordable cards at safe backline cells
spaced cleanly apart, monitoring perceived elixir and hand slots for 2.0 s after each play
to measure exact registration rate and confirmation latency.
"""
import argparse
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
from obs import CARD_IDS, ObsBuilder, elixir_rate  # noqa: E402
from play import PlayCorrection  # noqa: E402

# Safe backline / mid-back cells on our side of the arena (never overlapping towers)
SAFE_CELLS = [20, 24, 30, 32, 39, 41]


def main():
    ap = argparse.ArgumentParser(description="Measure live card-play registration rate in Training Camp.")
    ap.add_argument("--plays", type=int, default=20, help="Number of test plays to send")
    ap.add_argument("--play-mode", choices=("tap", "swipe"), default=None,
                    help="Input method (default: calib.json play_mode)")
    ap.add_argument("--tap-delay-ms", type=int, default=None,
                    help="Pause in ms between card tap and cell tap")
    ap.add_argument("--swipe-ms", type=int, default=None,
                    help="Swipe duration in ms for --play-mode swipe")
    ap.add_argument("--gap", type=float, default=2.2,
                    help="Minimum seconds between test plays")
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="Overall timeout in seconds")
    args = ap.parse_args()

    calib = L.load_calib()
    play_mode = args.play_mode or calib.get("play_mode", "tap")
    tap_delay_ms = calib.get("tap_delay_ms", 90) if args.tap_delay_ms is None else args.tap_delay_ms
    swipe_ms = calib.get("swipe_ms", 220) if args.swipe_ms is None else args.swipe_ms

    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)
    hands = P.HandTracker(calib)
    digits = P.DigitReader()
    dev = Device()
    st = dev.stream(scale=0.5)
    st.latest()

    print(f"Waiting for Training Camp battle... (mode={play_mode}, tap_delay={tap_delay_ms}ms, "
          f"swipe={swipe_ms}ms, target={args.plays} plays)")

    t0 = time.time()
    last_send = -1e9
    latencies = []
    results = []
    overtime = False
    last_secs = None

    try:
        while len(results) < args.plays and (time.time() - t0) < args.timeout:
            tick = time.time()
            frame, _ = st.latest()
            if nav.screen_state(frame) != "battle":
                time.sleep(0.25)
                continue
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            secs = digits.seconds_left(frame, hsv)
            if secs is None:
                time.sleep(0.25)
                continue
            if last_secs is not None and not overtime and last_secs < 15 and secs > last_secs + 60:
                overtime = True
            last_secs = secs
            match_time = float(np.clip((300.0 - secs) if overtime else (180.0 - secs), 0.0, 300.0))

            hand, nxt = hands.update(frame)
            el = P.read_elixir(frame, hsv)
            perceived = {"elixir": el, "hand": list(hand), "next": nxt}
            events = corr.reconcile(tick, match_time, perceived)
            for ev in events:
                results.append(ev)
                if ev["status"] == "confirmed":
                    latencies.append(ev["latency"])
                    print(f"[{len(results):2d}/{args.plays}] OK   slot={ev['slot']} ({ev['card']:10s}) "
                          f"via={ev['via']:6s} lat={ev['latency']:.2f}s (el={el:.1f})")
                else:
                    print(f"[{len(results):2d}/{args.plays}] DROP slot={ev['slot']} ({ev['card']:10s}) "
                          f"after {ev['latency']:.2f}s (el={el:.1f})")

            # Only send next play when no previous test play is still pending confirmation
            if (len(results) + len(corr.plays) < args.plays
                    and not corr.plays
                    and (tick - last_send) >= args.gap):
                chosen = None
                for slot, cname in enumerate(hand):
                    cid = CARD_IDS.get(cname)
                    if cid is None:
                        continue
                    cost = builder.cards[cid]["cost"]
                    if el >= cost + 0.3:  # clear margin above cost so card is definitely colored
                        chosen = (slot, cname, cost)
                        break
                if chosen is not None:
                    slot, cname, cost = chosen
                    cell = SAFE_CELLS[(len(results) + len(corr.plays)) % len(SAFE_CELLS)]
                    action = 1 + slot * L.GRID_CELLS + cell
                    (x1, y1), (x2, y2) = L.action_to_swipe(action, dev.width, dev.height, calib)
                    if play_mode == "tap":
                        dev.tap_play(x1, y1, x2, y2, delay_ms=tap_delay_ms)
                    else:
                        dev.swipe(x1, y1, x2, y2, swipe_ms)
                    state = {"match_time": match_time, "elixir": el, "hand": list(hand), "next": nxt}
                    corr.note(tick, state, slot, cell=cell, perceived_elixir=el)
                    last_send = tick
                    print(f"  -> sent #{corr.sent_count}: slot={slot} ({cname}, cost={cost}) -> cell={cell} el={el:.1f}")

            time.sleep(max(0.0, 0.25 - (time.time() - tick)))
    finally:
        st.close()
        dev.close()

    n_tot = len(results)
    n_ok = sum(1 for r in results if r["status"] == "confirmed")
    n_drop = n_tot - n_ok
    pct = 100.0 * n_ok / max(1, n_tot)
    print("\n=== Execution Summary ===")
    print(f"Mode: {play_mode} (tap_delay={tap_delay_ms}ms, swipe={swipe_ms}ms)")
    print(f"Entered: {n_ok}/{n_tot} ({pct:.1f}%), Dropped: {n_drop}/{n_tot} ({100.0 - pct:.1f}%)")
    if latencies:
        arr = np.array(latencies)
        print(f"Confirm latency: median={np.median(arr):.2f}s, p95={np.percentile(arr, 95):.2f}s, max={arr.max():.2f}s")


if __name__ == "__main__":
    main()
