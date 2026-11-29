"""Matchup sweep: play a checkpoint in sim2sim against every sim meta deck and a set of
random 8-card decks, and report behaviour per matchup so weaknesses show up as patterns.

    python3 deploy/clash26/matchup_sweep.py --ckpt checkpoints/clash26/v2_phaseB/X.bin

Uses the deploy-realistic observation by default (live unit encoder + detector noise +
2-frame lag, opponent tracker as the sim keeps it). Per matchup: win %, crowns, 3-crown
losses, card usage (Giant per game), time at full elixir, which tower falls first and when.
For random decks it also ranks opponent cards by how much their presence lowers our win %.
All per-game rows go to out/sweeps/<run>.json so later checkpoints can be compared.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2s  # noqa: E402

REALISTIC = "deploy+plive+noise+lag2+tracker+belief+revealed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=48, help="games per meta deck")
    ap.add_argument("--random-decks", type=int, default=32)
    ap.add_argument("--games-random", type=int, default=8, help="games per random deck")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deck", type=int, default=9, help="our deck (9 = GIANTBEAT)")
    ap.add_argument("--bot", type=int, default=3, help="bot rung 0..3, -1 mixed")
    ap.add_argument("--mode", default=REALISTIC)
    ap.add_argument("--p0-level", type=int, default=-1)
    ap.add_argument("--p1-level", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    specs = s2s.load_specs()
    deck_names = {d["id"]: d["name"] for d in specs["decks"]}
    grid = s2s.ckpt_grid(args.ckpt)     # v3 9x16 or v4 18x32: picks the sim build too
    s2s.configure(grid)
    lib_path = s2s.build_lib(grid)
    lv = {"opp_deck_id": -1, "p0_level": args.p0_level, "p1_level": args.p1_level,
          "obs_levels": "user" if args.p0_level == -1 else "none"}
    jobs, labels = [], []
    per_job = 6
    seed = 1000 + args.seed * 100000
    for d in sorted(deck_names):
        for k in range(0, args.games, per_job):
            n = min(per_job, args.games - k)
            jobs.append((lib_path, args.ckpt, args.mode, n, seed, args.deck, args.bot, False,
                         None, dict(lv, opp_deck_id=d)))
            labels.append((deck_names[d], None))
            seed += 1
    rng = np.random.default_rng(args.seed)
    card_names = [s2s.ID_TO_NAME[c] for c in range(s2s.NUM_CARDS)]
    for r in range(args.random_decks):
        cards = [card_names[i] for i in rng.choice(len(card_names), 8, replace=False)]
        jobs.append((lib_path, args.ckpt, args.mode, args.games_random, seed, args.deck,
                     args.bot, False, cards, lv))
        labels.append((f"RANDOM{r:02d}", cards))
        seed += 1

    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(s2s.run, jobs, chunksize=1)
    print(f"{len(jobs)} jobs in {time.time() - t0:.0f} s, mode {args.mode}, bot {args.bot}, "
          f"grid {grid[0]}x{grid[1]}")

    rows = []
    for (name, cards), (job, out) in zip(labels, zip(jobs, res)):
        opp_cards = cards or [s2s.ID_TO_NAME[c] for c in
                              next(d["cards"] for d in specs["decks"] if d["name"] == name)]
        for g in out[7]:
            rows.append(dict(g, matchup=name, opp_cards=opp_cards))

    def summarize(gs):
        n = len(gs)
        plays = collections.Counter()
        for g in gs:
            plays.update(g["plays"])
        lost = [g["lost"] for g in gs if g["lost"]]
        lost_t = np.median([x[0] for x in lost]) if lost else float("nan")
        lost_side = collections.Counter(x[1] for x in lost)
        return {
            "n": n,
            "win": 100 * np.mean([g["win"] for g in gs]),
            "cr_us": np.mean([g["crowns_us"] for g in gs]),
            "cr_bot": np.mean([g["crowns_bot"] for g in gs]),
            "lose3": 100 * np.mean([g["crowns_bot"] >= 3 for g in gs]),
            "no_tower": 100 * np.mean([g["took"] is None and g["crowns_us"] == 0 for g in gs]),
            "t_end": np.mean([g["t_end"] for g in gs]),
            "plays": sum(plays.values()) / n,
            "giant": plays["giant"] / n,
            "full": 100 * np.mean([g["full"] / max(g["steps"], 1) for g in gs]),
            "lost_pct": 100 * len(lost) / n, "lost_t": lost_t,
            "lost_side": "/".join(f"{k[0]}{v}" for k, v in lost_side.most_common()),
            "usage": plays,
        }

    by = collections.defaultdict(list)
    for r in rows:
        by[r["matchup"] if not r["matchup"].startswith("RANDOM") else "RANDOM (all)"].append(r)
    hdr = (f"{'matchup':14s} {'n':>4s} {'win%':>6s} {'crowns':>11s} {'3cr-L%':>6s} "
           f"{'0-tow%':>6s} {'t_end':>5s} {'plays':>5s} {'giant':>5s} {'full%':>5s} "
           f"{'lostT%':>6s} {'@t':>4s}  first lost")
    print(hdr)
    order = sorted(by, key=lambda k: summarize(by[k])["win"])
    for k in order:
        s = summarize(by[k])
        print(f"{k:14s} {s['n']:4d} {s['win']:6.1f} {s['cr_us']:4.2f} / {s['cr_bot']:4.2f} "
              f"{s['lose3']:6.1f} {s['no_tower']:6.1f} {s['t_end']:5.0f} {s['plays']:5.1f} "
              f"{s['giant']:5.2f} {s['full']:5.1f} {s['lost_pct']:6.1f} {s['lost_t']:4.0f}  "
              f"{s['lost_side']}")
    allg = summarize(rows)
    print("\nour card usage per game (all): " + ", ".join(
        f"{c} {v / allg['n']:.1f}" for c, v in allg["usage"].most_common()))

    # Opponent cards that hurt us most: win % with the card in the bot's deck vs without.
    rnd = [r for r in rows if r["matchup"].startswith("RANDOM")]
    if rnd:
        base = np.mean([r["win"] for r in rnd])
        eff = []
        for c in card_names:
            w = [r["win"] for r in rnd if c in r["opp_cards"]]
            wo = [r["win"] for r in rnd if c not in r["opp_cards"]]
            if len(w) >= 8 and wo:
                eff.append((100 * (np.mean(w) - np.mean(wo)), c, len(w)))
        eff.sort()
        print(f"\nrandom decks: win {100 * base:.1f}% over {len(rnd)} games; opponent cards "
              f"by effect on our win % (with - without):")
        print("  worst: " + ", ".join(f"{c} {d:+.0f} (n={n})" for d, c, n in eff[:8]))
        print("  best:  " + ", ".join(f"{c} {d:+.0f} (n={n})" for d, c, n in eff[-5:][::-1]))

    out = args.out or os.path.join(
        HERE, "out", "sweeps",
        f"{os.path.basename(args.ckpt).replace('.bin', '')}_{time.strftime('%m%d_%H%M%S')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"ckpt": args.ckpt, "mode": args.mode, "bot": args.bot, "grid": list(grid),
                   "p0_level": args.p0_level, "p1_level": args.p1_level, "games": rows}, f)
    print(f"\nper-game rows: {out}")


if __name__ == "__main__":
    main()
