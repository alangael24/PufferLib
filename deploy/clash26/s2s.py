"""Sim2sim: play the deploy policy inside the clash26 sim and compare observation sources.

    python3 deploy/clash26/s2s.py --ckpt <ckpt.bin> --games 64 --modes full,deploy,deploy+units

Each mode runs the same seeded matches (our deck vs a random deck, mixed bot rungs) with
the NumPy policy used on the device. What the policy sees per mode:

    full           the sim's own observation (the training distribution, the ceiling)
    deploy         obs.py built from what the screen gives today (time, elixir, towers,
                   hand, next); everything else zero, as on the device
    deploy+X       deploy, plus the named slices copied from the sim's observation, to
                   measure how much each missing piece is worth. Slices:
                   grid, entities, tracker, belief, freeze, revealed, units (= grid+entities)
    ...+pgrid      unit grid (channels 0-6) rebuilt in Python from the sim's unit list with
                   the sim's encoding (checks the encoder; should match +grid)
    ...+pclass     what a detector that knows owner, position, health-bar fill and unit
                   class (air / ground / goes-for-buildings / building) gives: grid with
                   the health fraction in place of absolute HP
    ...+pnotype    owner, position and health-bar fill only: every unit in the ground
                   channel of its owner (buildings also in channel 6)
    ...+pent       entity list with only position, health fraction and owner bucket
    ...+noise      perceived units: position jitter (sd 0.4 tile) and 15% missed units
    ...+beliefself the opponent-elixir belief (obs 10) set to our own elixir (obs.py now
                   does this by default; kept so older result tables can be reproduced)
    ...+beliefregen deploy with the old regen-only belief (sits at 10)
    ...+lagK       the policy sees the observation from K steps (K x 0.25 s) earlier, like
                   screen capture + perception on the device; our own plays are applied
                   to it the way play.py does (PlayCorrection)

A mode whose win rate matches "full" means the deploy observation is not losing anything
the policy needs; the gap of "deploy" is what still has to be perceived.
"""
import argparse
import collections
import ctypes
import os
import platform
import subprocess
import sys
import tempfile
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from obs import CARD_IDS, OBS_SIZE, NUM_ACTIONS, ObsBuilder  # noqa: E402
from play import PlayCorrection  # noqa: E402
from policy import Clash26Policy  # noqa: E402

ID_TO_NAME = {}
for _n, _i in CARD_IDS.items():
    ID_TO_NAME.setdefault(_i, _n)

# Observation layout (compute_obs_for_side): see obs.py.
SLICES = {
    "belief": [10, 11],
    "revealed": [17],
    "freeze": list(range(24, 30)),
    "tracker": list(range(110, 150)),
    "grid": list(range(150, 150 + 8 * 144)),
    "entities": list(range(150 + 8 * 144, OBS_SIZE)),
}
SLICES["units"] = SLICES["grid"] + SLICES["entities"]
GRID0 = 150
ENT0 = 150 + 8 * 144
ENT_SLOTS, ENT_FEAT = 16, 14
UNIT_F = 12
MAX_UNITS = 128


def perceived_units(units, variant, rng, noise):
    """Grid channels 0-6 and the entity list from a unit list (s2s_units rows).

    variant: "exact" (the sim's encoding), "class" (class known, HP as health-bar
    fraction), "notype" (owner + position + fraction only). Returns (grid 7x144, ents).
    """
    grid = np.zeros((7, 144), dtype=np.float32)
    ents = np.zeros((2, ENT_SLOTS, ENT_FEAT), dtype=np.float32)
    cnt = [0, 0]
    for u in units:
        ally, ex, ey, hp, mhp, sh, air, tgtb, bld = u[:9]
        if noise:
            if rng.random() < 0.15:
                continue
            ex = float(np.clip(ex + rng.normal(0, 0.4), 0, 17.999))
            ey = float(np.clip(ey + rng.normal(0, 0.4), 0, 31.999))
        frac = hp / mhp if mhp > 0 else 0.0
        gx = min(max(int(ex * 9 / 18.0), 0), 8)
        gy = min(max(int(ey * 16 / 32.0), 0), 15)
        cell = gy * 9 + gx
        a = 0 if ally else 3
        if variant == "exact":
            if air:
                grid[a + 2, cell] += hp / 1600.0
            elif tgtb:
                grid[a + 0, cell] += hp / 2000.0
            else:
                grid[a + 1, cell] += (hp + sh) / 1200.0
            if bld:
                grid[6, cell] += (hp / 1200.0) * (1 if ally else -1)
        else:
            if variant == "class":
                ch = a + 2 if air else (a + 0 if tgtb else a + 1)
            else:
                ch = a + 1
            grid[ch, cell] += frac
            if bld:
                grid[6, cell] += frac * (1 if ally else -1)
        b = 0 if ally else 1
        if cnt[b] < ENT_SLOTS:
            e = ents[b, cnt[b]]
            cnt[b] += 1
            e[0], e[1], e[2] = ex / 18.0, ey / 32.0, frac
    return grid, ents


def build_lib():
    lib = os.path.join(tempfile.gettempdir(), "clash26_s2s.so")
    src = os.path.join(HERE, "s2s.c")
    hdr = os.path.join(ROOT, "ocean/clash26/clash26.h")
    if not os.path.exists(lib) or os.path.getmtime(lib) < max(os.path.getmtime(src),
                                                              os.path.getmtime(hdr)):
        if platform.system() == "Darwin":
            ray = ["-Iraylib-5.5_macos/include", "raylib-5.5_macos/lib/libraylib.a",
                   "-framework", "Cocoa", "-framework", "IOKit", "-framework", "OpenGL",
                   "-framework", "CoreVideo"]
        else:
            ray = ["-Iraylib-5.5_linux_amd64/include", "raylib-5.5_linux_amd64/lib/libraylib.a",
                   "-lGL", "-lX11", "-lm", "-lpthread", "-ldl"]
        subprocess.run(["cc", "-O2", "-w", "-shared", "-fPIC", "-Iocean/clash26", "-Isrc",
                        src, "-o", lib] + ray, check=True, cwd=ROOT)
    return lib


def load(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.s2s_new.restype = ctypes.c_void_p
    lib.s2s_new.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.s2s_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.s2s_set_opp_deck.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.s2s_set_levels.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.s2s_units.restype = ctypes.c_int
    lib.s2s_units.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    for f in ("s2s_obs", "s2s_state", "s2s_log"):
        getattr(lib, f).argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * (2 if f == "s2s_obs" else 1)
    return lib


def run(job):
    """Play `games` matches in one mode; returns (mode, games, wins, crown diff, c0, c1)."""
    lib_path, ckpt, mode, games, seed, deck, bot, greedy, opp_deck, lv = job
    np.seterr(all="ignore")
    lib = load(lib_path)
    opp_deck_id = lv["opp_deck_id"]
    env = lib.s2s_new(seed, deck, 0 if opp_deck else opp_deck_id, bot)
    if lv["p0_level"] != 11 or lv["p1_level"] != 11:
        lib.s2s_set_levels(env, lv["p0_level"], lv["p1_level"])
    if opp_deck:
        cards = np.array([CARD_IDS[c] for c in opp_deck], dtype=np.int32)
        lib.s2s_set_opp_deck(env, cards.ctypes.data_as(ctypes.c_void_p))
    policy = Clash26Policy(ckpt)
    # What deploy assumes about levels (play.py --levels): "user" for checkpoints trained
    # with the low-level profile, "none" (Lv 11) for older ones, whatever the sim runs.
    p1 = lv["p1_level"]
    builder = ObsBuilder(deck_id=deck, belief="regen" if "beliefregen" in mode else "self",
                         levels="user" if lv["obs_levels"] == "user" else None,
                         opp_level=(p1 if p1 > 0 else 5) if lv["obs_levels"] == "user" else 11,
                         opp_tower_level=(p1 if p1 > 0 else 5) if lv["obs_levels"] == "user" else None)
    rng = np.random.default_rng(seed)
    parts = mode.split("+")
    lag = sum(int(p[3:]) for p in parts if p.startswith("lag"))
    PERC = {"pgrid", "pclass", "pnotype", "pent", "noise", "beliefself", "beliefregen"}
    perc = {p for p in parts if p in PERC}
    extra = [p for p in parts[1:] if not p.startswith("lag") and p not in PERC] \
        if mode.startswith("deploy") else []
    units = np.zeros(MAX_UNITS * UNIT_F, dtype=np.float32)
    variant = "exact" if "pgrid" in perc else "class" if "pclass" in perc else \
        "notype" if "pnotype" in perc else None
    correction = PlayCorrection(builder.cards)
    history = collections.deque(maxlen=lag + 1)
    played = collections.Counter()
    copy_idx = np.array(sorted({i for e in extra for i in SLICES[e]}), dtype=np.int64)
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    mask = np.zeros(NUM_ACTIONS, dtype=np.uint8)
    st = np.zeros(20, dtype=np.float32)
    logv = np.zeros(5, dtype=np.float32)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    done_games = 0
    while done_games < games:
        lib.s2s_obs(env, ptr(obs), ptr(mask))
        lib.s2s_state(env, ptr(st))
        now = float(st[0])
        state = {"match_time": now, "elixir": float(st[1]),
                 "hp": [float(x) for x in st[2:8]], "alive": [bool(x) for x in st[8:14]],
                 "hand": [ID_TO_NAME[int(x)] for x in st[14:18]],
                 "next": ID_TO_NAME[int(st[18])]}
        pu = None
        if perc - {"beliefself", "beliefregen"}:
            nu = lib.s2s_units(env, ptr(units), MAX_UNITS)
            rows = units[:nu * UNIT_F].reshape(nu, UNIT_F)
            pu = perceived_units(rows, variant or "class", rng, "noise" in perc)
        history.append((obs.copy(), mask.astype(bool), state, pu))
        seen_obs, seen_mask, seen, seen_pu = history[0]  # what perception reports now
        if mode.startswith("full"):
            o, m = seen_obs, seen_mask
        else:
            seen = dict(seen, hand=list(seen["hand"]), match_time=now)
            if lag:
                seen = correction.apply(now, seen)
            o, m = builder.build(seen)
            if len(copy_idx):
                o[copy_idx] = seen_obs[copy_idx]
            if "beliefself" in perc:
                o[10], o[11] = o[0], 0.0
            if seen_pu is not None:
                g, e = seen_pu
                if variant:
                    o[GRID0:GRID0 + 7 * 144] = g.reshape(-1)
                if "pent" in perc:
                    o[ENT0:ENT0 + 2 * ENT_SLOTS * ENT_FEAT] = e.reshape(-1)
        a, _, _ = policy.act(o, m, greedy=greedy, rng=rng)
        if a:
            slot = (a - 1) // 144
            card = (seen if not mode.startswith("full") else state)["hand"][slot]
            played[card] += 1
            if not mode.startswith("full"):
                builder.note_play(now, (a - 1) % 144)
                if lag and card is not None:
                    correction.note(now, seen, slot)
        if lib.s2s_step(env, int(a)):
            done_games += 1
            policy.reset()
            builder.reset()
            correction.reset()
            history.clear()
    lib.s2s_log(env, ptr(logv))
    return (mode, *[float(x) for x in logv], dict(played))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deck", type=int, default=9)
    ap.add_argument("--bot", type=int, default=-1, help="-1 mixed rungs, 0..3 fixed")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--modes", default="full,deploy")
    ap.add_argument("--opp-deck-id", type=int, default=-1,
                    help="sim deck id for the bot (-1 random meta deck; 10 ARENABEAT, 11 ARENABAIT)")
    ap.add_argument("--p0-level", type=int, default=11,
                    help="sim card/tower levels for us: 1..15, -1 = low-level user profile")
    ap.add_argument("--p1-level", type=int, default=11,
                    help="sim levels for the bot: 1..15, -2 = random 4..7")
    ap.add_argument("--obs-levels", choices=("none", "user"), default="none",
                    help="levels deploy assumes when building the observation (play.py --levels)")
    ap.add_argument("--opp-deck", default="",
                    help="comma-separated 8 card names for the bot (default: random sim deck)")
    args = ap.parse_args()
    lib_path = build_lib()
    modes = args.modes.split(",")
    per = max(1, args.games // args.workers)
    # Same seeds for every mode, so modes face the same opponents and decks.
    opp = args.opp_deck.split(",") if args.opp_deck else None
    assert opp is None or len(opp) == 8, "--opp-deck needs 8 cards"
    lv = {"opp_deck_id": args.opp_deck_id, "p0_level": args.p0_level, "p1_level": args.p1_level,
          "obs_levels": args.obs_levels}
    jobs = [(lib_path, args.ckpt, m, per, 1000 + w, args.deck, args.bot, args.greedy, opp, lv)
            for m in modes for w in range(args.workers)]
    # spawn, not fork: forking after NumPy/Accelerate has started can deadlock on macOS.
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(run, jobs, chunksize=1)
    print(f"{'mode':34s} games   win%   crown diff   crowns us/bot   plays/game (giant)")
    for m in modes:
        rows = [x for x in res if x[0] == m]
        r = np.array([x[1:6] for x in rows]).sum(0)
        n = r[0]
        played = collections.Counter()
        for x in rows:
            played.update(x[6])
        print(f"{m:34s} {n:5.0f}  {100 * r[1] / n:5.1f}  {r[2] / n:+10.2f}   "
              f"{r[3] / n:.2f} / {r[4] / n:.2f}      {sum(played.values()) / n:5.1f} "
              f"({played['giant'] / n:.1f})")


if __name__ == "__main__":
    main()
