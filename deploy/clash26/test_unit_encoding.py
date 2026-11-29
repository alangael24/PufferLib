"""Check units.encode_units_to_obs() against the sim's own unit grid and entity list.

    python3 deploy/clash26/test_unit_encoding.py

Plays seeded matches in the sim (s2s.c), turns the sim's visible units into
UnitDetection objects as a perfect detector would report them (owner, position,
health-bar fraction, card), encodes them, and compares grid channels 0-6 and entity
features 0-8 with compute_obs_for_side(). Frames with spawned token units (no card in
the hand set) or shields (not visible as a fraction) are skipped. Runs for both sim
grids: v3 (9x16) and v4 (18x32).
"""
import ctypes
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2s  # noqa: E402
from s2s import ID_TO_NAME  # noqa: E402
from obs import ObsBuilder  # noqa: E402
from units import UnitDetection, encode_units_to_obs  # noqa: E402

CLASS = lambda air, tgtb, bld: "building" if bld else "air" if air else \
    "targets_buildings" if tgtb else "ground"  # noqa: E731


def check(grid):
    np.seterr(all="ignore")
    s2s.configure(grid)
    lib = s2s.load(s2s.build_lib(grid))
    cells = s2s.L.GRID_CELLS
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    grid0 = 110 + s2s.NUM_CARDS                       # after the opponent card tracker
    obs = np.zeros(s2s.OBS_SIZE, np.float32)
    mask = np.zeros(s2s.L.NUM_ACTIONS, np.uint8)
    raw = np.zeros(s2s.MAX_UNITS * s2s.UNIT_F, np.float32)
    rng = np.random.default_rng(0)
    worst_g, worst_e, frames, units_seen = 0.0, 0.0, 0, 0
    # Seeds 0-3 at tournament level; 4-5 with card levels (our low-level profile vs Lv 6),
    # encoded with the same level scales ObsBuilder uses on the device.
    for seed in range(6):
        env = lib.s2s_new(seed, 9, -1, 3)
        scale = None
        if seed >= 4:
            lib.s2s_set_levels(env, -1, 6)
            scale = ObsBuilder(deck_id=9, levels="user", opp_level=6).scale
        for _ in range(2500):
            lib.s2s_obs(env, ptr(obs), ptr(mask))
            n = lib.s2s_units(env, ptr(raw), s2s.MAX_UNITS)
            rows = raw[:n * s2s.UNIT_F].reshape(n, s2s.UNIT_F)
            if n and (rows[:, 9] >= s2s.NUM_CARDS).sum() == 0 and (rows[:, 5] > 0).sum() == 0:
                dets = [UnitDetection(id=i, owner="ally" if r[0] else "enemy", x=float(r[1]),
                                      y=float(r[2]), hp_frac=float(r[3] / r[4]),
                                      unit_class=CLASS(r[6], r[7], r[8]),
                                      card=ID_TO_NAME[int(r[9])]) for i, r in enumerate(rows)]
                g, e = encode_units_to_obs(dets, [], scale=scale)
                sim_g = obs[grid0:grid0 + 7 * cells].reshape(7, cells)
                sim_e = obs[grid0 + 8 * cells:].reshape(2, 16, 14)
                worst_g = max(worst_g, float(np.abs(g[:7] - sim_g).max()))
                worst_e = max(worst_e, float(np.abs(e[..., :9] - sim_e[..., :9]).max()))
                frames += 1
                units_seen += n
            legal = np.flatnonzero(mask)
            lib.s2s_step(env, int(rng.choice(legal)) if rng.random() < 0.1 else 0)
    print(f"grid {grid[0]}x{grid[1]}: {frames} frames, {units_seen} units: max grid diff "
          f"{worst_g:.2e}, max entity diff (features 0-8) {worst_e:.2e}")
    return worst_g < 1e-4 and worst_e < 1e-4


def main():
    ok = all([check(g) for g in ((9, 16), (18, 32))])
    print("UNIT ENCODING OK" if ok else "UNIT ENCODING MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
