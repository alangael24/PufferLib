"""Check obs.py against the sim's compute_obs_for_side() / compute_action_mask().

    python3 deploy/clash26/test_obs.py        (from the repo root)

Runs once per sim version: v3 (9x16 grid, sim_v3/clash26.h) and v4 (18x32, clash26.h).

Compares every index that obs.py models; indices it leaves at zero on purpose
(belief spread, revealed count, freeze/slow, opponent tracker, unit grid, entities)
are skipped. States have no units, so the sim's grid/entities are zero there too.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
from obs import CARD_IDS, ObsBuilder  # noqa: E402
from s2s import SIM_HEADER_DIR  # noqa: E402

ID_TO_NAME = {}
for name, cid in CARD_IDS.items():
    ID_TO_NAME.setdefault(cid, name)

from perception import load_specs  # noqa: E402
from s2s import SIM_V44_DIR  # noqa: E402


def unmodelled(specs):
    """Obs indices the screen cannot give: belief spread, revealed count, tower freeze flags,
    opponent tracker (and v4.4's champion globals, always 0 for our deck)."""
    g = int(specs.get("obs_global", 18))
    nc = specs["num_cards"]
    return {11, 17} | set(range(g + 6, g + 12)) | set(range(g + 92, g + 92 + nc))


def check(grid, hdr=None, specs=None):
    L.set_grid(*grid)
    hdr = hdr or SIM_HEADER_DIR[grid]
    specs = specs or load_specs()
    UNMODELLED = unmodelled(specs)
    ids = {}
    from obs import card_ids_for
    for n, i in card_ids_for(specs).items():
        ids.setdefault(i, n)
    print(f"-- sim grid {grid[0]}x{grid[1]} ({hdr})")
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "obs_dump")
        subprocess.run(["cc", "-O0", "-w", "-I" + hdr, "-Iocean/clash26", "-Isrc",
                        "-Iraylib-5.5_macos/include", os.path.join(HERE, "obs_dump.c"),
                        "-o", exe, "-Wl,-undefined,dynamic_lookup"], check=True, cwd=ROOT)
        cases = json.loads(subprocess.run([exe], capture_output=True, text=True,
                                          check=True).stdout)
    ok = True
    for k, c in enumerate(cases):
        lv = c.get("p0_level", 11)
        b = ObsBuilder(deck_id=c["deck_id"], belief="regen", specs=specs,
                       levels="user" if lv == -1 else None,
                       tower_level=c["tower_levels"][0] if lv != -1 else 11,
                       opp_level=c.get("p1_level", 11) if c.get("p1_level", 11) > 0 else 11,
                       opp_tower_level=c["tower_levels"][1])
        # last_t = match_time makes dt = 0, so belief and overflow stay as the sim had them.
        b.belief, b.overflow, b.last_t = c["belief"], c["overflow"], c["match_time"]
        state = {"match_time": c["match_time"], "elixir": c["elixir"], "hp": c["hp"],
                 "alive": [bool(a) for a in c["alive"]],
                 "hand": [ids[i] for i in c["hand"]], "next": ids[c["next"]]}
        for i, cid in enumerate(c.get("plays", [])):
            b.note_cycle(ids[cid], c["match_time"] - 20.0 + i)
        obs, mask = b.build(state)
        want = np.array(c["obs"], dtype=np.float32)
        if len(obs) < len(want) and specs.get("layout") == "v44":
            want = want[:len(obs)]      # v4.6 sim: the v4.4 layout is its prefix (no tail)
        idx = [i for i in range(len(want)) if i not in UNMODELLED]
        diff = np.abs(obs[idx] - want[idx])
        bad = [idx[i] for i in np.flatnonzero(diff > 2e-3)]
        mask_bad = int((mask != np.array(c["mask"], dtype=bool)).sum())
        print(f"case {k}: max obs diff {diff.max():.2e}, mismatched obs idx {bad[:10]}, "
              f"mask mismatches {mask_bad}/{len(mask)} (legal: sim {sum(c['mask'])}, "
              f"ours {mask.sum()})")
        ok &= not bad and mask_bad == 0 and len(obs) == len(want)
    return ok


def main():
    v44 = load_specs(os.path.join(HERE, "specs_v44.json"))
    v46 = load_specs(os.path.join(HERE, "specs_v46.json"))
    ok = all([check(g) for g in ((9, 16), (18, 32))] + [check((18, 32), SIM_V44_DIR, v44),
                                                         check((18, 32), SIM_V44_DIR, v46)])
    print("OBS OK" if ok else "OBS MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
