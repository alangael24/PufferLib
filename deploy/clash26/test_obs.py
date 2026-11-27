"""Check obs.py against the sim's compute_obs_for_side() / compute_action_mask().

    python3 deploy/clash26/test_obs.py        (from the repo root)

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
from obs import CARD_IDS, ObsBuilder  # noqa: E402

ID_TO_NAME = {}
for name, cid in CARD_IDS.items():
    ID_TO_NAME.setdefault(cid, name)

UNMODELLED = {11, 17} | set(range(24, 30)) | set(range(110, 150))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "obs_dump")
        subprocess.run(["cc", "-O0", "-w", "-Iocean/clash26", "-Isrc",
                        "-Iraylib-5.5_macos/include", os.path.join(HERE, "obs_dump.c"),
                        "-o", exe, "-Wl,-undefined,dynamic_lookup"], check=True, cwd=ROOT)
        cases = json.loads(subprocess.run([exe], capture_output=True, text=True,
                                          check=True).stdout)
    ok = True
    for k, c in enumerate(cases):
        lv = c.get("p0_level", 11)
        b = ObsBuilder(deck_id=c["deck_id"], belief="regen",
                       levels="user" if lv == -1 else None,
                       tower_level=c["tower_levels"][0] if lv != -1 else 11,
                       opp_level=c.get("p1_level", 11) if c.get("p1_level", 11) > 0 else 11,
                       opp_tower_level=c["tower_levels"][1])
        # last_t = match_time makes dt = 0, so belief and overflow stay as the sim had them.
        b.belief, b.overflow, b.last_t = c["belief"], c["overflow"], c["match_time"]
        state = {"match_time": c["match_time"], "elixir": c["elixir"], "hp": c["hp"],
                 "alive": [bool(a) for a in c["alive"]],
                 "hand": [ID_TO_NAME[i] for i in c["hand"]], "next": ID_TO_NAME[c["next"]]}
        obs, mask = b.build(state)
        want = np.array(c["obs"], dtype=np.float32)
        idx = [i for i in range(len(want)) if i not in UNMODELLED]
        diff = np.abs(obs[idx] - want[idx])
        bad = [idx[i] for i in np.flatnonzero(diff > 2e-3)]
        mask_bad = int((mask != np.array(c["mask"], dtype=bool)).sum())
        print(f"case {k}: max obs diff {diff.max():.2e}, mismatched obs idx {bad[:10]}, "
              f"mask mismatches {mask_bad}/577 (legal: sim {sum(c['mask'])}, ours {mask.sum()})")
        ok &= not bad and mask_bad == 0
    print("OBS OK" if ok else "OBS MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
