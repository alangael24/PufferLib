"""Check the NumPy policy matches the C net bit-for-bit (within fp tolerance): the v4.6
U-Net (policy.Clash26V46Policy vs puffercpu.c forward_clash26, parity_dump_v46.c) or the
original 1750-obs PufferNet (parity_dump.c).

Run from the repo root:
    python3 deploy/clash26/test_parity.py checkpoints/clash26/<run>/<step>.bin
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policy import (Clash26Policy, Clash26V46Policy, Clash26V6Policy, NUM_ACTIONS,  # noqa: E402
                    OBS_SIZE, load_policy)

STEPS = 16


def run_dump(src, weights, out, flags=()):
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "dump")
        subprocess.run(["cc", "-O2", "-w", *flags, "-o", exe, os.path.join(HERE, src), "-lm"],
                       check=True)
        subprocess.run([exe, weights, out, str(STEPS)], check=True)


def main_v46(pol, weights, v6=False):
    dec_out = 6 + 4 * 576 + 1    # card logits (ability last), 4 x 576 tiles, value
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "ref.bin")
        if v6:
            run_dump("parity_dump_v6.c", weights, out, ("-DCLASH26_V6",))
        else:
            run_dump("parity_dump_v46.c", weights, out)
        ref = np.fromfile(out, dtype=np.float32).reshape(STEPS, pol.obs_size + dec_out)
    worst, same_argmax = 0.0, 0
    for t in range(STEPS):
        want = ref[t, pol.obs_size:]
        card, tiles, value = pol.forward(ref[t, :pol.obs_size])
        got = np.concatenate([card, [pol.ability_logit], tiles.reshape(-1), [value]])
        worst = max(worst, float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-6)))
        same_argmax += int(np.argmax(got[:-1]) == np.argmax(want[:-1]))
    return worst, same_argmax


def main(weights):
    pol = load_policy(weights)
    if isinstance(pol, Clash26V46Policy):
        v6 = isinstance(pol, Clash26V6Policy)
        worst, same_argmax = main_v46(pol, weights, v6)
        print(f"{'v6' if v6 else 'v4.6'} U-Net: steps={STEPS} max_rel_err={worst:.2e} argmax_match={same_argmax}/{STEPS}")
        ok = worst < 1e-4 and same_argmax == STEPS
        print("PARITY OK" if ok else "PARITY FAIL")
        return 0 if ok else 1
    if not isinstance(pol, Clash26Policy) or type(pol) is not Clash26Policy:
        sys.exit(f"{weights}: {type(pol).__name__} has no C parity dump (only v4.6 and the "
                 "original 1750-obs net)")
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "parity_dump")
        out = os.path.join(tmp, "ref.bin")
        subprocess.run(["cc", "-O2", "-o", exe, os.path.join(HERE, "parity_dump.c"), "-lm"],
                       check=True)
        subprocess.run([exe, weights, out, str(STEPS)], check=True)
        ref = np.fromfile(out, dtype=np.float32).reshape(STEPS, OBS_SIZE + NUM_ACTIONS + 1)

    pol = Clash26Policy(weights)
    worst = 0.0
    same_argmax = 0
    for t in range(STEPS):
        obs = ref[t, :OBS_SIZE]
        want = ref[t, OBS_SIZE:]
        logits, value = pol.forward(obs)
        got = np.append(logits, value)
        err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-6))
        worst = max(worst, err)
        same_argmax += int(np.argmax(logits) == np.argmax(want[:-1]))
    print(f"steps={STEPS} max_rel_err={worst:.2e} argmax_match={same_argmax}/{STEPS}")
    ok = worst < 1e-4 and same_argmax == STEPS
    print("PARITY OK" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
