"""Check the NumPy policy matches the C PufferNet bit-for-bit (within fp tolerance).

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
from policy import Clash26Policy, NUM_ACTIONS, OBS_SIZE  # noqa: E402

STEPS = 16


def main(weights):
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
