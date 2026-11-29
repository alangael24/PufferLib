"""Warm-start a v4.6 checkpoint (observation tail: own cycle + drill time) from a v4.4 one.

    python3 ocean/clash26/warmstart_v46.py <v4.4 .bin> <out v4.6 .bin>

Only proj changes shape: (H, 1950) -> (H, 1999). The 49 new columns (they read the
observation tail after the entities) are zeros, so the v4.4 policy is reproduced exactly;
every other weight is copied as is.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "deploy", "clash26"))
import policy as P  # noqa: E402

H, L = 512, 2


def convert(src, dst):
    w = np.fromfile(src, dtype=np.float32)
    assert len(w) == P.unet_v44_weight_count(H, L), f"{src} is not a v4.4 / v4.5 checkpoint"
    old, idx = [], 0
    for r, c in P._unet_v44_shapes(H, L):
        old.append(w[idx:idx + r * c].reshape(r, c))
        idx = P._align8(idx + r * c)
    out = np.zeros(P.unet_v46_weight_count(H, L), dtype=np.float32)
    idx = 0
    for k, (r, c) in enumerate(P._unet_v46_shapes(H, L)):
        m = old[k]
        if m.shape != (r, c):
            assert k == 6 and m.shape == (r, P.V44_CONCAT), (k, m.shape, (r, c))
            m = np.concatenate([m, np.zeros((r, c - m.shape[1]), np.float32)], 1)
        out[idx:idx + m.size] = m.reshape(-1)
        idx = P._align8(idx + m.size)
    out.tofile(dst)
    return len(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    n = convert(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]}: {n} floats (v4.6)")
