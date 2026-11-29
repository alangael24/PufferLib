"""Warm-start a v4.4 checkpoint (109 cards + champion ability) from a v4.2 / v4.3 one.

    python3 ocean/clash26/warmstart_v44.py <v4.3 .bin> <out v4.4 .bin>

Only two matrices change shape; every other weight is copied as is:
  proj (H, 1883) -> (H, 1950): the observation prefix grows 155 -> 222. Columns are inserted
      as zeros for the 3 new champion globals (after the 18 v4 globals) and the 64 new cards in
      the opponent tracker (after the 45 old ones), so the v4.3 policy is reproduced exactly
      on any state without the new features.
  seed (1350, H) -> (1351, H): a zero row for the champion-ability card logit, placed after the
      5 v4.3 card logits and before the value row.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "deploy", "clash26"))
import policy as P  # noqa: E402

H, L = 512, 2
OLD_PREFIX, NEW_PREFIX = 155, 222
OLD_GLOBAL, NEW_GLOBAL = 18, 21
OLD_OPP, NEW_OPP = 45, 109
CONV = P.V4_CONV_FLAT
SEED_CARDS = CONV + P.SLOTS * P.V42_C1        # first card-logit row


def prefix_map():
    """new prefix index for each old prefix index (0..154)."""
    m = []
    for i in range(OLD_PREFIX):
        if i < OLD_GLOBAL:
            m.append(i)
        else:
            m.append(i + (NEW_GLOBAL - OLD_GLOBAL))   # towers, hand, next, opp tracker (45)
    assert m[-1] == NEW_GLOBAL + 12 + 64 + 16 + OLD_OPP - 1
    return m


def convert(src, dst):
    w = np.fromfile(src, dtype=np.float32)
    assert len(w) == P.unet_v42_weight_count(H, L), f"{src} is not a v4.2/v4.3 checkpoint"
    old = []
    idx = 0
    for r, c in P._unet_v42_shapes(H, L):
        old.append(w[idx:idx + r * c].reshape(r, c))
        idx = P._align8(idx + r * c)
    new = []
    for k, (r, c) in enumerate(P._unet_v44_shapes(H, L)):
        o = old[k]
        if (r, c) == o.shape:
            new.append(o)
            continue
        m = np.zeros((r, c), dtype=np.float32)
        if k == 6:      # proj: columns [conv | prefix | entities]
            m[:, :CONV] = o[:, :CONV]
            for i, j in enumerate(prefix_map()):
                m[:, CONV + j] = o[:, CONV + i]
            m[:, CONV + NEW_PREFIX:] = o[:, CONV + OLD_PREFIX:]
        elif k == 7:    # seed rows: [s0 | keys | 5 cards | value] -> [.. | 6 cards | value]
            m[:SEED_CARDS + 5] = o[:SEED_CARDS + 5]
            m[SEED_CARDS + 6] = o[SEED_CARDS + 5]
        else:
            raise AssertionError(f"unexpected shape change at {k}: {o.shape} -> {(r, c)}")
        new.append(m)
    out = np.zeros(P.unet_v44_weight_count(H, L), dtype=np.float32)
    idx = 0
    for m in new:
        out[idx:idx + m.size] = m.reshape(-1)
        idx = P._align8(idx + m.size)
    out.tofile(dst)
    return len(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    n = convert(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]}: {n} floats (v4.4)")
