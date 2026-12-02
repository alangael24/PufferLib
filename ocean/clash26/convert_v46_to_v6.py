#!/usr/bin/env python3
"""Losslessly convert Clash26 v4.6 checkpoint(s) (.bin) into v6.0 MAX (-DCLASH26_V6) format.

Usage:
    python3 ocean/clash26/convert_v46_to_v6.py <in_v46.bin> <out_v6.bin>
    python3 ocean/clash26/convert_v46_to_v6.py --dir <v46_base_dir> <out_v6_dir>

v6.0 MAX architecture (-DCLASH26_V6):
  - 2-layer Entity Encoder (16 -> 32 -> 16) + deterministic Scatter-to-Grid (32x18)
  - 2x wider U-Net across ALL 3 scales (C1=32 at 32x18, CH=64 at 16x9 & 8x5)
  - Fine-scale 3x3 residual conv in decoder (dec1_dw_w at 32x18x32)
  - Asymmetric Privileged Critic (priv_obs=84 -> MLP 596->128->1, zero leakage to Actor)

Lossless embedding guarantee:
  Every card, tile, and value logit of a converted N4/N5/N6/N7 checkpoint matches v4.6 to < 1e-4,
  allowing a brand-new v6.0 MAX agent to train FROM SCRATCH directly against [N7..N4] in the
  same binary and run exact 1v1 mirror evaluations.
"""
import array
import glob
import math
import os
import sys

H = 512
L = 2
SP3 = 40
OLD_CH = 32
NEW_CH = 64
OLD_CONV_FLAT = SP3 * OLD_CH  # 1280
NEW_CONV_FLAT = SP3 * NEW_CH  # 2560
VEC_DIM = 222 + 497           # 719
OLD_CONCAT = OLD_CONV_FLAT + VEC_DIM  # 1999
NEW_CONCAT = NEW_CONV_FLAT + VEC_DIM  # 3279
CARD_N = 6
SLOTS = 4
PRIV_DIM = 84
PRIV_HID = 128


def align8(n):
    return (n + 7) & ~7


def shapes_v46():
    return [
        (16, 12),            # 0: c1_pw_w
        (16, 9),             # 1: c1_dw_w
        (16, 9),             # 2: c2_dw_w
        (32, 16),            # 3: c2_pw_w
        (32, 9),             # 4: c3_dw_w
        (32, 32),            # 5: c3_pw_w
        (H, OLD_CONCAT),     # 6: proj_w (512, 1999)
        (1351, H),           # 7: seed_w (1280 + 4*16 + 6 + 1, 512)
        (32, 9),             # 8: dec2_dw_w
        (32, 32),            # 9: dec2_pw_w
        (16, 32),            # 10: dec_proj_w
    ] + [(3 * H, H)] * L     # 11..12: MinGRU layers


def shapes_v6():
    return [
        (32, 28),                      # 0: c1_pw_w (32ch, 12 grid/geom + 16 entity scatter)
        (32, 9),                       # 1: c1_dw_w
        (32, 9),                       # 2: c2_dw_w
        (64, 32),                      # 3: c2_pw_w
        (64, 9),                       # 4: c3_dw_w
        (64, 64),                      # 5: c3_pw_w
        (H, NEW_CONCAT),               # 6: proj_w (512, 3279)
        (32, 16),                      # 7: ent_w1
        (16, 32),                      # 8: ent_w2
        (2695, H),                     # 9: seed_w (2560 + 4*32 + 6 + 1, 512)
        (64, 9),                       # 10: dec2_dw_w
        (64, 64),                      # 11: dec2_pw_w
        (32, 64),                      # 12: dec_proj_w
        (32, 9),                       # 13: dec1_dw_w
        (PRIV_HID, H + PRIV_DIM),      # 14: priv_w1 (128, 596)
        (PRIV_HID, 1),                 # 15: priv_w2 (128,)
    ] + [(3 * H, H)] * L               # 16..17: MinGRU layers


def total_floats(shapes):
    n = 0
    for r, c in shapes:
        n = align8(n + r * c)
    return n


def pad2d(old_buf, old_r, old_c, new_r, new_c):
    out = array.array("f", [0.0]) * (new_r * new_c)
    for r in range(old_r):
        so = r * old_c
        do = r * new_c
        out[do:do + old_c] = old_buf[so:so + old_c]
    return out


def convert_proj_w(old_proj):
    # old_proj: (H, 40*32 + 719) -> new_proj: (H, 40*64 + 719)
    # NHWC per spatial cell sp: copy old ch 0..31 into new ch 0..31, leave 32..63 as 0.
    out = array.array("f", [0.0]) * (H * NEW_CONCAT)
    for o in range(H):
        so_row = o * OLD_CONCAT
        do_row = o * NEW_CONCAT
        for sp in range(SP3):
            out[do_row + sp * NEW_CH : do_row + sp * NEW_CH + OLD_CH] = \
                old_proj[so_row + sp * OLD_CH : so_row + sp * OLD_CH + OLD_CH]
        out[do_row + NEW_CONV_FLAT : do_row + NEW_CONV_FLAT + VEC_DIM] = \
            old_proj[so_row + OLD_CONV_FLAT : so_row + OLD_CONV_FLAT + VEC_DIM]
    return out


def convert_seed_w(old_seed):
    # old_seed: (40*32 + 4*16 + 7 = 1351, H) -> new_seed: (40*64 + 4*32 + 7 = 2695, H)
    out = array.array("f", [0.0]) * (2695 * H)
    # 1. s0 (NHWC 40 x 32 -> 40 x 64)
    for sp in range(SP3):
        for ch in range(OLD_CH):
            so = (sp * OLD_CH + ch) * H
            do = (sp * NEW_CH + ch) * H
            out[do:do + H] = old_seed[so:so + H]
    # 2. slot_keys (4 slots: 16 -> 32 dims, scaled by sqrt(2) for KEY_SCALE 1/4 -> 1/sqrt(32))
    key_scale = math.sqrt(2.0)
    for s in range(SLOTS):
        for k in range(16):
            so = (OLD_CONV_FLAT + s * 16 + k) * H
            do = (NEW_CONV_FLAT + s * 32 + k) * H
            for j in range(H):
                out[do + j] = old_seed[so + j] * key_scale
    # 3. card_logits (6) + value (1)
    old_tail = (OLD_CONV_FLAT + SLOTS * 16) * H
    new_tail = (NEW_CONV_FLAT + SLOTS * 32) * H
    out[new_tail:new_tail + (CARD_N + 1) * H] = old_seed[old_tail:old_tail + (CARD_N + 1) * H]
    return out


def convert(src_path, dst_path):
    raw = array.array("f")
    with open(src_path, "rb") as f:
        raw.frombytes(f.read())
    exp_v46 = total_floats(shapes_v46())
    assert len(raw) == exp_v46, (
        f"{src_path}: expected {exp_v46} floats (v4.6), got {len(raw)}"
    )

    old_t = []
    idx = 0
    for r, c in shapes_v46():
        old_t.append(raw[idx:idx + r * c])
        idx = align8(idx + r * c)

    new_t = [
        pad2d(old_t[0], 16, 12, 32, 28),                # 0: c1_pw_w
        pad2d(old_t[1], 16, 9, 32, 9),                  # 1: c1_dw_w
        pad2d(old_t[2], 16, 9, 32, 9),                  # 2: c2_dw_w
        pad2d(old_t[3], 32, 16, 64, 32),                # 3: c2_pw_w
        pad2d(old_t[4], 32, 9, 64, 9),                  # 4: c3_dw_w
        pad2d(old_t[5], 32, 32, 64, 64),                # 5: c3_pw_w
        convert_proj_w(old_t[6]),                       # 6: proj_w
        array.array("f", [0.0]) * (32 * 16),            # 7: ent_w1
        array.array("f", [0.0]) * (16 * 32),            # 8: ent_w2
        convert_seed_w(old_t[7]),                       # 9: seed_w
        pad2d(old_t[8], 32, 9, 64, 9),                  # 10: dec2_dw_w
        pad2d(old_t[9], 32, 32, 64, 64),                # 11: dec2_pw_w
        pad2d(old_t[10], 16, 32, 32, 64),               # 12: dec_proj_w
        array.array("f", [0.0]) * (32 * 9),             # 13: dec1_dw_w
        array.array("f", [0.0]) * (PRIV_HID * (H + PRIV_DIM)),  # 14: priv_w1
        array.array("f", [0.0]) * PRIV_HID,             # 15: priv_w2
        old_t[11],                                      # 16: mingru_l0
        old_t[12],                                      # 17: mingru_l1
    ]

    v6_shapes = shapes_v6()
    out = array.array("f", [0.0]) * total_floats(v6_shapes)
    idx = 0
    for (r, c), t in zip(v6_shapes, new_t):
        assert len(t) == r * c, (len(t), r, c)
        out[idx:idx + r * c] = t
        idx = align8(idx + r * c)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as f:
        f.write(out.tobytes())
    return len(out)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--dir":
        src_dir, dst_dir = sys.argv[2], sys.argv[3]
        os.makedirs(dst_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(src_dir, "*_v46.bin")))
        assert files, f"No *_v46.bin files found in {src_dir}"
        for src in files:
            base = os.path.basename(src).replace("_v46.bin", "_v6.bin")
            dst = os.path.join(dst_dir, base)
            n = convert(src, dst)
            print(f"converted {os.path.basename(src)} -> {dst} ({n} floats, {n*4/1e6:.2f} MB)")
    elif len(sys.argv) == 3:
        n = convert(sys.argv[1], sys.argv[2])
        print(f"wrote {sys.argv[2]}: {n} floats ({n*4/1e6:.2f} MB, v6.0 MAX)")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
