"""NumPy port of the PufferNet CPU forward pass (src/puffercpu.c) for clash26.

Architecture: Linear encoder -> N x MinGRU (bias-free, highway) -> Linear decoder.
The decoder's last output is the value head; the rest are action logits.
Weight file: flat fp32, tensors in this order, each padded to a multiple of 8 floats:
    encoder  (hidden, obs)
    decoder  (num_actions + 1, hidden)
    mingru_l (3 * hidden, hidden)   for l in range(num_layers)

Also the v3 (9x16 U-Net) and v4 (18x32 3-scale U-Net, card + tile heads) networks below.
load_policy() picks the class from the file size; every policy has .grid = (GRID_X, GRID_Y)
for layout.set_grid(), and act() takes / returns the flat action layout of layout.py.
"""
import os

import numpy as np

OBS_SIZE = 1750
NUM_ACTIONS = 577  # v2/v3: 1 noop + 4 hand slots * 144 grid cells (v4: Clash26V4Policy)


def _align8(n):
    return (n + 7) & ~7


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _mingru_step(gru, state, x):
    """Bias-free MinGRU layers with highway, as mingru() in puffercpu.c. Updates state."""
    H = state.shape[1]
    for l in range(len(gru)):
        c = gru[l] @ x
        hid, gate, hw = c[:H], c[H:2 * H], c[2 * H:]
        s = state[l]
        h_tilde = np.where(hid >= 0.0, hid + 0.5, _sigmoid(hid))
        out = s + _sigmoid(gate) * (h_tilde - s)
        hw_s = _sigmoid(hw)
        state[l] = out
        x = hw_s * out + (1.0 - hw_s) * x
    return x


class Clash26Policy:
    grid = (9, 16)

    def __init__(self, path, hidden=768, num_layers=2, obs_size=None,
                 num_actions=NUM_ACTIONS):
        """obs_size None: read it from the file size (1750 for 40-card checkpoints,
        1755 once the sim has 45 cards: the opponent card tracker has one slot per card)."""
        w = np.fromfile(path, dtype=np.float32)
        if obs_size is None:
            rest = _align8((num_actions + 1) * hidden) + num_layers * _align8(3 * hidden * hidden)
            obs_size = (len(w) - rest) // hidden
        self.hidden = hidden
        self.num_layers = num_layers
        self.obs_size = obs_size
        self.num_actions = num_actions

        idx = 0

        def take(rows, cols):
            nonlocal idx
            t = w[idx:idx + rows * cols].reshape(rows, cols)
            idx = _align8(idx + rows * cols)
            return t

        self.enc = take(hidden, obs_size)
        self.dec = take(num_actions + 1, hidden)
        self.gru = [take(3 * hidden, hidden) for _ in range(num_layers)]
        if idx != len(w):
            raise ValueError(f"{path}: expected {idx} floats, file has {len(w)}")
        self.reset()

    def reset(self):
        """Zero the recurrent state. Call at the start of every match."""
        self.state = np.zeros((self.num_layers, self.hidden), dtype=np.float32)

    def forward(self, obs):
        """One recurrent step. Returns (logits[num_actions], value). Advances the state."""
        # NumPy 2.0 + macOS Accelerate emits spurious FP warnings on every matmul.
        with np.errstate(all="ignore"):
            return self._forward(obs)

    def _forward(self, obs):
        x = self.enc @ np.asarray(obs, dtype=np.float32)
        H = self.hidden
        for l in range(self.num_layers):
            c = self.gru[l] @ x
            hidden, gate, hw = c[:H], c[H:2 * H], c[2 * H:]
            s = self.state[l]
            h_tilde = np.where(hidden >= 0.0, hidden + 0.5, _sigmoid(hidden))
            out = s + _sigmoid(gate) * (h_tilde - s)
            hw_s = _sigmoid(hw)
            self.state[l] = out
            x = hw_s * out + (1.0 - hw_s) * x
        y = self.dec @ x
        return y[:-1], float(y[-1])

    def act(self, obs, mask=None, greedy=True, temperature=1.0, rng=None):
        """Pick an action index. `mask` is a bool/uint8 array of legal actions."""
        logits, value = self.forward(obs)
        logits = logits.astype(np.float64)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if not mask.any():
                return 0, value, logits
            logits = np.where(mask, logits, -np.inf)
        if greedy:
            return int(np.argmax(logits)), value, logits
        rng = rng or np.random.default_rng()
        z = logits / max(temperature, 1e-6)
        p = np.exp(z - z.max())
        p /= p.sum()
        return int(rng.choice(len(p), p=p)), value, logits


# --- v3: spatial U-Net encoder + per-card pointer decoder (src/puffercpu.c, Clash26Net) ---
# Weight file order (each tensor padded to a multiple of 8 floats):
#   c1_pw (32, 10)  c1_dw (32, 9)  c2_dw (32, 9)  c2_pw (48, 32)  c3_dw (48, 9)  c3_pw (32, 48)
#   proj (hidden, 1883)  seed (1410, hidden)  dec_dw (32, 9)  dec_pw (32, 32)
#   mingru_l (3 * hidden, hidden) for l in range(num_layers)
GRID_H, GRID_W, SP = 16, 9, 144
GRID_OFF, GRID_CH, ENT_DIM = 155, 8, 448
GRID_END = GRID_OFF + GRID_CH * SP
C1, C2, C3, DEC_C, SLOTS, DEC_KEYS = 32, 48, 32, 32, 4, 128
C2_H, C2_W = 8, 5
CONV_FLAT = C2_H * C2_W * C3
CONCAT = CONV_FLAT + GRID_OFF + ENT_DIM
SEED_OUT = CONV_FLAT + DEC_KEYS + 2
KEY_SCALE = 0.176776695


def _unet_shapes(hidden, num_layers):
    return ([(C1, 10), (C1, 9), (C1, 9), (C2, C1), (C2, 9), (C3, C2),
             (hidden, CONCAT), (SEED_OUT, hidden), (DEC_C, 9), (DEC_C, DEC_C)]
            + [(3 * hidden, hidden)] * num_layers)


def unet_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


def _dw3x3(x, w, stride, resid=False, relu=False):
    """Depthwise 3x3, pad 1. x (H, W, C) NHWC, w (C, 9)."""
    H, W, C = x.shape
    OH, OW = (H - 1) // stride + 1, (W - 1) // stride + 1
    p = np.zeros((H + 2, W + 2, C), dtype=np.float32)
    p[1:-1, 1:-1] = x
    out = np.zeros((OH, OW, C), dtype=np.float32)
    for kh in range(3):
        for kw in range(3):
            out += p[kh:kh + stride * (OH - 1) + 1:stride,
                     kw:kw + stride * (OW - 1) + 1:stride] * w[:, kh * 3 + kw]
    if resid:
        out += x
    return np.maximum(out, 0.0) if relu else out


class Clash26UNetPolicy:
    """NumPy port of forward_clash26() in src/puffercpu.c (v3 checkpoints)."""
    grid = (9, 16)

    def __init__(self, path, hidden=512, num_layers=2, num_actions=NUM_ACTIONS):
        w = np.fromfile(path, dtype=np.float32)
        if len(w) != unet_weight_count(hidden, num_layers):
            raise ValueError(f"{path}: {len(w)} floats, U-Net H={hidden} L={num_layers} "
                             f"needs {unet_weight_count(hidden, num_layers)}")
        self.hidden, self.num_layers = hidden, num_layers
        self.obs_size = GRID_END + ENT_DIM
        self.num_actions = num_actions
        idx, ts = 0, []
        for r, c in _unet_shapes(hidden, num_layers):
            ts.append(w[idx:idx + r * c].reshape(r, c))
            idx = _align8(idx + r * c)
        (self.c1_pw, self.c1_dw, self.c2_dw, self.c2_pw, self.c3_dw, self.c3_pw,
         self.proj, self.seed_w, self.dec_dw, self.dec_pw) = ts[:10]
        self.gru = ts[10:]
        rr, cc = np.meshgrid(np.arange(GRID_H), np.arange(GRID_W), indexing="ij")
        self.coords = np.stack([rr / 15.0, cc / 8.0], -1).astype(np.float32)
        self.reset()

    def reset(self):
        self.state = np.zeros((self.num_layers, self.hidden), dtype=np.float32)

    def forward(self, obs):
        with np.errstate(all="ignore"):
            return self._forward(np.asarray(obs, dtype=np.float32))

    def _forward(self, ob):
        grid = ob[GRID_OFF:GRID_END].reshape(GRID_CH, GRID_H, GRID_W).transpose(1, 2, 0)
        stem = np.concatenate([grid, self.coords], -1)                    # (16, 9, 10)
        f0 = np.maximum(stem @ self.c1_pw.T, 0.0)
        f1 = _dw3x3(f0, self.c1_dw, 1, resid=True, relu=True)
        f2 = np.maximum(_dw3x3(f1, self.c2_dw, 2) @ self.c2_pw.T, 0.0)    # (8, 5, 48)
        f3 = np.maximum(_dw3x3(f2, self.c3_dw, 1) @ self.c3_pw.T, 0.0)    # (8, 5, 32)
        cat = np.concatenate([f3.reshape(-1), ob[:GRID_OFF], ob[GRID_END:GRID_END + ENT_DIM]])
        x = np.maximum(self.proj @ cat, 0.0)
        H = self.hidden
        for l in range(self.num_layers):
            c = self.gru[l] @ x
            hid, gate, hw = c[:H], c[H:2 * H], c[2 * H:]
            s = self.state[l]
            h_tilde = np.where(hid >= 0.0, hid + 0.5, _sigmoid(hid))
            out = s + _sigmoid(gate) * (h_tilde - s)
            hw_s = _sigmoid(hw)
            self.state[l] = out
            x = hw_s * out + (1.0 - hw_s) * x
        seed = self.seed_w @ x
        s0 = seed[:CONV_FLAT].reshape(C2_H, C2_W, DEC_C)
        up = s0[np.arange(GRID_H) >> 1][:, np.arange(GRID_W) >> 1]      # nearest upsample
        u = np.maximum(up + f1, 0.0)
        h1 = np.maximum(_dw3x3(u, self.dec_dw, 1) @ self.dec_pw.T + u, 0.0).reshape(SP, DEC_C)
        keys = seed[CONV_FLAT:CONV_FLAT + DEC_KEYS].reshape(SLOTS, DEC_C)
        logits = np.empty(1 + SLOTS * SP, dtype=np.float32)
        logits[0] = seed[CONV_FLAT + DEC_KEYS]
        logits[1:] = (keys @ h1.T).reshape(-1) * KEY_SCALE
        return logits, float(seed[CONV_FLAT + DEC_KEYS + 1])

    def act(self, obs, mask=None, greedy=True, temperature=1.0, rng=None):
        """Greedy is the two-stage rule of puffercpu.c's multidiscrete(): WAIT only if its
        softmax mass over the legal actions is >= 0.5, else the best legal play."""
        logits, value = self.forward(obs)
        logits = logits.astype(np.float64)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if not mask.any():
                return 0, value, logits
            logits = np.where(mask, logits, -np.inf)
        if greedy:
            if np.isfinite(logits[0]) and np.isfinite(logits[1:]).any():
                z = np.exp(logits - logits.max())
                if z[0] / z.sum() >= 0.5:
                    return 0, value, logits
                return 1 + int(np.argmax(logits[1:])), value, logits
            return int(np.argmax(logits)), value, logits
        rng = rng or np.random.default_rng()
        z = logits / max(temperature, 1e-6)
        p = np.exp(z - z.max())
        p /= p.sum()
        return int(rng.choice(len(p), p=p)), value, logits


# --- v4: 18x32 (1 tile) 3-scale U-Net + card head + per-card tile pointer ---------------
# forward_clash26() in src/puffercpu.c at the v4 commit. Weight file order (align8 each):
#   c1_pw (32, 12)  c1_dw (32, 9)  c2_dw (32, 9)  c2_pw (32, 32)  c3_dw (32, 9)  c3_pw (32, 32)
#   proj (hidden, 1883)  seed (1414, hidden)  dec2_dw (32, 9)  dec2_pw (32, 32)
#   dec1_dw (32, 9)  dec1_pw (32, 32)  mingru_l (3 * hidden, hidden) for l in range(num_layers)
# Logits: 5 card logits (WAIT, slot 0..3), then 4 x 576 tile logits (one map per slot).
V4_H1, V4_W1, V4_H2, V4_W2, V4_H3, V4_W3 = 32, 18, 16, 9, 8, 5
V4_SP1 = V4_H1 * V4_W1
V4_GRID_END = GRID_OFF + GRID_CH * V4_SP1
V4_CH, V4_CARD_N = 32, 5
V4_CONV_FLAT = V4_H3 * V4_W3 * V4_CH
V4_CONCAT = V4_CONV_FLAT + GRID_OFF + ENT_DIM
V4_SEED_OUT = V4_CONV_FLAT + SLOTS * V4_CH + V4_CARD_N + 1


def _unet_v4_shapes(hidden, num_layers):
    C = V4_CH
    return ([(C, 12), (C, 9), (C, 9), (C, C), (C, 9), (C, C),
             (hidden, V4_CONCAT), (V4_SEED_OUT, hidden), (C, 9), (C, C), (C, 9), (C, C)]
            + [(3 * hidden, hidden)] * num_layers)


def unet_v4_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_v4_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


def _v4_stem_coords():
    """The 4 fixed stem channels: row, column, arena map (river -1 / bridges +1, towers
    0.5) and closeness to the centre column, as forward_clash26() writes them."""
    r, c = np.meshgrid(np.arange(V4_H1), np.arange(V4_W1), indexing="ij")
    arena = np.zeros((V4_H1, V4_W1), dtype=np.float32)
    princess = (((r >= 5) & (r <= 7)) | ((r >= 24) & (r <= 26))) & \
        (((c >= 2) & (c <= 4)) | ((c >= 13) & (c <= 15)))
    king = (((r >= 1) & (r <= 4)) | ((r >= 27) & (r <= 30))) & (c >= 7) & (c <= 10)
    arena[princess | king] = 0.5
    river = (r == 15) | (r == 16)
    arena[river] = np.where((c[river] == 3) | (c[river] == 14), 1.0, -1.0)
    return np.stack([r / 31.0, c / 17.0, arena, 1.0 - np.abs(c - 8.5) / 8.5],
                    -1).astype(np.float32)


def _up2_skip_relu(coarse, skip):
    H, W = skip.shape[:2]
    return np.maximum(coarse[np.arange(H) >> 1][:, np.arange(W) >> 1] + skip, 0.0)


class Clash26V4Policy:
    """NumPy port of the v4 forward_clash26() (src/puffercpu.c). The sim samples the card
    (WAIT or a hand slot), then the tile from that slot's map; greedy (--argmax) takes the
    best legal card, then the best legal tile for it. act() works in the flat layout."""
    grid = (18, 32)
    obs_layout = "v4"

    def __init__(self, path, hidden=512, num_layers=2):
        w = np.fromfile(path, dtype=np.float32)
        need = unet_v4_weight_count(hidden, num_layers)
        if len(w) != need:
            raise ValueError(f"{path}: {len(w)} floats, v4 U-Net H={hidden} L={num_layers} "
                             f"needs {need}")
        self.hidden, self.num_layers = hidden, num_layers
        self.obs_size = V4_GRID_END + ENT_DIM
        self.num_actions = 1 + SLOTS * V4_SP1
        idx, ts = 0, []
        for r, c in _unet_v4_shapes(hidden, num_layers):
            ts.append(w[idx:idx + r * c].reshape(r, c))
            idx = _align8(idx + r * c)
        (self.c1_pw, self.c1_dw, self.c2_dw, self.c2_pw, self.c3_dw, self.c3_pw,
         self.proj, self.seed_w, self.dec2_dw, self.dec2_pw, self.dec1_dw,
         self.dec1_pw) = ts[:12]
        self.gru = ts[12:]
        self.coords = _v4_stem_coords()
        self.reset()

    def reset(self):
        self.state = np.zeros((self.num_layers, self.hidden), dtype=np.float32)

    def forward(self, obs):
        """One recurrent step. Returns (card logits[5], tile logits[4, 576], value)."""
        with np.errstate(all="ignore"):
            return self._forward(np.asarray(obs, dtype=np.float32))

    def _forward(self, ob):
        grid = ob[GRID_OFF:V4_GRID_END].reshape(GRID_CH, V4_H1, V4_W1).transpose(1, 2, 0)
        stem = np.concatenate([grid, self.coords], -1)                     # (32, 18, 12)
        f0 = np.maximum(stem @ self.c1_pw.T, 0.0)
        f1 = _dw3x3(f0, self.c1_dw, 1, resid=True, relu=True)              # (32, 18, 32)
        f2 = np.maximum(_dw3x3(f1, self.c2_dw, 2) @ self.c2_pw.T, 0.0)     # (16, 9, 32)
        f3 = np.maximum(_dw3x3(f2, self.c3_dw, 2) @ self.c3_pw.T, 0.0)     # (8, 5, 32)
        cat = np.concatenate([f3.reshape(-1), ob[:GRID_OFF],
                              ob[V4_GRID_END:V4_GRID_END + ENT_DIM]])
        x = _mingru_step(self.gru, self.state, np.maximum(self.proj @ cat, 0.0))
        seed = self.seed_w @ x
        s0 = seed[:V4_CONV_FLAT].reshape(V4_H3, V4_W3, V4_CH)
        u2 = _up2_skip_relu(s0, f2)
        h2 = np.maximum(_dw3x3(u2, self.dec2_dw, 1) @ self.dec2_pw.T + u2, 0.0)
        u1 = _up2_skip_relu(h2, f1)
        h1 = np.maximum(_dw3x3(u1, self.dec1_dw, 1) @ self.dec1_pw.T + u1, 0.0)
        keys = seed[V4_CONV_FLAT:V4_CONV_FLAT + SLOTS * V4_CH].reshape(SLOTS, V4_CH)
        tiles = (keys @ h1.reshape(V4_SP1, V4_CH).T) * KEY_SCALE            # (4, 576)
        k0 = V4_CONV_FLAT + SLOTS * V4_CH
        return seed[k0:k0 + V4_CARD_N].copy(), tiles, float(seed[k0 + V4_CARD_N])

    def act(self, obs, mask=None, greedy=True, temperature=1.0, rng=None):
        """mask: flat bool[2305] (layout.py). A slot is a legal card when it has a legal
        tile, as the sim's mask[1 + s]. Returns (flat action, value, joint log-probs[2305]
        with -inf for illegal actions)."""
        card_l, tile_l, value = self.forward(obs)
        card_l, tile_l = card_l.astype(np.float64), tile_l.astype(np.float64)
        if mask is None:
            tmask = np.ones((SLOTS, V4_SP1), dtype=bool)
        else:
            tmask = np.asarray(mask, dtype=bool)[1:].reshape(SLOTS, V4_SP1)
        cmask = np.concatenate([[True], tmask.any(1)])
        card_l = np.where(cmask, card_l, -np.inf)
        tile_l = np.where(tmask, tile_l, -np.inf)
        lp_card = card_l - _logsumexp(card_l)
        lp_tile = np.full_like(tile_l, -np.inf)
        for s in np.flatnonzero(cmask[1:]):
            lp_tile[s] = tile_l[s] - _logsumexp(tile_l[s])
        joint = np.concatenate([[lp_card[0]], (lp_card[1:, None] + lp_tile).reshape(-1)])
        if greedy:
            card = int(np.argmax(card_l))
            tile = int(np.argmax(tile_l[card - 1])) if card else 0
        else:
            rng = rng or np.random.default_rng()
            t = max(temperature, 1e-6)
            card = int(rng.choice(V4_CARD_N, p=_softmax(card_l / t)))
            tile = int(rng.choice(V4_SP1, p=_softmax(tile_l[card - 1] / t))) if card else 0
        a = 0 if card == 0 else 1 + (card - 1) * V4_SP1 + tile
        return a, value, joint


# --- v4.2: v4 with a 16-channel 32x18 level and a light decoder ---------------------------
# forward_clash26() in src/puffercpu.c at v4.2. Same observation and actions as v4. Weights:
#   c1_pw (16, 12)  c1_dw (16, 9)  c2_dw (16, 9)  c2_pw (32, 16)  c3_dw (32, 9)  c3_pw (32, 32)
#   proj (hidden, 1883)  seed (1350, hidden)  dec2_dw (32, 9)  dec2_pw (32, 32)
#   dec_proj (16, 32)  mingru_l (3 * hidden, hidden) for l in range(num_layers)
V42_C1 = 16
V42_SEED_OUT = V4_CONV_FLAT + SLOTS * V42_C1 + V4_CARD_N + 1


def _unet_v42_shapes(hidden, num_layers):
    C, F = V4_CH, V42_C1
    return ([(F, 12), (F, 9), (F, 9), (C, F), (C, 9), (C, C),
             (hidden, V4_CONCAT), (V42_SEED_OUT, hidden), (C, 9), (C, C), (F, C)]
            + [(3 * hidden, hidden)] * num_layers)


def unet_v42_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_v42_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


class Clash26V42Policy(Clash26V4Policy):
    """v4.2 (light 18x32 U-Net). Same act() and observation as v4; only the network differs:
    16 channels at 32x18, and h1 = ReLU(up(PW(32->16)(h2)) + f1) with no 3x3 conv there."""

    def __init__(self, path, hidden=512, num_layers=2):
        w = np.fromfile(path, dtype=np.float32)
        need = unet_v42_weight_count(hidden, num_layers)
        if len(w) != need:
            raise ValueError(f"{path}: {len(w)} floats, v4.2 U-Net H={hidden} L={num_layers} "
                             f"needs {need}")
        self.hidden, self.num_layers = hidden, num_layers
        self.obs_size = V4_GRID_END + ENT_DIM
        self.num_actions = 1 + SLOTS * V4_SP1
        idx, ts = 0, []
        for r, c in _unet_v42_shapes(hidden, num_layers):
            ts.append(w[idx:idx + r * c].reshape(r, c))
            idx = _align8(idx + r * c)
        (self.c1_pw, self.c1_dw, self.c2_dw, self.c2_pw, self.c3_dw, self.c3_pw,
         self.proj, self.seed_w, self.dec2_dw, self.dec2_pw, self.dec_proj) = ts[:11]
        self.gru = ts[11:]
        self.coords = _v4_stem_coords()
        self.reset()

    def _forward(self, ob):
        grid = ob[GRID_OFF:V4_GRID_END].reshape(GRID_CH, V4_H1, V4_W1).transpose(1, 2, 0)
        stem = np.concatenate([grid, self.coords], -1)                     # (32, 18, 12)
        f0 = np.maximum(stem @ self.c1_pw.T, 0.0)                          # (32, 18, 16)
        f1 = _dw3x3(f0, self.c1_dw, 1, resid=True, relu=True)
        f2 = np.maximum(_dw3x3(f1, self.c2_dw, 2) @ self.c2_pw.T, 0.0)     # (16, 9, 32)
        f3 = np.maximum(_dw3x3(f2, self.c3_dw, 2) @ self.c3_pw.T, 0.0)     # (8, 5, 32)
        cat = np.concatenate([f3.reshape(-1), ob[:GRID_OFF],
                              ob[V4_GRID_END:V4_GRID_END + ENT_DIM]])
        x = _mingru_step(self.gru, self.state, np.maximum(self.proj @ cat, 0.0))
        seed = self.seed_w @ x
        s0 = seed[:V4_CONV_FLAT].reshape(V4_H3, V4_W3, V4_CH)
        u2 = _up2_skip_relu(s0, f2)
        h2 = np.maximum(_dw3x3(u2, self.dec2_dw, 1) @ self.dec2_pw.T + u2, 0.0)
        h1 = _up2_skip_relu(h2 @ self.dec_proj.T, f1)                       # (32, 18, 16)
        keys = seed[V4_CONV_FLAT:V4_CONV_FLAT + SLOTS * V42_C1].reshape(SLOTS, V42_C1)
        tiles = (keys @ h1.reshape(V4_SP1, V42_C1).T) * 0.25                # (4, 576)
        k0 = V4_CONV_FLAT + SLOTS * V42_C1
        return seed[k0:k0 + V4_CARD_N].copy(), tiles, float(seed[k0 + V4_CARD_N])


# --- v4.4: v4.2 net over the 109-card observation, with a champion-ability card action ------
# Same weights as v4.2 except proj (hidden, 1950) and seed (1351, hidden): the observation
# prefix grows 155 -> 222 (3 champion globals after the 18 v4 ones, opponent tracker 45 -> 109
# cards) and the card head gets a 6th logit (champion ability, no tile).
V44_GRID_OFF = 222
V44_GRID_END = V44_GRID_OFF + GRID_CH * V4_SP1
V44_CARD_N = 6
V44_CONCAT = V4_CONV_FLAT + V44_GRID_OFF + ENT_DIM
V44_SEED_OUT = V4_CONV_FLAT + SLOTS * V42_C1 + V44_CARD_N + 1


def _unet_v44_shapes(hidden, num_layers):
    C, F = V4_CH, V42_C1
    return ([(F, 12), (F, 9), (F, 9), (C, F), (C, 9), (C, C),
             (hidden, V44_CONCAT), (V44_SEED_OUT, hidden), (C, 9), (C, C), (F, C)]
            + [(3 * hidden, hidden)] * num_layers)


def unet_v44_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_v44_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


class Clash26V44Policy(Clash26V42Policy):
    """v4.4: v4.2 network over the 109-card observation (obs.py layout "v44"). The card head
    has a 6th logit for the champion ability; the deploy never presses it (masked out), so
    act() keeps the flat 2305-action layout."""
    obs_layout = "v44"
    tail = ENT_DIM          # observation columns after the grid that feed proj
    version = "v4.4"

    @staticmethod
    def shapes(hidden, num_layers):
        return _unet_v44_shapes(hidden, num_layers)

    def __init__(self, path, hidden=512, num_layers=2):
        w = np.fromfile(path, dtype=np.float32)
        need = 0
        for r, c in self.shapes(hidden, num_layers):
            need = _align8(need + r * c)
        if len(w) != need:
            raise ValueError(f"{path}: {len(w)} floats, {self.version} U-Net H={hidden} "
                             f"L={num_layers} needs {need}")
        self.hidden, self.num_layers = hidden, num_layers
        self.obs_size = V44_GRID_END + self.tail
        self.num_actions = 1 + SLOTS * V4_SP1
        idx, ts = 0, []
        for r, c in self.shapes(hidden, num_layers):
            ts.append(w[idx:idx + r * c].reshape(r, c))
            idx = _align8(idx + r * c)
        (self.c1_pw, self.c1_dw, self.c2_dw, self.c2_pw, self.c3_dw, self.c3_pw,
         self.proj, self.seed_w, self.dec2_dw, self.dec2_pw, self.dec_proj) = ts[:11]
        self.gru = ts[11:]
        self.coords = _v4_stem_coords()
        self.reset()

    def _forward(self, ob):
        grid = ob[V44_GRID_OFF:V44_GRID_END].reshape(GRID_CH, V4_H1, V4_W1).transpose(1, 2, 0)
        stem = np.concatenate([grid, self.coords], -1)
        f0 = np.maximum(stem @ self.c1_pw.T, 0.0)
        f1 = _dw3x3(f0, self.c1_dw, 1, resid=True, relu=True)
        f2 = np.maximum(_dw3x3(f1, self.c2_dw, 2) @ self.c2_pw.T, 0.0)
        f3 = np.maximum(_dw3x3(f2, self.c3_dw, 2) @ self.c3_pw.T, 0.0)
        cat = np.concatenate([f3.reshape(-1), ob[:V44_GRID_OFF],
                              ob[V44_GRID_END:V44_GRID_END + self.tail]])
        x = _mingru_step(self.gru, self.state, np.maximum(self.proj @ cat, 0.0))
        seed = self.seed_w @ x
        s0 = seed[:V4_CONV_FLAT].reshape(V4_H3, V4_W3, V4_CH)
        u2 = _up2_skip_relu(s0, f2)
        h2 = np.maximum(_dw3x3(u2, self.dec2_dw, 1) @ self.dec2_pw.T + u2, 0.0)
        h1 = _up2_skip_relu(h2 @ self.dec_proj.T, f1)
        keys = seed[V4_CONV_FLAT:V4_CONV_FLAT + SLOTS * V42_C1].reshape(SLOTS, V42_C1)
        tiles = (keys @ h1.reshape(V4_SP1, V42_C1).T) * 0.25
        k0 = V4_CONV_FLAT + SLOTS * V42_C1
        self.ability_logit = float(seed[k0 + V4_CARD_N])
        return seed[k0:k0 + V4_CARD_N].copy(), tiles, float(seed[k0 + V44_CARD_N])


# v4.6: the observation gains a 49-float tail after the entities (own cycle after the next
# card, 3 x 16 semantic features, and the time left in a drill: always 0 in the real game),
# and proj reads it: (hidden, 1950) -> (hidden, 1999). Everything else is v4.4.
V46_TAIL = ENT_DIM + 3 * 16 + 1
V46_CONCAT = V4_CONV_FLAT + V44_GRID_OFF + V46_TAIL


def _unet_v46_shapes(hidden, num_layers):
    sh = _unet_v44_shapes(hidden, num_layers)
    sh[6] = (hidden, V46_CONCAT)
    return sh


def unet_v46_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_v46_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


class Clash26V46Policy(Clash26V44Policy):
    """v4.6: v4.4 network whose proj also reads the observation tail (obs.py layout "v46")."""
    obs_layout = "v46"
    tail = V46_TAIL
    version = "v4.6"

    @staticmethod
    def shapes(hidden, num_layers):
        return _unet_v46_shapes(hidden, num_layers)


# --- v6: forward_clash26() in src/puffercpu.c built with -DCLASH26_V6 -----------------------
# Same observation and actions as v4.6 (the actor never reads the 84-float privileged tail the
# sim appends for the critic). Network changes:
#   - 2x wider U-Net: 32 channels at 32x18, 64 at 16x9 and 8x5; tile keys of 32, scale 1/sqrt(32);
#   - entity scatter: each live entity (32 x 14 floats after the grid, eo[2] > 0) goes through
#     ReLU(ent_w1 (32, 16)) then ent_w2 (16, 32), and its positive part is added to 16 extra stem
#     channels at its tile (stem 12 + 16 = 28 channels);
#   - h1 gets a depthwise 3x3 residual + ReLU (dec1_dw) before the pointer;
#   - the value head adds a privileged MLP (priv_w1, priv_w2): loaded, used only for the value.
V6_C1, V6_CH = 32, 64
V6_ENT_N, V6_ENT_FEAT, V6_ENT_IN, V6_ENT_HID, V6_ENT_SC = 32, 14, 16, 32, 16
V6_STEM_IC = 12 + V6_ENT_SC
V6_CONV_FLAT = V4_H3 * V4_W3 * V6_CH
V6_CONCAT = V6_CONV_FLAT + V44_GRID_OFF + V46_TAIL
V6_SEED_OUT = V6_CONV_FLAT + SLOTS * V6_C1 + V44_CARD_N + 1
V6_KEY_SCALE = 0.176776695
V6_PRIV_DIM, V6_PRIV_HID = 84, 128


def _unet_v6_shapes(hidden, num_layers):
    F, C = V6_C1, V6_CH
    return ([(F, V6_STEM_IC), (F, 9), (F, 9), (C, F), (C, 9), (C, C),
             (hidden, V6_CONCAT), (V6_ENT_HID, V6_ENT_IN), (V6_ENT_SC, V6_ENT_HID),
             (V6_SEED_OUT, hidden), (C, 9), (C, C), (F, C), (F, 9),
             (V6_PRIV_HID, hidden + V6_PRIV_DIM), (V6_PRIV_HID, 1)]
            + [(3 * hidden, hidden)] * num_layers)


def unet_v6_weight_count(hidden=512, num_layers=2):
    n = 0
    for r, c in _unet_v6_shapes(hidden, num_layers):
        n = _align8(n + r * c)
    return n


class Clash26V6Policy(Clash26V46Policy):
    """v6 (wider U-Net, entity scatter, fine residual conv). Same observation (obs.py layout
    "v46", 5327 floats) and act() as v4.6."""
    version = "v6"

    @staticmethod
    def shapes(hidden, num_layers):
        return _unet_v6_shapes(hidden, num_layers)

    def __init__(self, path, hidden=512, num_layers=2):
        w = np.fromfile(path, dtype=np.float32)
        need = unet_v6_weight_count(hidden, num_layers)
        if len(w) != need:
            raise ValueError(f"{path}: {len(w)} floats, v6 U-Net H={hidden} L={num_layers} "
                             f"needs {need}")
        self.hidden, self.num_layers = hidden, num_layers
        self.obs_size = V44_GRID_END + self.tail
        self.num_actions = 1 + SLOTS * V4_SP1
        idx, ts = 0, []
        for r, c in self.shapes(hidden, num_layers):
            ts.append(w[idx:idx + r * c].reshape(r, c))
            idx = _align8(idx + r * c)
        (self.c1_pw, self.c1_dw, self.c2_dw, self.c2_pw, self.c3_dw, self.c3_pw,
         self.proj, self.ent_w1, self.ent_w2, self.seed_w, self.dec2_dw, self.dec2_pw,
         self.dec_proj, self.dec1_dw, self.priv_w1, self.priv_w2) = ts[:16]
        self.gru = ts[16:]
        self.coords = _v4_stem_coords()
        self.reset()

    def _entity_stem(self, ob):
        sc = np.zeros((V4_H1, V4_W1, V6_ENT_SC), dtype=np.float32)
        ents = ob[V44_GRID_END:V44_GRID_END + V6_ENT_N * V6_ENT_FEAT].reshape(V6_ENT_N, V6_ENT_FEAT)
        for u in np.flatnonzero(ents[:, 2] > 0.0):
            e = ents[u]
            ei = np.concatenate([e, [1.0 if u < V6_ENT_N // 2 else -1.0, 1.0]]).astype(np.float32)
            out = self.ent_w2 @ np.maximum(self.ent_w1 @ ei, 0.0)
            gx = min(max(int(e[0] * V4_W1), 0), V4_W1 - 1)
            gy = min(max(int(e[1] * V4_H1), 0), V4_H1 - 1)
            sc[gy, gx] += np.maximum(out, 0.0)
        return sc

    def _forward(self, ob):
        ob = ob[:self.obs_size]
        grid = ob[V44_GRID_OFF:V44_GRID_END].reshape(GRID_CH, V4_H1, V4_W1).transpose(1, 2, 0)
        stem = np.concatenate([grid, self.coords, self._entity_stem(ob)], -1)   # (32, 18, 28)
        f0 = np.maximum(stem @ self.c1_pw.T, 0.0)                               # (32, 18, 32)
        f1 = _dw3x3(f0, self.c1_dw, 1, resid=True, relu=True)
        f2 = np.maximum(_dw3x3(f1, self.c2_dw, 2) @ self.c2_pw.T, 0.0)          # (16, 9, 64)
        f3 = np.maximum(_dw3x3(f2, self.c3_dw, 2) @ self.c3_pw.T, 0.0)          # (8, 5, 64)
        cat = np.concatenate([f3.reshape(-1), ob[:V44_GRID_OFF],
                              ob[V44_GRID_END:V44_GRID_END + self.tail]])
        x = _mingru_step(self.gru, self.state, np.maximum(self.proj @ cat, 0.0))
        seed = self.seed_w @ x
        s0 = seed[:V6_CONV_FLAT].reshape(V4_H3, V4_W3, V6_CH)
        u2 = _up2_skip_relu(s0, f2)
        h2 = np.maximum(_dw3x3(u2, self.dec2_dw, 1) @ self.dec2_pw.T + u2, 0.0)
        h1 = _up2_skip_relu(h2 @ self.dec_proj.T, f1)
        h1 = _dw3x3(h1, self.dec1_dw, 1, resid=True, relu=True)                 # (32, 18, 32)
        keys = seed[V6_CONV_FLAT:V6_CONV_FLAT + SLOTS * V6_C1].reshape(SLOTS, V6_C1)
        tiles = (keys @ h1.reshape(V4_SP1, V6_C1).T) * V6_KEY_SCALE              # (4, 576)
        k0 = V6_CONV_FLAT + SLOTS * V6_C1
        self.ability_logit = float(seed[k0 + V4_CARD_N])
        # The privileged critic input is unknown in the real game: zeros (value only).
        ph = np.maximum(self.priv_w1[:, :self.hidden] @ x, 0.0)
        value = float(seed[k0 + V44_CARD_N]) + float(ph @ self.priv_w2[:, 0])
        return seed[k0:k0 + V4_CARD_N].copy(), tiles, value


def _logsumexp(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m))) if np.isfinite(m) else m


def _softmax(x):
    p = np.exp(x - np.max(x))
    return p / p.sum()


def ckpt_grid(path):
    """(GRID_X, GRID_Y) a checkpoint was trained on, from its size (no weights loaded)."""
    n = os.path.getsize(path) // 4
    fine = (unet_v4_weight_count(512, 2), unet_v42_weight_count(512, 2),
            unet_v44_weight_count(512, 2), unet_v46_weight_count(512, 2),
            unet_v6_weight_count(512, 2))
    return Clash26V4Policy.grid if n in fine else (9, 16)


def load_policy(path):
    """Clash26V42Policy / Clash26V4Policy / Clash26UNetPolicy (v4.2 / v4 / v3 U-Nets, by
    file size), else the linear-encoder Clash26Policy (v2 and earlier)."""
    n = os.path.getsize(path) // 4
    if n == unet_v6_weight_count(512, 2):
        return Clash26V6Policy(path)
    if n == unet_v46_weight_count(512, 2):
        return Clash26V46Policy(path)
    if n == unet_v44_weight_count(512, 2):
        return Clash26V44Policy(path)
    if n == unet_v42_weight_count(512, 2):
        return Clash26V42Policy(path)
    if n == unet_v4_weight_count(512, 2):
        return Clash26V4Policy(path)
    if n == unet_weight_count(512, 2):
        return Clash26UNetPolicy(path)
    return Clash26Policy(path)
