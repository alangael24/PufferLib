"""NumPy port of the PufferNet CPU forward pass (src/puffercpu.c) for clash26.

Architecture: Linear encoder -> N x MinGRU (bias-free, highway) -> Linear decoder.
The decoder's last output is the value head; the rest are action logits.
Weight file: flat fp32, tensors in this order, each padded to a multiple of 8 floats:
    encoder  (hidden, obs)
    decoder  (num_actions + 1, hidden)
    mingru_l (3 * hidden, hidden)   for l in range(num_layers)
"""
import numpy as np

OBS_SIZE = 1750
NUM_ACTIONS = 577  # 1 noop + 4 hand slots * 144 grid cells


def _align8(n):
    return (n + 7) & ~7


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Clash26Policy:
    def __init__(self, path, hidden=768, num_layers=2, obs_size=OBS_SIZE,
                 num_actions=NUM_ACTIONS):
        w = np.fromfile(path, dtype=np.float32)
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
        """One recurrent step. Returns (logits[577], value). Advances the state."""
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
