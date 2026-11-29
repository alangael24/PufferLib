"""Read game state from a screen frame: elixir, match timer, tower HP, hand cards.

Works on any frame size with the calibrated aspect ratio (positions are fractions of the
frame). Geometry below was measured on MuMu 900x2000 (stream frames 450x1000).
Unit detection (the spatial grid / entity list of the observation) is not done here.
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(HERE, "templates")

# Timer box (top right): digits region, as fractions of the frame.
TIMER_ROI = (0.018, 0.042, 0.833, 0.989)   # y0, y1, x0, x1
DIGIT_SIZE = (12, 18)                       # w, h of normalised digit templates

# HP bars of the 6 towers in observation order:
# my_left, my_right, my_king, opp_left, opp_right, opp_king  (x0, x1, y) fractions.
# Kings show a bar only once damaged; their rows are estimates until measured.
# Our bars carry the HP number over their lower half, so they are read on the top rows.
TOWER_BARS = [
    (0.160, 0.284, 0.5925),
    (0.750, 0.872, 0.5925),
    (0.440, 0.580, 0.714),    # king bars sit on the row of the king's level crown (ours
    (0.160, 0.284, 0.169),    # measured at 0.713, the enemy crown at 0.076); +1 px keeps the
    (0.750, 0.872, 0.169),    # band in the top of the bar, above the HP digits
    (0.440, 0.580, 0.077),
]
ELIXIR_BAR = (0.267, 0.967, 0.981)          # x0, x1, y


def _hsv(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def _runs(mask_cols, min_val=1):
    runs, start = [], None
    for x, v in enumerate(mask_cols):
        if v > min_val and start is None:
            start = x
        elif v <= min_val and start is not None:
            runs.append((start, x - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask_cols) - 1))
    return runs


# ----------------------------------------------------------------------------- elixir

def elixir_bar_visible(frame, hsv=None):
    """The battle elixir bar is on screen: its band is navy (empty), pink (full), translucent
    pink (filling) or white (flash) across most of its width. read_elixir() returns 0 when
    the bar is absent, so it cannot tell a menu from an empty bar (2026-11-29: a menu with
    white numbers top-right read as a battle)."""
    hsv = _hsv(frame) if hsv is None else hsv
    h, w = frame.shape[:2]
    x0, x1, yf = ELIXIR_BAR
    y = int(yf * h)
    k = h / 1000.0
    best = 0.0
    # The "Elixir bar is full!" banner covers the middle rows: take the best row band.
    for dy in range(-int(6 * k), int(6 * k) + 1, max(1, int(2 * k))):
        band = hsv[y + dy - 1:y + dy + 2, int(x0 * w):int(x1 * w)]
        hue, sat, val = band[..., 0], band[..., 1], band[..., 2]
        navy = (hue > 100) & (hue < 125) & (sat > 150) & (val > 60) & (val < 200)
        pink = (hue > 135) & (hue < 172) & (sat > 60) & (val > 140)
        filling = (hue > 100) & (hue < 135) & (sat < 225) & (val > 140)
        white = (sat < 70) & (val > 200)
        best = max(best, float(((navy | pink | filling | white).mean(0) > 0.5).mean()))
    return best > 0.8


def read_elixir(frame, hsv=None):
    """Elixir as a float in [0, 10] from the right end of the pink fill (incl. the
    lighter, still-filling segment)."""
    hsv = _hsv(frame) if hsv is None else hsv
    h, w = frame.shape[:2]
    x0, x1, yf = ELIXIR_BAR
    y = int(yf * h)
    band = hsv[y - 2:y + 3, int(x0 * w):int(x1 * w)]
    pink = (band[..., 0] > 135) & (band[..., 0] < 172) & (band[..., 1] > 60) & (band[..., 2] > 140)
    cols = np.flatnonzero(pink.mean(0) > 0.5)
    if len(cols) == 0:
        return 0.0
    end = cols.max() + 1
    # The segment still filling is a translucent pink over the navy background (hue ~110,
    # sat ~180, val ~160; the empty bar is hue ~107, sat 255, val ~125). Counting only the
    # solid pink read whole units (90 % of readings were x.0 / x.1), so elixir lagged by up
    # to one unit = 2.8 s at single elixir (2026-11-28).
    hue, sat, val = band[..., 0], band[..., 1], band[..., 2]
    filling = ((hue > 100) & (hue < 135) & (sat < 225) & (val > 140)).mean(0) > 0.5
    while end < band.shape[1] and filling[end]:
        end += 1
    return float(np.clip(end / band.shape[1] * 10.0, 0.0, 10.0))


# ----------------------------------------------------------------------------- timer

def timer_digit_crops(frame, hsv=None, allow_red=False):
    """Binary digit images of the timer, left to right, colon removed. None if unreadable.
    The digits are white, and turn red in the last 30 s of regulation and of overtime (on a
    pink box in overtime). The digit templates are white-only, so red digits are only used
    (allow_red) to tell that the battle timer is on screen, not to read its value."""
    hsv = _hsv(frame) if hsv is None else hsv
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = TIMER_ROI
    roi = hsv[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    white = (roi[..., 2] > 200) & (roi[..., 1] < 70)
    out = _digit_blobs(white, w)
    if out is None and allow_red:
        hue, sat, val = roi[..., 0], roi[..., 1], roi[..., 2]
        red = ((hue < 8) | (hue > 170)) & (sat > 170) & (val > 170)
        out = _digit_blobs(red, w)
    return out


def _digit_blobs(white, w):
    k = w / 450.0                      # sizes below are for 450-px-wide frames
    digits = []
    for a, b in _runs(white.sum(0), min_val=int(k)):
        blob = white[:, a:b + 1]
        rows = np.flatnonzero(blob.sum(1) > 0)
        if len(rows) < 4 * k:
            continue
        # The colon is two dots: its white rows are not contiguous.
        if b - a + 1 <= 6 * k and (rows.max() - rows.min() + 1) > len(rows) + 2 * k:
            continue
        blob = blob[rows.min():rows.max() + 1]
        digits.append(cv2.resize(blob.astype(np.float32), DIGIT_SIZE,
                                 interpolation=cv2.INTER_AREA))
    return digits if 2 <= len(digits) <= 4 else None


class DigitReader:
    def __init__(self, path=os.path.join(TEMPLATE_DIR, "digits.npz")):
        data = np.load(path)
        self.labels = data["labels"]
        self.templates = data["templates"]

    def read(self, crops):
        out = []
        for c in crops:
            d = np.abs(self.templates - c[None]).mean(axis=(1, 2))
            out.append(int(self.labels[np.argmin(d)]))
        return out

    def timer_visible(self, frame, hsv=None):
        """The battle timer is on screen (white or red digits)."""
        return timer_digit_crops(frame, hsv, allow_red=True) is not None

    def seconds_left(self, frame, hsv=None):
        crops = timer_digit_crops(frame, hsv)
        if crops is None:
            return None
        ds = self.read(crops)
        if len(ds) == 3:        # m:ss
            return ds[0] * 60 + ds[1] * 10 + ds[2]
        if len(ds) == 2:        # ss (some modes show only seconds)
            return ds[0] * 10 + ds[1]
        return None


# ----------------------------------------------------------------------------- towers

def _empty_bar(hue, sat, val, ours):
    """True when the band is a princess bar's empty part along its whole length: navy on
    our bars, dark maroon on the enemy's. Grass, path and rubble have other hues."""
    if ours:
        empty = (hue > 100) & (hue < 125) & (sat > 70) & (sat < 180) & (val > 70) & (val < 150)
    else:
        empty = ((hue > 155) | (hue < 5)) & (sat > 70) & (sat < 170) & (val > 60) & (val < 140)
    col = empty.mean(0) > 0.5
    n = col.size
    # Skip the crown edge on the left and the rounded cap on the right.
    return col[2:int(0.95 * n)].mean() > 0.85


def read_tower_bars(frame, hsv=None):
    """Per tower: HP fraction in [0, 1] from where the coloured fill ends, or None when
    no HP bar is visible (not shown, destroyed, or covered). 0.0 means a princess bar is
    drawn with no visible fill (alive with a few HP left)."""
    hsv = _hsv(frame) if hsv is None else hsv
    h, w = frame.shape[:2]
    out = []
    for i, (x0, x1, yf) in enumerate(TOWER_BARS):
        y = int(yf * h)
        band = hsv[y - 1:y + 2, int(x0 * w):int(x1 * w)]
        hue, sat, val = band[..., 0], band[..., 1], band[..., 2]
        # While a tower is hit, its fill flashes white (and lighter): white counts as fill.
        flash = (sat < 60) & (val > 200)
        if i < 3:   # ours: blue
            filled = ((hue > 90) & (hue < 118) & (sat > 70) & (val > 150)) | flash
        else:       # enemy: red/pink
            filled = (((hue < 8) | (hue > 165)) & (sat > 90) & (val > 150)) | flash
        col = filled.mean(0) > 0.5
        n = band.shape[1]
        fcol = np.flatnonzero(col)
        # A real bar starts filled at its left end (HP > 0) and is a long run.
        if len(fcol) < 2 or fcol.min() > 0.25 * n:
            # Under ~3 % HP the fill is a 1-2 px sliver hidden by the bar's rounded cap, but
            # the empty bar is still drawn; a destroyed tower shows no bar at all. Reading
            # that as "no bar" marked a 46 HP enemy tower destroyed 2 s before overtime
            # (2026-11-28). An empty princess bar reads 0.0; TowerTracker decides whether to
            # trust it (the dimmed match intro also looks like an empty bar).
            out.append(0.0 if i not in (2, 5) and _empty_bar(hue, sat, val, i < 3) else None)
            continue
        # The fill is one run from its start. The HP number is drawn over the bar in white,
        # so white columns bridge the run; any other gap wider than 4 px ends it.
        white = ((sat < 70) & (val > 170)).mean(0) > 0.3
        end, gap = fcol[0], 0
        for c in range(fcol[0] + 1, n):
            if col[c]:
                end, gap = c, 0
            elif not white[c]:
                gap += 1
                if gap > 4:
                    break
        # Past the fill a real bar is its dark empty part. A unit's level badge or a red
        # sprite on grass is not followed by that, so it is not read as a nearly empty bar.
        # The empty part of a bar is dark but not black (navy on princess bars, grey-brown on
        # king bars). Grass is brighter; the card-name popup on deploy is white letters with
        # black outlines, so neither reads as the empty part of a bar.
        rv = val[:, end + 1:]
        empty = (rv > 40) & (rv < 150)
        if end + 1 < 0.95 * n and rv.size and np.mean(empty) < 0.5:
            out.append(None)
            continue
        # Grass has the same brightness as a bar's empty part but it is green: an enemy
        # troop's red level badge over a sleeping King (no bar yet) read as a 16 % bar, and
        # HP never goes back up, so the King stayed at 25 % for the whole match (2026-11-28).
        rh, rs = hue[:, end + 1:], sat[:, end + 1:]
        if end + 1 < 0.95 * n and rv.size and np.mean((rh > 30) & (rh < 85) & (rs > 60)) > 0.3:
            out.append(None)
            continue
        # The ROIs span the bar itself, so the fill fraction is the HP fraction: on 19 damaged
        # princess bars with the HP number on screen it is within 1.2 % on average (4 % at
        # worst). An older linear fix (1.205 * frac - 0.205, for an ROI that started under the
        # crown) read a 211 HP tower (12 %) as 1 % and a 734 HP one as 30 %; in overtime the
        # policy then fought for an enemy tower it thought was nearly dead (2026-11-29).
        # A visible bar means the tower is alive, so it reads at least 1 %.
        frac = (end + 1) / n
        out.append(float(np.clip(frac, 0.01, 1.0)))
    return out


class TowerTracker:
    """Smooths bar readings: princess bars are always visible while alive, so a bar
    missing for `miss_frames` frames means destroyed; kings show no bar until hit."""

    def __init__(self, miss_frames=8, miss_frames_any=40, low_hp=0.4, confirm=2, agree=0.1,
                 big_drop=0.4, confirm_big=4):
        self.hp = [1.0] * 6
        self.alive = [True] * 6
        self.miss = [0] * 6
        # A princess bar can be hidden for a while (a deploy clock or a unit's badge drawn
        # over it), so it counts as destroyed only after `miss_frames` missing readings
        # with low last HP, or `miss_frames_any` missing readings at any HP.
        self.miss_frames, self.miss_frames_any, self.low_hp = miss_frames, miss_frames_any, low_hp
        # HP only goes down, so one bad reading would stick for the rest of the match:
        # a lower value is taken only after `confirm` readings in a row, none of them more
        # than `agree` above the one before (a bar that is falling fast still confirms).
        self.confirm, self.agree = confirm, agree
        # No single hit takes 40 % of a tower; a drop that big is a bar half-covered by
        # something (the card-name popup on deploy, a clock) until it holds for 1 s.
        self.big_drop, self.confirm_big = big_drop, confirm_big
        self.pending = [[] for _ in range(6)]
        # HP never goes up and a destroyed tower shows no bar: readings that stay above the
        # tracked value for `undo_frames` mean an earlier drop (or death) was a misread.
        self.undo_frames = 8
        self.higher = [[] for _ in range(6)]

    def update(self, bars):
        for i, v in enumerate(bars):
            if v == 0.0:
                # An empty bar is a tower with a few HP left, but only once its HP is already
                # low: at full HP it is the dimmed intro screen, and it never revives a
                # tower counted destroyed.
                v = 0.01 if self.alive[i] and self.hp[i] < self.low_hp else None
            if v is not None and v > self.hp[i] + 0.15:
                self.higher[i].append(v)
                need = self.undo_frames if self.alive[i] else self.undo_frames // 2
                if len(self.higher[i]) >= need:
                    self.hp[i], self.alive[i], self.miss[i] = min(self.higher[i]), True, 0
                    self.higher[i] = []
                    self.pending[i] = []
                continue
            self.higher[i] = []
            if not self.alive[i]:
                continue
            if v is None:
                self.miss[i] += 1
                is_king = i in (2, 5)
                gone = (self.miss[i] >= self.miss_frames and self.hp[i] < self.low_hp) \
                    or self.miss[i] >= self.miss_frames_any
                if not is_king and gone:
                    self.alive[i] = False
                    self.hp[i] = 0.0
            else:
                self.miss[i] = 0
                if v >= self.hp[i]:
                    self.pending[i] = []
                    continue
                pend = self.pending[i]
                if pend and v > pend[-1] + self.agree:
                    pend.clear()
                pend.append(v)
                need = self.confirm_big if self.hp[i] - v > self.big_drop else self.confirm
                if len(pend) >= need:
                    self.hp[i] = min(self.hp[i], max(pend[-need:]))
                    pend.clear()
        return list(self.hp)


# ----------------------------------------------------------------------------- cards

def hand_crop(frame, slot, calib):
    """Card art of a hand slot (cost badge excluded), scaled to the 450x1000 layout."""
    h, w = frame.shape[:2]
    x, y = calib["hand_x"][slot] * w, calib["hand_y"] * h
    sx, sy = w / 450.0, h / 1000.0
    return frame[int(y - 40 * sy):int(y + 30 * sy), int(x - 32 * sx):int(x + 32 * sx)]


def next_crop(frame, calib):
    h, w = frame.shape[:2]
    x, y = calib["next_xy"][0] * w, calib["next_xy"][1] * h
    sx, sy = w / 450.0, h / 1000.0
    return frame[int(y - 20 * sy):int(y + 14 * sy), int(x - 15 * sx):int(x + 15 * sx)]


def is_coloured(crop, sat_min=45):
    return cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1].mean() > sat_min


def card_feature(crop, cells=(4, 5), bins=8):
    """HOG-style descriptor: per-cell gradient orientation histograms on the grey image.
    Insensitive to the grey 'not enough elixir' look and the lighter refill wipe, which
    only change brightness, so one coloured template per card also matches grey cards."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (48, 60), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ang = ((np.arctan2(gy, gx) % np.pi) / np.pi * bins).astype(int) % bins
    ch, cw = 60 // cells[1], 48 // cells[0]
    out = []
    for j in range(cells[1]):
        for i in range(cells[0]):
            m = mag[j * ch:(j + 1) * ch, i * cw:(i + 1) * cw].ravel()
            a_ = ang[j * ch:(j + 1) * ch, i * cw:(i + 1) * cw].ravel()
            h = np.bincount(a_, weights=m, minlength=bins)
            out.append(h / (np.linalg.norm(h) + 1e-6))
    v = np.concatenate(out).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


class CardMatcher:
    """Nearest-template card recognition (templates/cards, templates/next).
    Template files are named <card>__<n>.png; one coloured crop per card is enough."""

    def __init__(self, kind="cards"):
        self.names, feats = [], []
        d = os.path.join(TEMPLATE_DIR, kind)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".png"):
                self.names.append(f.split("__")[0])
                feats.append(card_feature(cv2.imread(os.path.join(d, f))))
        self.feats = np.stack(feats) if feats else np.zeros((0, 160), np.float32)

    def match(self, crop):
        """(name, similarity) of the best template, or (None, 0)."""
        if len(self.names) == 0:
            return None, 0.0
        with np.errstate(all="ignore"):
            sims = self.feats @ card_feature(crop)
        i = int(np.argmax(sims))
        return self.names[i], float(sims[i])


class HandTracker:
    """Hand cards and next card, recognised every frame and smoothed by a majority vote
    over the last `window` frames. "empty" means the slot is refilling after a play."""

    def __init__(self, calib, min_sim=0.7, window=3):
        self.calib = calib
        self.hand_m = CardMatcher("cards")
        self.next_m = CardMatcher("next")
        self.min_sim = min_sim
        self.window = window
        self._hist = [[] for _ in range(5)]     # 4 slots + next
        self.hand = [None] * 4
        self.next = None

    def _vote(self, k, name):
        h = self._hist[k]
        h.append(name)
        del h[:-self.window]
        names = [n for n in h if n is not None]
        if not names:
            return None
        return max(set(names), key=names.count)

    def update(self, frame):
        for s in range(4):
            name, sim = self.hand_m.match(hand_crop(frame, s, self.calib))
            v = self._vote(s, name if sim >= self.min_sim else None)
            self.hand[s] = None if v == "empty" else v
        name, sim = self.next_m.match(next_crop(frame, self.calib))
        self.next = self._vote(4, name if sim >= self.min_sim else None)
        return list(self.hand), self.next


def load_specs(path=os.path.join(HERE, "specs.json")):
    with open(path) as f:
        return json.load(f)
