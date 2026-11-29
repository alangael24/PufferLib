"""Unit and spell detector + multi-frame tracker for Clash Royale (MuMu captures).

Works on 450x1000 or 900x2000 (or any portrait resolution matching calib.json) at 4-10 fps,
running in ~12-20 ms/frame on CPU (Mac), well within the 100 ms budget.

Key empirical facts verified directly on MuMu Training Camp recordings:
  1. Enemy units ALWAYS show a crisp 12x14 crimson level badge (even at 100% HP).
     Their HP bar appears to the right of the badge only after taking damage (or at once
     for buildings, whose HP decays continuously).
  2. Own (ally) troops at 100% HP show NEITHER a blue badge NOR an HP bar. They only
     show a blue badge + HP bar once damaged (or immediately for own buildings). When
     first placed they also show a blue deploy clock.
     -> Undamaged ally troops are therefore detected via an online adaptive arena
     background model (with automatic compensation for the card-drag orange territory tint
     and stale-building grass rejection), excluding regions explained by enemy badges,
     towers, UI banners, and spell effects.
  3. When a unit has an HP bar, the [badge + bar] combined is centered above the unit;
     without an HP bar, the badge alone is centered above the unit. Accounting for this
     removes a ~0.7-tile horizontal bias on damaged units and buildings.
  4. On hit-flash frames, the filled portion of an HP bar briefly flashes pure white while
     the empty track stays dark navy/maroon. Both filled color and white flash are read.
  5. Air units float ~45-55 px (~2.2-2.7 tiles) above their detached ground shadow with
     clean ground directly under the sprite; their logical arena (x, y) is the shadow.

Usage:
    from units import UnitDetector
    det = UnitDetector()
    res = det.detect(frame, t=timestamp)
    for u in res.units:
        print(u.to_dict())
    for s in res.spells:
        print(s.to_dict())
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))

import layout as L  # noqa: E402
import perception as P  # noqa: E402
from obs import CARD_IDS, TOWERS, TOWER_ORDER  # noqa: E402

NUM_UNIT_TYPES = 45   # clash26.h: 40 cards + 5 spawned token units

# Normalized working resolution (matches MuMu stream at scale=0.5; 900x2000 resizes in <0.5 ms).
NORM_W, NORM_H = 450, 1000
# Arena vertical crop (drops top HUD & bottom card hand -> 32% fewer pixels everywhere!).
ROI_Y0, ROI_Y1 = 80, 760
ROI_H = ROI_Y1 - ROI_Y0  # 680

# Badge geometry at 450x1000 (empirically measured across all recordings).
BADGE_W, BADGE_H = 12, 14

# Card id -> class mapping derived from specs.json flags.
F_BUILDING = 1 << 0
F_SPELL = 1 << 1
F_AIR = 1 << 2
F_TGT_BLDG = 1 << 5

SPELL_NAMES = ("arrows", "fireball", "poison", "zap", "log", "lightning")

# Bridges in ego tile coords (left bridge x~3.5, right bridge x~14.5; river y in [15, 17]).
BRIDGE_X = (3.5, 14.5)
BRIDGE_HALF_W = 1.65


def _build_card_class_map() -> Dict[str, str]:
    specs = P.load_specs()
    id_to_name = {}
    for name, cid in CARD_IDS.items():
        id_to_name.setdefault(cid, name)
    out = {}
    for c in specs["cards"]:
        name = id_to_name.get(c["id"])
        if not name:
            continue
        fl = c["flags"]
        if fl & F_SPELL:
            continue
        if fl & F_BUILDING:
            out[name] = "building"
        elif fl & F_AIR:
            out[name] = "air"
        elif fl & F_TGT_BLDG:
            out[name] = "targets_buildings"
        else:
            out[name] = "ground"
    # The 109-card sim (v4.4+) names every troop the enemy CNN can output (Battle Ram,
    # Hog Rider, ...); the 45-card specs above take precedence where both have a card.
    from obs import CARD_IDS_V44
    v44_path = os.path.join(HERE, "specs_v46.json")
    if os.path.exists(v44_path):
        v44_names = {}
        for name, cid in CARD_IDS_V44.items():
            v44_names.setdefault(cid, name)
        for c in json.load(open(v44_path))["cards"]:
            name = v44_names.get(c["id"])
            if not name or name in out or c["flags"] & F_SPELL:
                continue
            fl = c["flags"]
            out[name] = ("building" if fl & F_BUILDING else "air" if fl & F_AIR
                         else "targets_buildings" if fl & F_TGT_BLDG else "ground")
    # Common non-sim Training Camp & Arena 1-5 cards seen in recordings
    out.setdefault("bomber", "ground")
    out.setdefault("spear_goblins", "ground")
    out.setdefault("goblins", "ground")
    out.setdefault("barbarians", "ground")
    out.setdefault("goblin_hut", "building")
    out.setdefault("goblin_cage", "building")
    out.setdefault("goblin_brawler", "ground")
    out.setdefault("baby_dragon", "air")
    return out


CARD_TO_CLASS = _build_card_class_map()

# Tournament-standard HP, elixir cost, unit class, and closest sim proxy card for
# Clash Royale cards outside the 40-card sim deck pool (so obs encoding uses real HP
# scale + functional role instead of an uncalibrated 1200-HP generic ground unit).
NON_SIM_CARD_SPECS: Dict[str, Tuple[float, float, str, str]] = {
    # card: (hp_ts, elixir_cost, unit_class, sim_proxy_card)
    "spear_goblins":  (110.0, 2.0, "ground",            "archers"),
    "goblins":        (167.0, 2.0, "ground",            "goblin_gang"),
    "bomber":         (272.0, 2.0, "ground",            "archers"),
    "barbarians":     (555.0, 5.0, "ground",            "knight"),
    "goblin_hut":     (705.0, 5.0, "building",          "tombstone"),
    "goblin_cage":    (617.0, 4.0, "building",          "cannon"),
    "goblin_brawler": (892.0, 4.0, "ground",            "mini_pekka"),
    "golemite":       (864.0, 0.0, "targets_buildings", "ice_golem"),
    "lava_pup":       (179.0, 0.0, "air",               "minions"),
    "fire_spirit":    (190.0, 1.0, "ground",            "ice_spirit"),
}

# Cards that spawn additional troop types not listed as separate cards in a player's 8-card deck.
SPAWNER_TROOPS: Dict[str, Tuple[str, ...]] = {
    "tombstone": ("skeletons",),
    "goblin_hut": ("spear_goblins",),
    "goblin_cage": ("goblin_brawler",),
    "barbarian_hut": ("barbarians",),
    "battle_ram": ("barbarians",),
    "goblin_barrel": ("goblins",),
    "goblin_gang": ("goblins", "spear_goblins"),
    "skeleton_barrel": ("skeletons",),
    "witch": ("skeletons",),
    "night_witch": ("bats",),
    "golem": ("golemite",),
    "lava_hound": ("lava_pup",),
    "furnace": ("fire_spirit",),
    "graveyard": ("skeletons",),
}

SPELL_CARD_SET = {
    "arrows", "fireball", "poison", "zap", "log", "the_log", "lightning", "rocket",
    "freeze", "rage", "tornado", "snowball", "earthquake", "mirror", "clone",
}


def expand_deck_units(deck: List[str], include_spells: bool = False) -> List[str]:
    """Expand an 8-card deck to all unit types that can legally appear on the arena.

    Includes spawned troops (e.g. tombstone -> skeletons, goblin_hut -> spear_goblins,
    goblin_cage -> goblin_brawler) and optionally strips pure damage spells.
    """
    seen = set()
    out: List[str] = []
    for card in deck:
        if include_spells or (card not in SPELL_CARD_SET and card != "goblin_barrel"):
            if card not in seen:
                seen.add(card)
                out.append(card)
        for spawned in SPAWNER_TROOPS.get(card, ()):
            if spawned not in seen:
                seen.add(spawned)
                out.append(spawned)
    return out


@dataclass
class UnitDetection:
    id: int
    owner: str                      # "ally" or "enemy"
    x: float                        # ego tile x in [0, 18]
    y: float                        # ego tile y in [0, 32]
    hp_frac: float                  # [0.0, 1.0]
    unit_class: str                 # "air" | "ground" | "targets_buildings" | "building"
    card: Optional[str] = None
    vx: float = 0.0                 # tiles / sec
    vy: float = 0.0                 # tiles / sec
    confidence: float = 1.0
    source: str = "badge"           # "badge" | "clock" | "foreground" | "predicted"
    bbox_px: Tuple[int, int, int, int] = (0, 0, 0, 0)  # in normalized 450x1000 coords

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "owner": self.owner,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "vx": round(self.vx, 3),
            "vy": round(self.vy, 3),
            "hp_frac": round(self.hp_frac, 3),
            "class": self.unit_class,
            "card": self.card,
            "confidence": round(self.confidence, 3),
            "source": self.source,
        }


@dataclass
class SpellDetection:
    spell: str                      # "arrows" | "fireball" | "poison" | "zap" | "log" | "lightning"
    owner: str                      # "ally" | "enemy"
    x: float
    y: float
    confidence: float = 1.0
    phase: str = "impact"           # "preview" | "projectile" | "impact" | "zone"

    def to_dict(self) -> dict:
        return {
            "spell": self.spell,
            "owner": self.owner,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "confidence": round(self.confidence, 3),
            "phase": self.phase,
        }


@dataclass
class FrameResult:
    units: List[UnitDetection]
    spells: List[SpellDetection]
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "units": [u.to_dict() for u in self.units],
            "spells": [s.to_dict() for s in self.spells],
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Internal raw detection record before tracking
# ---------------------------------------------------------------------------

@dataclass
class _RawDet:
    owner: str
    px: float                       # estimated ground base x (450x1000)
    py: float                       # estimated ground base y (450x1000)
    ex: float                       # ego tile x
    ey: float                       # ego tile y
    hp_frac: float
    has_bar: bool
    bar_len: int                    # px (0 if no bar)
    source: str                     # "badge" | "clock" | "foreground"
    confidence: float
    bbox_px: Tuple[int, int, int, int]      # sprite / badge box in 450x1000 coords
    sprite_area: float = 0.0
    air_cue: float = 0.0            # [0, 1] detached shadow strength
    bldg_cue: float = 0.0           # [0, 1] building visual cue
    tank_cue: float = 0.0           # [0, 1] targets_buildings visual cue
    badge_xy: Optional[Tuple[int, int]] = None
    card_hint: Optional[str] = None
    card_sim: float = 0.0
    card_logits: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Masks for fixed UI / tower elements to exclude (in ROI coords: ROI_H x NORM_W)
# ---------------------------------------------------------------------------

def _build_static_exclusions(calib: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (badge_excl, fg_tower, arena_mask, river_nonbridge) in ROI coords (680x450)."""
    h, w = ROI_H, NORM_W
    x_l = int(calib["arena_left"] * w)
    x_r = int(calib["arena_right"] * w)
    y_t = int(calib["arena_top"] * NORM_H) - ROI_Y0
    y_b = int(calib["arena_bottom"] * NORM_H) - ROI_Y0

    arena_mask = np.zeros((h, w), dtype=bool)
    arena_mask[max(4, y_t - 36):min(h - 4, y_b + 10), max(2, x_l - 8):min(w - 2, x_r + 8)] = True

    badge_excl = np.zeros((h, w), dtype=bool)
    # Tower HP bar strips + King crowns + ranked blue crossed-swords banner + right-edge UI
    # Widened horizontally/vertically to cover custom ranked tower skins and 4-digit HP numbers!
    tower_bar_boxes = [
        (38, 158, 560, 618),        # my_left bar + crown + digits
        (294, 418, 560, 618),       # my_right bar + crown + digits
        (160, 294, 688, 760),       # my_king active bar + idle crown + ranked blue crossed-swords banner
        (38, 158, 138, 200),        # opp_left bar + crown + digits (incl. tall ranked skins)
        (294, 418, 138, 200),       # opp_right bar + crown + digits (incl. tall ranked skins)
        (180, 272, 66, 94),         # opp_king active bar + idle crown (tight so troops behind King stay visible)
        (404, 450, 392, 520),       # right-margin crown score UI (red/blue digits)
        (408, 450, 80, 112),        # x2/x3 overtime elixir badge top-right
    ]
    for x0, x1, y0, y1 in tower_bar_boxes:
        ry0, ry1 = max(0, y0 - ROI_Y0), min(h, y1 - ROI_Y0)
        if ry1 > ry0:
            badge_excl[ry0:ry1, x0:x1] = True

    fg_tower = np.zeros((h, w), dtype=bool)
    for k in TOWER_ORDER:
        tx, ty, ts = TOWERS[k]
        px, py = L.ego_to_px(tx, ty, NORM_W, NORM_H, calib)
        py -= ROI_Y0
        # Generous footprint covers custom ranked tower skins (flaming/goblin/skull/ice) & princess animations
        rx = int(ts * 13.4)
        ry_up = int(ts * 23.5)
        ry_dn = int(ts * 8.5)
        fg_tower[max(0, int(py - ry_up)):min(h, int(py + ry_dn)),
                 max(0, int(px - rx)):min(w, int(px + rx))] = True
    fg_tower |= badge_excl
    fg_tower[:14, :] = True
    fg_tower[h - 18:, :] = True

    # River water strip spanning BOTH Ranked arenas (y~408..418) AND Training Camp (y~421..433),
    # excluding the two bridges so troops crossing bridges are kept.
    river_nb = np.zeros((h, w), dtype=bool)
    ry0, ry1 = 398 - ROI_Y0, 444 - ROI_Y0
    river_nb[ry0:ry1, :] = True
    for bx in BRIDGE_X:
        bpx, _ = L.ego_to_px(bx, 16.0, NORM_W, NORM_H, calib)
        river_nb[ry0:ry1, max(0, int(bpx - 30)):min(w, int(bpx + 30))] = False

    return badge_excl, fg_tower, arena_mask, river_nb


def _detect_ui_overlay_mask(hsv_roi: np.ndarray, prev_toast_y: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """Detect transient HUD banners inside the arena ROI (680x450):
    - 'Not enough Elixir!' red banner (anywhere in y=515..720, plus fade-out persistence)
    - 'ENEMY' / 'YOU' crown banner (y=185..295, including gold crowns & pink cushions)
    - Deploy card-name banners ('Archers lvl.3', 'Giant lvl.4', 'Valkyrie lvl.5', etc.)
    - Pink '-N' floating elixir popups & purple elixir death splashes
    Returns (ui_mask, detected_toast_y_band_or_None).
    """
    h, w = hsv_roi.shape[:2]
    ui = np.zeros((h, w), dtype=bool)
    H, S, V = hsv_roi[..., 0], hsv_roi[..., 1], hsv_roi[..., 2]
    toast_band: Optional[Tuple[int, int]] = None

    # 1. 'Not enough Elixir!' / 'No card selected' red text banner
    y_a, y_b = 515 - ROI_Y0, 720 - ROI_Y0
    band = hsv_roi[y_a:y_b, 60:390]
    red_txt = ((band[..., 0] <= 8) | (band[..., 0] >= 168)) & (band[..., 1] >= 105) & (band[..., 2] >= 135)
    row_sums = red_txt.sum(axis=1)
    hot_rows = np.flatnonzero(row_sums >= 20)
    if len(hot_rows) >= 5:
        r0 = int(hot_rows[0])
        prev = r0
        for r in list(hot_rows[1:]) + [9999]:
            if r - prev > 6:
                if prev - r0 >= 4:
                    sub = red_txt[r0:prev + 1]
                    cols = np.flatnonzero(sub.any(axis=0))
                    if len(cols) >= 75 and (cols[-1] - cols[0]) >= 95:
                        ty0 = max(0, y_a + r0 - 8)
                        ty1 = min(h, y_a + prev + 10)
                        ui[ty0:ty1, max(0, 60 + int(cols[0]) - 8):min(w, 60 + int(cols[-1]) + 8)] = True
                        toast_band = (ty0, ty1)
                r0 = int(r)
            prev = int(r)
    elif prev_toast_y is not None:
        ty0, ty1 = prev_toast_y
        fband = hsv_roi[ty0:ty1, 80:370]
        faint_red = ((fband[..., 0] <= 12) | (fband[..., 0] >= 162)) & (fband[..., 1] >= 65) & (fband[..., 2] >= 100)
        if faint_red.sum() >= 70 and faint_red.any(axis=0).sum() >= 55:
            ui[ty0:ty1, 80:370] = True

    # 2. 'ENEMY' / 'YOU' crown destruction banner (y=185..295, x=130..320)
    # Catches 1-, 2-, and 3-crown banners (both the text and the gold/pink/blue crown icons).
    cy0, cy1 = 195 - ROI_Y0, 290 - ROI_Y0
    c_band = hsv_roi[cy0:cy1, 138:312]
    cH, cS, cV = c_band[..., 0], c_band[..., 1], c_band[..., 2]
    crown_pink = ((cH >= 160) | (cH <= 8)) & (cS >= 100) & (cV >= 155)
    crown_gold = (cH >= 16) & (cH <= 33) & (cS >= 125) & (cV >= 175)
    crown_dark = cV < 90
    cp_sum, cg_sum, cd_sum = int(crown_pink.sum()), int(crown_gold.sum()), int(crown_dark.sum())
    crown_banner = (cp_sum > 140 and cd_sum > 350) or (cg_sum > 180 and cp_sum > 90 and cd_sum > 260)
    if not crown_banner and cg_sum >= 90 and cp_sum >= 50 and cd_sum >= 240:
        # Single-crown banner: gold crown prongs directly above pink cushion band
        gy_m = float(np.where(crown_gold)[0].mean())
        py_m = float(np.where(crown_pink)[0].mean())
        if py_m > gy_m + 3.0:
            crown_banner = True
    if crown_banner:
        ui[185 - ROI_Y0:295 - ROI_Y0, 132:318] = True

    # 2b. Red/orange Wi-Fi disconnect warning icon centered in the arena (x=193..257, y=468..524)
    wy0, wy1 = 468 - ROI_Y0, 526 - ROI_Y0
    wx0, wx1 = 193, 257
    w_band = hsv_roi[wy0:wy1, wx0:wx1]
    wH, wS, wV = w_band[..., 0], w_band[..., 1], w_band[..., 2]
    w_red = ((wH <= 21) | (wH >= 168)) & (wS >= 145) & (wV >= 120)
    w_red_n = int(w_red.sum())
    if w_red_n >= 260:
        w_dark = int((wV <= 75).sum())
        if w_dark >= 25:
            w_flip = w_red[:, ::-1]
            sym = float((w_red & w_flip).sum()) / float(w_red_n)
            if sym >= 0.65:
                ui[max(0, wy0 - 6):min(h, wy1 + 6), max(0, wx0 - 6):min(w, wx1 + 6)] = True

    # 3. Floating pink '-N' elixir popups & purple elixir death splashes (H in 135..165)
    elixir_pink = ((H >= 135) & (H <= 165) & (S >= 95) & (V >= 145)).astype(np.uint8)
    if elixir_pink.sum() >= 45:
        n, _, stats, _ = cv2.connectedComponentsWithStats(elixir_pink)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area >= 40:
                ui[max(0, y - 3):min(h, y + bh + 3), max(0, x - 3):min(w, x + bw + 3)] = True

    # 4. Card deploy name banners ('Archers lvl.3', 'Giant lvl.4', 'Valkyrie lvl.5', 'Fireball lvl.4')
    # Combine bright white letters with any overlapping pink '-N' elixir icon & bridge horizontally
    # so '-3' sitting on top of 'Archers' never splits the label into two narrow fragments!
    white_txt = (S <= 38) & (V >= 232)
    if int(white_txt.sum()) > 75:
        dark_out = V <= 65
        # Only keep white pixels adjacent to thick black text outline (excludes white skeleton bodies!)
        dark_near = cv2.dilate(dark_out.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        outlined_w = white_txt & dark_near
        if int(outlined_w.sum()) > 55:
            wt_bridge = cv2.dilate((outlined_w | (elixir_pink > 0)).astype(np.uint8), np.ones((5, 19), np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(wt_bridge)
            for i in range(1, n):
                tx, ty, tw, th, tarea = stats[i]
                # Require substantial outlined white letters (not just an elixir splash!)
                if tw >= 44 and 10 <= th <= 54 and tarea >= 340:
                    w_inside = int(outlined_w[ty:ty + th, tx:tx + tw].sum())
                    if w_inside >= 45:
                        # Mask both the card name line and the 'lvl.N' sub-line directly beneath it
                        ui[max(0, ty - 5):min(h, ty + th + 18), max(0, tx - 5):min(w, tx + tw + 5)] = True

    return ui, toast_band


# ---------------------------------------------------------------------------
# Priority 1 & 2: Level Badge & Health Bar Detector (in ROI coords)
# ---------------------------------------------------------------------------

def _box_mean_u8(mask_u8: np.ndarray, kw: int, kh: int) -> np.ndarray:
    """Fast box average using integral image on uint8 (0/1) mask -> float32."""
    # cv2.boxFilter on float32 with anchor=(0,0) on 680x450 is ~0.35 ms in OpenCV!
    return cv2.boxFilter(mask_u8, cv2.CV_32F, (kw, kh), anchor=(0, 0),
                         normalize=True, borderType=cv2.BORDER_CONSTANT)


def _read_hp_bar(
    hsv_roi: np.ndarray,
    bx: int,
    by: int,
    owner: str,
    other_badges: List[Tuple[int, int]],
) -> Tuple[bool, float, int]:
    """Read HP bar immediately to the right of badge (bx, by) in ROI coords.

    Returns (has_bar, hp_frac, bar_len_px).
    """
    h, w = hsv_roi.shape[:2]
    x0 = bx + BADGE_W
    max_len = min(46, w - x0)
    if max_len < 11 or by + 10 >= h:
        return False, 1.0, 0

    # Bar interior is empirically locked to rows [by+4 .. by+8] (5 px tall).
    strip = hsv_roi[by + 4:by + 9, x0:x0 + max_len]
    H, S, V = strip[..., 0], strip[..., 1], strip[..., 2]

    if owner == "enemy":
        # Crimson-pink fill (or 1-frame white hit-flash)
        fill_px = (((H >= 165) | (H <= 5)) & (S >= 95) & (V >= 170)) | ((S <= 38) & (V >= 232))
        # Empty track is STRICTLY dark maroon-crimson (H in 160..180 or 0..4), NEVER brown/orange tint (H=8..18)!
        empty_px = ((H >= 160) | (H <= 4)) & (S >= 55) & (V >= 42) & (V <= 138)
    else:
        fill_px = ((H >= 96) & (H <= 116) & (S >= 75) & (V >= 170)) | ((S <= 38) & (V >= 232))
        empty_px = (H >= 94) & (H <= 140) & (S >= 42) & (V >= 45) & (V <= 145)

    fill_col = fill_px.sum(axis=0) >= 3
    empty_col = empty_px.sum(axis=0) >= 3
    bar_col = fill_col | empty_col

    # Check if another badge overlaps our bar horizontally
    occluded_at = max_len
    for obx, oby in other_badges:
        if obx > bx + 8 and obx < x0 + max_len and abs(oby - by) <= 11:
            occluded_at = min(occluded_at, obx - x0)

    # Bar must start within first 2 px of badge right edge
    if not bar_col[:2].any():
        return False, 1.0, 0

    # Walk right allowing at most a 2-px boundary gap
    end = -1
    gap = 0
    for c in range(max_len):
        if bar_col[c]:
            end = c
            gap = 0
        else:
            gap += 1
            if gap > 2:
                break

    bar_len = end + 1
    if bar_len < 12:
        return False, 1.0, 0

    # Measure filled length: contiguous fill from left (allow 1 px dip)
    fill_end = -1
    fgap = 0
    for c in range(min(bar_len, occluded_at)):
        if fill_col[c]:
            fill_end = c
            fgap = 0
        else:
            fgap += 1
            if fgap > 1:
                break
    fill_len = fill_end + 1

    # If NO filled pixels were found at all, require a very crisp dark top+bottom border
    # along the empty bar (rules out dark maroon background behind full-HP enemy badges!).
    if fill_len == 0:
        top_v = hsv_roi[max(0, by + 3), x0:x0 + bar_len, 2].mean()
        bot_v = hsv_roi[min(h - 1, by + 9), x0:x0 + bar_len, 2].mean()
        # Real nearly-dead HP bar has crisp dark outline & dark maroon interior (V < 105)
        int_v = V[:, :bar_len].mean()
        if not (int_v < 105 and (top_v < 115 or bot_v < 115)):
            return False, 1.0, 0

    # Reject non-bar uniform colored blocks extending above AND below the bar strip
    chk_w = min(bar_len, 16)
    above = hsv_roi[max(0, by + 1):by + 3, x0 + 2:x0 + chk_w]
    below = hsv_roi[by + 10:min(h, by + 13), x0 + 2:x0 + chk_w]
    if above.size > 0 and below.size > 0:
        if owner == "enemy":
            ab_c = (((above[..., 0] >= 165) | (above[..., 0] <= 5)) & (above[..., 1] >= 110) & (above[..., 2] >= 150)).mean()
            bl_c = (((below[..., 0] >= 165) | (below[..., 0] <= 5)) & (below[..., 1] >= 110) & (below[..., 2] >= 150)).mean()
        else:
            ab_c = ((above[..., 0] >= 96) & (above[..., 0] <= 116) & (above[..., 1] >= 110) & (above[..., 2] >= 150)).mean()
            bl_c = ((below[..., 0] >= 96) & (below[..., 0] <= 116) & (below[..., 1] >= 110) & (below[..., 2] >= 150)).mean()
        if ab_c > 0.72 and bl_c > 0.72:
            return False, 1.0, 0

    eff_len = max(bar_len, 24) if (occluded_at < bar_len and occluded_at >= 10) else bar_len
    hp_frac = 0.03 if fill_len <= 0 else float(np.clip(fill_len / float(eff_len), 0.02, 1.0))
    return True, hp_frac, int(eff_len)


def detect_badges(
    hsv_roi: np.ndarray,
    badge_excl: np.ndarray,
    ui_mask: np.ndarray,
    arena_mask: np.ndarray,
) -> List[dict]:
    """Detect all ally (blue) and enemy (red) 12x14 level badges in ROI coords and read HP bars."""
    H, S, V = hsv_roi[..., 0], hsv_roi[..., 1], hsv_roi[..., 2]
    h, w = H.shape

    white_b = (S <= 82) & (V >= 188)
    dark_b = V <= 115
    red_b = ((H >= 166) | (H <= 5)) & (S >= 112) & (V >= 100)
    blue_b = (H >= 98) & (H <= 116) & (S >= 110) & (V >= 110)

    valid_region = arena_mask & (~badge_excl) & (~ui_mask)
    wht_core_all = _box_mean_u8(white_b.astype(np.uint8), 8, 9)

    ym, xm = h - BADGE_H - 1, w - BADGE_W - 1
    wht_s = wht_core_all[2:ym + 2, 2:xm + 2]
    wht_ok = (wht_s >= 0.09) & (wht_s <= 0.72) & valid_region[7:ym + 7, 6:xm + 6]

    raw_badges: List[dict] = []

    for owner, col_b in (("enemy", red_b), ("ally", blue_b)):
        col_u8 = col_b.astype(np.uint8)
        b_h2_w10 = _box_mean_u8(col_u8, 10, 2)
        b_h10_w3 = _box_mean_u8(col_u8, 3, 10)
        b_full_fill = _box_mean_u8((col_b | white_b | dark_b).astype(np.uint8), BADGE_W, BADGE_H)
        b_full_col = _box_mean_u8(col_u8, BADGE_W, BADGE_H)

        top_s = b_h2_w10[0:ym, 1:xm + 1]
        bot_s = b_h2_w10[12:ym + 12, 1:xm + 1]
        lft_s = b_h10_w3[2:ym + 2, 0:xm]
        rgt_s = b_h10_w3[2:ym + 2, 9:xm + 9]
        fil_s = b_full_fill[0:ym, 0:xm]
        col_s = b_full_col[0:ym, 0:xm]

        min_side = 0.30 if owner == "ally" else 0.34
        gate = (
            wht_ok
            & (top_s >= 0.42)
            & (bot_s >= 0.42)
            & (lft_s >= min_side)
            & (rgt_s >= min_side)
            & (fil_s >= 0.76)
            & (col_s >= 0.34)
        )
        if not gate.any():
            continue

        wht_opt = 1.0 - np.clip(np.abs(wht_s - 0.32) / 0.35, 0.0, 1.0)
        score = (0.28 * top_s + 0.28 * bot_s + 0.14 * lft_s + 0.14 * rgt_s + 0.16 * wht_opt) * gate

        dil = cv2.dilate(score, np.ones((11, 11), np.uint8))
        peaks = (score > 0.56) & (score == dil)
        ys, xs = np.where(peaks)

        order = np.argsort(-score[ys, xs])
        kept: List[Tuple[int, int, float]] = []
        for idx in order:
            x, y = int(xs[idx]), int(ys[idx])
            sc = float(score[y, x])
            if any(abs(x - kx) < 9 and abs(y - ky) < 10 for kx, ky, _ in kept):
                continue
            # Only reject solid-wall false badges surrounded on ALL 4 sides by dense uniform color
            # (allows hit-flashing enemy units whose sprite turns pink directly below the badge!)
            if y >= 2 and x >= 2 and x + BADGE_W + 2 < w:
                above_row = col_u8[y - 2, x + 1:x + 11].mean()
                below_row = col_u8[min(h - 1, y + BADGE_H + 1), x + 1:x + 11].mean()
                left_col = col_u8[y + 1:y + BADGE_H - 1, x - 2].mean()
                right_col = col_u8[y + 1:y + BADGE_H - 1, x + BADGE_W + 1].mean()
                if above_row > 0.90 and below_row > 0.90 and left_col > 0.80 and right_col > 0.80:
                    continue
            kept.append((x, y, sc))

        for bx, by, sc in kept:
            raw_badges.append({"owner": owner, "bx": bx, "by": by, "score": sc})

    all_xy = [(b["bx"], b["by"]) for b in raw_badges]
    final_badges = []
    for i, b in enumerate(raw_badges):
        others = [xy for j, xy in enumerate(all_xy) if j != i]
        has_bar, hp_frac, bar_len = _read_hp_bar(hsv_roi, b["bx"], b["by"], b["owner"], others)
        # Empirically: ally troops NEVER show a standalone blue badge without an HP bar.
        if b["owner"] == "ally" and not has_bar:
            continue
        b["has_bar"] = has_bar
        b["hp_frac"] = hp_frac
        b["bar_len"] = bar_len
        final_badges.append(b)

    return final_badges


# ---------------------------------------------------------------------------
# Deploy Clock Detector (in ROI coords)
# ---------------------------------------------------------------------------

def detect_deploy_clocks(
    hsv_roi: np.ndarray,
    badge_excl: np.ndarray,
    arena_mask: np.ndarray,
) -> List[dict]:
    """Detect gold-rimmed deploy clocks (~20x20 px) with blue (ally) or red (enemy) wedge."""
    H, S, V = hsv_roi[..., 0], hsv_roi[..., 1], hsv_roi[..., 2]
    h, w = H.shape

    gold = ((H >= 16) & (H <= 30) & (S >= 145) & (V >= 150) & arena_mask & (~badge_excl)).astype(np.uint8)
    if gold.sum() < 70:
        return []

    blue_w = (H >= 96) & (H <= 116) & (S >= 100) & (V >= 165)
    red_w = ((H <= 10) | (H >= 170)) & (S >= 145) & (V >= 170)
    cream_w = (S <= 65) & (V >= 180)

    gold_c = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(gold_c)
    clocks = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (15 <= bw <= 32 and 15 <= bh <= 34 and 70 <= area <= 550):
            continue
        if abs(bw - bh) > 8:
            continue
        cx, cy = int(round(cents[i][0])), int(round(cents[i][1]))
        ix0, ix1 = max(0, cx - 6), min(w, cx + 6)
        iy0, iy1 = max(0, cy - 6), min(h, cy + 6)
        inner_area = max(1, (ix1 - ix0) * (iy1 - iy0))
        b_frac = blue_w[iy0:iy1, ix0:ix1].sum() / inner_area
        r_frac = red_w[iy0:iy1, ix0:ix1].sum() / inner_area
        c_frac = cream_w[iy0:iy1, ix0:ix1].sum() / inner_area
        if b_frac >= 0.14 and (b_frac + c_frac) >= 0.45 and b_frac > r_frac * 1.5:
            clocks.append({"owner": "ally", "cx": cx, "cy": cy, "w": bw, "h": bh, "score": float(b_frac + c_frac)})
        elif r_frac >= 0.18 and (r_frac + c_frac) >= 0.45 and r_frac > b_frac * 1.5:
            clocks.append({"owner": "enemy", "cx": cx, "cy": cy, "w": bw, "h": bh, "score": float(r_frac + c_frac)})
    return clocks


# ---------------------------------------------------------------------------
# Fast Half-Res Online Adaptive Background (225x340 -> ~2.5 ms/frame!)
# ---------------------------------------------------------------------------

class ArenaBackground:
    """Fast half-res online arena background model (~2.5 ms/frame).

    - Works on ANY Clash Royale arena (Training Camp, Ranked Goblin Stadium, Bone Pit, etc.)
      with zero pre-captured background needed.
    - Dynamically detects the exact orange-tint boundary row y_tint_roi per arena so the
      un-tinted river and bridges NEVER get false-tinted!
    - Learns the arena's own floor color palette online for arena-agnostic ghost rejection.
    - Never bakes detected units/buildings into the background (excludes claimed mask).
    """

    BG_W, BG_H = NORM_W // 2, ROI_H // 2  # 225 x 340

    def __init__(self, calib: dict, init_bg_bgr: Optional[np.ndarray] = None):
        self.calib = calib
        self.y_riv_roi = int(L.ego_to_px(9.0, 15.6, NORM_W, NORM_H, calib)[1]) - ROI_Y0
        self.y_riv_half = self.y_riv_roi // 2
        self.y_tint_roi = self.y_riv_roi        # dynamically refined on tinted frames!
        self.floor_hsv: Optional[Tuple[float, float, float]] = None
        self.bg: Optional[np.ndarray] = None
        self._buf: List[np.ndarray] = []
        self._frame_idx = 0
        self._max_buf = 13
        self.last_tinted = False
        self._has_clean_bg = False
        if init_bg_bgr is not None:
            b = init_bg_bgr
            if b.shape[:2] != (NORM_H, NORM_W):
                b = cv2.resize(b, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)
            b_roi = b[ROI_Y0:ROI_Y1]
            self.bg = cv2.resize(b_roi, (self.BG_W, self.BG_H), interpolation=cv2.INTER_AREA).astype(np.float32)
            self._has_clean_bg = True

    @staticmethod
    def _is_enemy_tinted_half(small_bgr: np.ndarray, bg: Optional[np.ndarray] = None) -> bool:
        # Central enemy floor patch in half-res ROI coords: y_full=235..345 -> y_half=78..132
        p1 = small_bgr[78:132, 70:155]
        if bg is not None:
            b1 = bg[78:132, 70:155]
            dr = float(np.median(p1[..., 2].astype(np.float32) - b1[..., 2]))
            dg = float(np.median(p1[..., 1].astype(np.float32) - b1[..., 1]))
            return (dr - dg) > 35.0
        return float(np.median(p1[..., 2]) - np.median(p1[..., 1])) > 12.0

    def _detect_tint_cutoff_half(self, small_bgr: np.ndarray) -> int:
        """Find the exact half-res row where the enemy-half orange tint ends (just above the river)."""
        # Scan central columns (between the two bridges) across y_full in [370..450] -> y_half in [145..185]
        r0, r1 = 142, 188
        im_s = small_bgr[r0:r1, 65:160].astype(np.float32)
        bg_s = self.bg[r0:r1, 65:160]
        # Under orange tint, (im_R - im_G) - (bg_R - bg_G) is ~+60..+90; below tint it drops to ~0!
        rg_shift = np.median((im_s[..., 2] - im_s[..., 1]) - (bg_s[..., 2] - bg_s[..., 1]), axis=1)
        tinted_rows = np.flatnonzero(rg_shift > 28.0)
        if len(tinted_rows) > 0:
            return r0 + int(tinted_rows[-1]) + 1
        return self.y_riv_half

    def diff(self, bgr_roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Compute full-ROI diff_mag (float32) and shadow_mask (bool) against current bg."""
        small = cv2.resize(bgr_roi, (self.BG_W, self.BG_H), interpolation=cv2.INTER_AREA)
        self._last_small = small
        # Only compare against self.bg for tint detection once self.bg contains untinted frame(s)!
        ref_bg = self.bg if (self.bg is not None and (len(self._buf) >= 1 or self._has_clean_bg)) else None
        tinted = self._is_enemy_tinted_half(small, ref_bg)
        self.last_tinted = tinted

        if self.bg is None:
            self.bg = small.astype(np.float32)
            if not tinted:
                self._buf.append(small)
            return np.zeros((ROI_H, NORM_W), dtype=np.float32), np.zeros((ROI_H, NORM_W), dtype=bool), tinted

        # If we started on a tinted frame, replace self.bg immediately on the first clean untinted frame!
        if not tinted and len(self._buf) == 0 and not self._has_clean_bg:
            self.bg = small.astype(np.float32)
            self._buf.append(small)
            return np.zeros((ROI_H, NORM_W), dtype=np.float32), np.zeros((ROI_H, NORM_W), dtype=bool), False

        bg_adj = self.bg.copy()
        if tinted:
            yc = self._detect_tint_cutoff_half(small)
            self.y_tint_roi = yc * 2
            bg_top = bg_adj[18:max(24, yc - 2), 16:208]
            im_top = small[18:max(24, yc - 2), 16:208].astype(np.float32)
            slopes = np.array([0.625, 0.637, 0.886], dtype=np.float32)
            bias = np.median(im_top - bg_top * slopes, axis=(0, 1))
            bg_adj[:yc] = np.clip(bg_adj[:yc] * slopes + bias, 0.0, 255.0)
        else:
            # Refresh arena floor color stats occasionally from clean central arena floor
            if self.floor_hsv is None or self._frame_idx % 20 == 0:
                p_bot = small[195:245, 70:155]  # clean own-half center floor
                phsv = cv2.cvtColor(p_bot, cv2.COLOR_BGR2HSV)
                self.floor_hsv = (
                    float(np.median(phsv[..., 0])),
                    float(np.median(phsv[..., 1])),
                    float(np.median(phsv[..., 2])),
                )

        im_f = small.astype(np.float32)
        dvec = im_f - bg_adj
        dmag_s = np.sqrt((dvec * dvec).sum(axis=2))

        bg_lum = bg_adj.mean(axis=2) + 1e-3
        ratio = im_f.mean(axis=2) / bg_lum
        col_err = np.abs(im_f - bg_adj * ratio[..., None]).mean(axis=2)
        sh_s = ((ratio >= 0.45) & (ratio <= 0.82) & (col_err < 14.0) & (bg_lum > 65.0)).astype(np.uint8)

        diff_mag = cv2.resize(dmag_s, (NORM_W, ROI_H), interpolation=cv2.INTER_LINEAR)
        shadow_mask = cv2.resize(sh_s, (NORM_W, ROI_H), interpolation=cv2.INTER_NEAREST) > 0
        return diff_mag, shadow_mask, tinted

    def update(self, exclude_mask_roi: Optional[np.ndarray] = None):
        """Update background model AFTER detection so known units/buildings never bake into bg."""
        self._frame_idx += 1
        small = self._last_small
        tinted = self.last_tinted
        if self.bg is None:
            return

        if exclude_mask_roi is not None:
            excl_s = cv2.resize(exclude_mask_roi.astype(np.uint8), (self.BG_W, self.BG_H),
                                interpolation=cv2.INTER_NEAREST) > 0
        else:
            excl_s = np.zeros((self.BG_H, self.BG_W), dtype=bool)

        if not tinted:
            if len(self._buf) < self._max_buf:
                if self._frame_idx <= 4 or self._frame_idx % 3 == 0:
                    clean = small.copy()
                    if excl_s.any() and len(self._buf) >= 1:
                        clean[excl_s] = self.bg[excl_s].astype(np.uint8)
                    self._buf.append(clean)
                    if len(self._buf) >= 3 and len(self._buf) % 2 == 1:
                        self.bg = np.median(np.stack(self._buf, axis=0), axis=0).astype(np.float32)
            else:
                d_now = np.abs(small.astype(np.float32) - self.bg).mean(axis=2)
                static = (d_now < 14.0) & (~excl_s)
                self.bg[static] = 0.92 * self.bg[static] + 0.08 * small[static]
                unclaimed_diff = (~static) & (~excl_s)
                self.bg[unclaimed_diff] = 0.965 * self.bg[unclaimed_diff] + 0.035 * small[unclaimed_diff]
        else:
            # Bottom half (below exact tint cutoff) is never tinted -> update safely
            y0 = min(self.BG_H - 1, (self.y_tint_roi // 2) + 8)
            d_bot = np.abs(small[y0:].astype(np.float32) - self.bg[y0:]).mean(axis=2)
            st_b = (d_bot < 14.0) & (~excl_s[y0:])
            self.bg[y0:][st_b] = 0.92 * self.bg[y0:][st_b] + 0.08 * small[y0:][st_b]


# ---------------------------------------------------------------------------
# Shadow / Air Analysis Helper (in ROI coords)
# ---------------------------------------------------------------------------

def _probe_air_shadow(
    shadow_mask: np.ndarray,
    fg_sprite: np.ndarray,
    cx: float,
    sprite_bot_y: float,
    other_unit_mask: Optional[np.ndarray] = None,
    invalid_shadow_mask: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """Check for a detached cast shadow 20..72 px below the bottom of a unit sprite.

    Crucial discrimination between ground and air units:
      - Ground units ALWAYS have a shadow touching their feet ([sy1-2 .. sy1+11]).
      - Air units have CLEAN BRIGHT GROUND immediately under the sprite ([sy1+2 .. sy1+15])
        and a compact detached oval shadow far below ([sy1+20 .. sy1+72]), NOT on tower bases,
        river banks, or wooden bridges.
    """
    h, w = shadow_mask.shape
    ix = int(round(cx))
    iy_bot = int(round(sprite_bot_y))
    x0, x1 = max(0, ix - 20), min(w, ix + 20)
    y_search0 = min(h, iy_bot + 18)
    y_search1 = min(h, iy_bot + 72)
    if x1 - x0 < 8 or y_search1 - y_search0 < 12:
        return 0.0, None

    # 1. Check immediate feet region [iy_bot+1 .. iy_bot+14]:
    #    If there is solid sprite OR touching ground shadow right at feet -> GROUND unit!
    g_y0, g_y1 = min(h, iy_bot + 1), min(h, iy_bot + 15)
    g_x0, g_x1 = max(0, ix - 11), min(w, ix + 11)
    if g_y1 > g_y0 and g_x1 > g_x0:
        if fg_sprite[g_y0:g_y1, g_x0:g_x1].mean() > 0.28:
            return 0.0, None
        # Ground unit's shadow touches directly beneath feet!
        feet_sh = shadow_mask[max(0, iy_bot - 1):min(h, iy_bot + 11), g_x0:g_x1].mean()
        if feet_sh > 0.14:
            return 0.0, None

    # 2. Look for detached shadow oval in [iy_bot+18 .. iy_bot+72] NOT owned by another unit,
    #    tower base, or river/bridge band (dark bridge planks & river edges mimic shadows!).
    sh_win = shadow_mask[y_search0:y_search1, x0:x1] & (~fg_sprite[y_search0:y_search1, x0:x1])
    if other_unit_mask is not None:
        sh_win = sh_win & (~other_unit_mask[y_search0:y_search1, x0:x1])
    if invalid_shadow_mask is not None:
        sh_win = sh_win & (~invalid_shadow_mask[y_search0:y_search1, x0:x1])

    if int(sh_win.sum()) < 36:
        return 0.0, None

    n, _, stats, cents = cv2.connectedComponentsWithStats(sh_win.astype(np.uint8))
    best_area = 0
    best_c = None
    for i in range(1, n):
        sx, sy, sw, sh, area = stats[i]
        if area > best_area and 7 <= sw <= 36 and 5 <= sh <= 26:
            best_area = area
            best_c = (x0 + float(cents[i][0]), y_search0 + float(cents[i][1]))
    if best_c is None or best_area < 36:
        return 0.0, None

    if abs(best_c[0] - cx) > 14:
        return 0.0, None

    dy = best_c[1] - iy_bot
    if dy < 22:
        return 0.0, None

    # Reject if the shadow falls inside the river/bridge strip (full y in 390..450)
    sh_y_full = best_c[1] + ROI_Y0
    if 390 <= sh_y_full <= 450:
        return 0.0, None

    cue = float(np.clip((best_area - 28.0) / 100.0, 0.30, 1.0))
    return cue, best_c


# ---------------------------------------------------------------------------
# Priority 5: Active Spell Detector (in ROI coords -> ~2 ms/frame!)
# ---------------------------------------------------------------------------

class SpellDetector:
    """Detects active spells: arrows, fireball, poison, zap, log, lightning."""

    def __init__(self, calib: dict):
        self.calib = calib
        self._prev_bgr: Optional[np.ndarray] = None
        self._prev_v: Optional[np.ndarray] = None
        self._prev_tinted: bool = False
        self._prev_fire_pts: List[Tuple[float, float, float]] = []       # (t, px, py_full)
        self._recent_previews: List[Tuple[float, str, float, float]] = []  # (t, spell, ex, ey)
        self._prev_log_pts: List[Tuple[float, float, float]] = []        # (t, px, py_full)
        self._poison_accum: Optional[np.ndarray] = None
        self._last_t: float = 0.0

    def reset(self):
        self._prev_bgr = None
        self._prev_v = None
        self._prev_tinted = False
        self._prev_fire_pts.clear()
        self._recent_previews.clear()
        self._prev_log_pts.clear()
        self._poison_accum = None
        self._last_t = 0.0

    def detect(
        self,
        bgr_roi: np.ndarray,
        hsv_roi: np.ndarray,
        diff_mag: np.ndarray,
        fg_tower: np.ndarray,
        tinted: bool,
        t: float,
        unit_excl: Optional[np.ndarray] = None,
    ) -> List[SpellDetection]:
        h, w = bgr_roi.shape[:2]
        H, S, V = hsv_roi[..., 0], hsv_roi[..., 1], hsv_roi[..., 2]
        spells: List[SpellDetection] = []
        dt = max(0.05, t - self._last_t) if self._last_t > 0 else 0.25
        self._last_t = t

        self._recent_previews = [p for p in self._recent_previews if t - p[0] <= 2.2]

        # Playable inner ROI
        ar = np.zeros((h, w), dtype=bool)
        ar[15:h - 12, 8:w - 8] = True

        # -----------------------------------------------------------------
        # 1. Own spell cast preview ring (bright white translucent circle)
        # -----------------------------------------------------------------
        white_ring = (S <= 42) & (V >= 228) & ar
        if int(white_ring.sum()) > 260:
            wr_u8 = cv2.morphologyEx(white_ring.astype(np.uint8) * 255,
                                     cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            cnts, _ = cv2.findContours(wr_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                if len(c) < 42:
                    continue
                (cx, cy), rad = cv2.minEnclosingCircle(c)
                if not (42 <= rad <= 108):
                    continue
                pts = c.reshape(-1, 2).astype(np.float32)
                dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                on_rim = (np.abs(dists - rad) <= 6.5).mean()
                iy0, iy1 = max(0, int(cy - rad * 0.4)), min(h, int(cy + rad * 0.4))
                ix0, ix1 = max(0, int(cx - rad * 0.4)), min(w, int(cx + rad * 0.4))
                int_white = white_ring[iy0:iy1, ix0:ix1].mean() if (iy1 > iy0 and ix1 > ix0) else 1.0
                angs = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
                ang_bins = np.unique(((angs + np.pi) / (2 * np.pi) * 24).astype(int) % 24)
                if on_rim >= 0.38 and len(ang_bins) >= 6 and int_white < 0.56:
                    ex, ey = L.px_to_ego(cx, cy + ROI_Y0, NORM_W, NORM_H, self.calib)
                    ex, ey = float(np.clip(ex, 0, 18)), float(np.clip(ey, 0, 32))
                    sname = "arrows" if rad >= 74 else "fireball"
                    self._recent_previews.append((t, sname, ex, ey))
                    spells.append(SpellDetection(
                        spell=sname, owner="ally", x=ex, y=ey,
                        confidence=min(1.0, float(on_rim)), phase="preview",
                    ))

        # -----------------------------------------------------------------
        # 2. Fireball (blazing orange-yellow projectile streak or fiery blast)
        # -----------------------------------------------------------------
        fire = (H >= 6) & (H <= 26) & (S >= 198) & (V >= 228) & ar
        if int(fire.sum()) >= 320:
            fire_u8 = cv2.morphologyEx(fire.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            n, _, stats, cents = cv2.connectedComponentsWithStats(fire_u8)
            new_fire_pts = []
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                # Require substantial fiery area (rejects small Bomber bomb sparks ~250-450 px!)
                if area < 420:
                    continue
                cx, cy = float(cents[i][0]), float(cents[i][1])
                cy_full = cy + ROI_Y0
                # Reject tall golden tower-collapse pillars directly over a tower
                if fg_tower[int(cy), int(cx)] and bh > bw * 1.15 and H[y:y + bh, x:x + bw][fire[y:y + bh, x:x + bw]].mean() > 19.0:
                    continue
                patch_h = H[y:y + bh, x:x + bw][fire[y:y + bh, x:x + bw]]
                patch_v = V[y:y + bh, x:x + bw][fire[y:y + bh, x:x + bw]]
                if (patch_h <= 17).mean() < 0.28 or (patch_v >= 246).mean() < 0.38:
                    continue
                if self._prev_bgr is not None:
                    fdiff = np.abs(bgr_roi[y:y + bh, x:x + bw].astype(np.int16)
                                   - self._prev_bgr[y:y + bh, x:x + bw].astype(np.int16)).mean()
                    if fdiff < 26.0:
                        continue

                new_fire_pts.append((t, cx, cy_full))
                ex, ey = L.px_to_ego(cx, cy_full, NORM_W, NORM_H, self.calib)
                ex, ey = float(np.clip(ex, 0, 18)), float(np.clip(ey, 0, 32))

                # Determine owner:
                # 1) Match recent ally fireball preview near target or along King->target ray!
                owner = None
                for pt, ps, pex, pey in self._recent_previews:
                    if ps == "fireball" and math.hypot(ex - pex, ey - pey) <= 4.5:
                        owner = "ally"
                        break
                # 2) Trajectory vertical direction (moving UP = ally, moving DOWN = enemy)
                if owner is None:
                    for pt, px0, py0 in self._prev_fire_pts:
                        if 0.04 <= t - pt <= 0.6 and math.hypot(cx - px0, cy_full - py0) < 220:
                            dy = cy_full - py0
                            if abs(dy) > 10:
                                owner = "ally" if dy < 0 else "enemy"
                                break
                if owner is None:
                    owner = "ally" if ey > 16.0 else "enemy"

                phase = "impact" if (area > 850 and 0.6 <= bw / max(1, bh) <= 1.6) else "projectile"
                spells.append(SpellDetection(
                    spell="fireball", owner=owner, x=ex, y=ey,
                    confidence=float(np.clip(area / 800.0, 0.60, 1.0)), phase=phase,
                ))
            self._prev_fire_pts = [p for p in self._prev_fire_pts if t - p[0] <= 0.6] + new_fire_pts
        else:
            self._prev_fire_pts = [p for p in self._prev_fire_pts if t - p[0] <= 0.6]

        # -----------------------------------------------------------------
        # 3. Zap & Lightning (intense electric cyan-blue flash OUTSIDE towers/single units)
        # -----------------------------------------------------------------
        if self._prev_v is not None:
            dv = V.astype(np.int16) - self._prev_v.astype(np.int16)
            # Exclude static tower footprints AND individual ally unit footprints (prevents
            # hit-flashing Giants/Mini PEKKAs from triggering Zap, while real Zap R~55px spills wide!).
            elec = (H >= 104) & (H <= 142) & (S >= 105) & (V >= 218) & (dv > 38) & ar & (~fg_tower)
            if unit_excl is not None:
                elec = elec & (~unit_excl)
            if int(elec.sum()) >= 460:
                el_u8 = cv2.morphologyEx(elec.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                n, _, stats, cents = cv2.connectedComponentsWithStats(el_u8)
                for i in range(1, n):
                    x, y, bw, bh, area = stats[i]
                    # Reject compact single-unit hit-flashes (e.g. Mini PEKKA turning blue ~25-44 px)
                    # Real Zap (R~2.5 tiles = 55 px) & Lightning span >= 50 px across!
                    is_lightning = (bh >= 92 and bh > bw * 1.9 and area >= 550)
                    is_zap = (area >= 720 and bw >= 48 and bh >= 46)
                    if not (is_lightning or is_zap):
                        continue
                    sub_v = V[y:y + bh, x:x + bw]
                    sub_s = S[y:y + bh, x:x + bw]
                    arc_px = int(((sub_v >= 242) & (sub_s <= 85)).sum())
                    if arc_px < 42:
                        continue
                    cx, cy = float(cents[i][0]), float(cents[i][1])
                    ex, ey = L.px_to_ego(cx, cy + ROI_Y0, NORM_W, NORM_H, self.calib)
                    ex, ey = float(np.clip(ex, 0, 18)), float(np.clip(ey, 0, 32))
                    sname = "lightning" if is_lightning else "zap"
                    owner = "enemy" if ey < 16.0 else "ally"
                    spells.append(SpellDetection(
                        spell=sname, owner=owner, x=ex, y=ey,
                        confidence=float(np.clip(area / 750.0, 0.55, 0.95)), phase="impact",
                    ))

        # -----------------------------------------------------------------
        # 4. Arrows impact (wide translucent red-rimmed rain circle)
        # -----------------------------------------------------------------
        if not any(s.spell == "arrows" for s in spells) and self._prev_bgr is not None:
            # Compute frame diff at half resolution (225x340 -> 4x faster, ~1 ms!)
            sh_h, sh_w = h // 2, w // 2
            cur_s = cv2.resize(bgr_roi, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
            prv_s = cv2.resize(self._prev_bgr, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
            fdiff_s = np.abs(cur_s.astype(np.int16) - prv_s.astype(np.int16)).sum(axis=2)
            # First check if a recent ally Arrows preview is now impacting
            matched_preview = False
            for pt, ps, pex, pey in self._recent_previews:
                if ps == "arrows" and 0.35 <= t - pt <= 1.8:
                    px, py = L.ego_to_px(pex, pey, NORM_W, NORM_H, self.calib)
                    iy, ix = int((py - ROI_Y0) * 0.5), int(px * 0.5)
                    y0, y1 = max(0, iy - 42), min(sh_h, iy + 42)
                    x0, x1 = max(0, ix - 42), min(sh_w, ix + 42)
                    if y1 > y0 and x1 > x0:
                        specks = (fdiff_s[y0:y1, x0:x1] > 70).mean()
                        if specks > 0.025:
                            spells.append(SpellDetection(
                                spell="arrows", owner="ally", x=pex, y=pey,
                                confidence=0.88, phase="impact",
                            ))
                            matched_preview = True
                            break

            # Otherwise detect unannounced (enemy) Arrows impact by dense wide circular rain
            if not matched_preview and not (tinted != self._prev_tinted):
                ar_s = ar[::2, ::2] & (~fg_tower[::2, ::2])
                speck = ((fdiff_s > 80) & ar_s).astype(np.uint8)
                if 50 <= int(speck.sum()) <= 1200:
                    n, _, stats, cents = cv2.connectedComponentsWithStats(speck)
                    small_pts = [
                        (float(cents[i][0]) * 2.0, float(cents[i][1]) * 2.0)
                        for i in range(1, n)
                        if 1 <= stats[i][4] <= 12
                    ]
                    if len(small_pts) >= 26:
                        pts_arr = np.array(small_pts, dtype=np.float32)
                        best_k, best_c = 0, None
                        for p in pts_arr[::2]:
                            d = np.hypot(pts_arr[:, 0] - p[0], pts_arr[:, 1] - p[1])
                            m = d <= 85.0
                            k = int(m.sum())
                            if k > best_k:
                                best_k = k
                                best_c = pts_arr[m].mean(axis=0)
                        if best_k >= 26 and best_c is not None:
                            d = np.hypot(pts_arr[:, 0] - best_c[0], pts_arr[:, 1] - best_c[1])
                            in_c = pts_arr[d <= 85.0]
                            if in_c[:, 0].std() > 30 and in_c[:, 1].std() > 28:
                                ex, ey = L.px_to_ego(best_c[0], best_c[1] + ROI_Y0, NORM_W, NORM_H, self.calib)
                                owner = "ally" if ey > 16.0 else "enemy"
                                spells.append(SpellDetection(
                                    spell="arrows", owner=owner,
                                    x=float(np.clip(ex, 0, 18)), y=float(np.clip(ey, 0, 32)),
                                    confidence=min(0.85, best_k / 38.0), phase="impact",
                                ))

        # -----------------------------------------------------------------
        # 5. Poison (persistent circular orange-amber bubbling zone ~R=75 px)
        # -----------------------------------------------------------------
        # Reset accumulator on tint toggles so tint artifacts never mimic Poison
        if tinted != self._prev_tinted and self._poison_accum is not None:
            self._poison_accum[:440 - ROI_Y0] *= 0.2
        pois_px = ((H >= 2) & (H <= 14) & (S >= 135) & (V >= 130) & (diff_mag > 28) & ar & (~fg_tower))
        # Exclude wooden bridges (y_full in 395..450)
        pois_px[395 - ROI_Y0:450 - ROI_Y0, :] = False
        if tinted:
            pois_px[:445 - ROI_Y0, :] = False
        # Downsample 4x for ultra-fast accumulation (~0.05 ms!)
        p_small = cv2.resize(pois_px.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        if self._poison_accum is None:
            self._poison_accum = p_small * 0.2
        else:
            decay = math.exp(-dt / 1.5)
            self._poison_accum = self._poison_accum * decay + p_small * (1.0 - decay)
        p_hot = (self._poison_accum > 0.38).astype(np.uint8)
        if int(p_hot.sum()) > 160:  # >2560 px^2 at full res
            p_hot = cv2.morphologyEx(p_hot, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            n, _, stats, cents = cv2.connectedComponentsWithStats(p_hot)
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                if area >= 190 and 0.65 <= bw / max(1, bh) <= 1.55 and bw >= 16:
                    cx, cy = float(cents[i][0]) * 4.0, float(cents[i][1]) * 4.0
                    ex, ey = L.px_to_ego(cx, cy + ROI_Y0, NORM_W, NORM_H, self.calib)
                    owner = "ally" if ey > 16.0 else "enemy"
                    spells.append(SpellDetection(
                        spell="poison", owner=owner,
                        x=float(np.clip(ex, 0, 18)), y=float(np.clip(ey, 0, 32)),
                        confidence=min(0.9, area / 320.0), phase="zone",
                    ))

        # -----------------------------------------------------------------
        # 6. The Log (wide horizontal rolling brown spiked cylinder moving vertically)
        # -----------------------------------------------------------------
        brown_fg = ((H >= 9) & (H <= 22) & (S >= 75) & (S <= 185) & (V >= 70) & (V <= 185)
                    & (diff_mag > 38) & ar & (~fg_tower)).astype(np.uint8)
        new_logs = []
        if int(brown_fg.sum()) > 650:
            br_c = cv2.morphologyEx(brown_fg, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
            n, _, stats, cents = cv2.connectedComponentsWithStats(br_c)
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                y_full = y + ROI_Y0
                if 385 <= y_full <= 452:
                    continue
                if 66 <= bw <= 104 and 14 <= bh <= 32 and bw / max(1, bh) >= 2.5 and area >= 620:
                    cx, cy_full = float(cents[i][0]), float(cents[i][1]) + ROI_Y0
                    new_logs.append((t, cx, cy_full))
                    # Require fast straight vertical rolling motion vs previous frame
                    for pt, px0, py0 in self._prev_log_pts:
                        if 0.05 <= t - pt <= 0.45 and abs(cx - px0) < 16 and abs(cy_full - py0) >= 14:
                            owner = "ally" if cy_full < py0 else "enemy"
                            ex, ey = L.px_to_ego(cx, cy_full, NORM_W, NORM_H, self.calib)
                            spells.append(SpellDetection(
                                spell="log", owner=owner,
                                x=float(np.clip(ex, 0, 18)), y=float(np.clip(ey, 0, 32)),
                                confidence=0.80, phase="projectile",
                            ))
                            break
        self._prev_log_pts = [p for p in self._prev_log_pts if t - p[0] <= 0.45] + new_logs

        self._prev_bgr = bgr_roi.copy()
        self._prev_v = V.copy()
        self._prev_tinted = tinted
        return spells


# ---------------------------------------------------------------------------
# Priority 6 (Phase 2): Lightweight Unit Card Prototype Classifier
# ---------------------------------------------------------------------------

def unit_crop_feature(bgr: np.ndarray, cx: float, cy: float, half_w: int = 20, half_h: int = 22) -> np.ndarray:
    """Fast 96-dim HOG + HSV color descriptor for a unit sprite crop (~0.08 ms)."""
    h, w = bgr.shape[:2]
    x0, x1 = max(0, int(cx - half_w)), min(w, int(cx + half_w))
    y0, y1 = max(0, int(cy - half_h)), min(h, int(cy + half_h))
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return np.zeros(96, dtype=np.float32)

    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (24, 24), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ang = ((np.arctan2(gy, gx) % np.pi) / np.pi * 8).astype(np.int32) % 8
    hog = []
    for j in range(3):
        for i in range(3):
            m = mag[j * 8:(j + 1) * 8, i * 8:(i + 1) * 8].ravel()
            a = ang[j * 8:(j + 1) * 8, i * 8:(i + 1) * 8].ravel()
            hist = np.bincount(a, weights=m, minlength=8).astype(np.float32)
            hog.append(hist / (np.linalg.norm(hist) + 1e-6))
    v_hog = np.concatenate(hog)
    v_hog /= (np.linalg.norm(v_hog) + 1e-6)

    hsv = cv2.cvtColor(cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    fg_w = ~((hsv[..., 0] >= 28) & (hsv[..., 0] <= 52) & (hsv[..., 1] >= 80))
    if fg_w.sum() < 15:
        fg_w = np.ones((24, 24), dtype=bool)
    h_hist = np.bincount((hsv[..., 0][fg_w].astype(np.int32) * 16 // 180).clip(0, 15), minlength=16).astype(np.float32)
    s_hist = np.bincount((hsv[..., 1][fg_w].astype(np.int32) * 4 // 256).clip(0, 3), minlength=4).astype(np.float32)
    v_hist = np.bincount((hsv[..., 2][fg_w].astype(np.int32) * 4 // 256).clip(0, 3), minlength=4).astype(np.float32)
    v_col = np.concatenate([
        h_hist / (np.linalg.norm(h_hist) + 1e-6),
        0.5 * s_hist / (np.linalg.norm(s_hist) + 1e-6),
        0.5 * v_hist / (np.linalg.norm(v_hist) + 1e-6),
    ])
    v_col /= (np.linalg.norm(v_col) + 1e-6)

    feat = np.concatenate([0.65 * v_hog, 0.76 * v_col]).astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-6)


class CardClassifier:
    """Nearest-prototype unit card classifier loaded from templates/unit_prototypes.npz."""

    DEFAULT_PATH = os.path.join(HERE, "templates", "unit_prototypes.npz")

    def __init__(self, path: Optional[str] = None, min_sim: float = 0.85, min_margin: float = 0.025):
        self.path = path or self.DEFAULT_PATH
        self.min_sim = min_sim
        self.min_margin = min_margin
        self.cards: List[str] = []
        self.owners: List[str] = []
        self.feats: np.ndarray = np.zeros((0, 96), dtype=np.float32)
        if os.path.exists(self.path):
            self.load(self.path)

    def load(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.cards = [str(x) for x in d["cards"]]
        self.owners = [str(x) for x in d["owners"]] if "owners" in d else ["any"] * len(self.cards)
        self.feats = d["feats"].astype(np.float32)

    @property
    def ready(self) -> bool:
        return len(self.cards) > 0

    def predict(self, feat: np.ndarray, owner: str) -> Tuple[Optional[str], float]:
        if not self.ready or float(np.linalg.norm(feat)) < 1e-3:
            return None, 0.0
        with np.errstate(all="ignore"):
            sims = self.feats @ feat
        mask = np.array([(o == owner or o == "any") for o in self.owners], dtype=bool)
        if not mask.any():
            return None, 0.0
        # Best similarity per distinct card name
        best_per_card: Dict[str, float] = {}
        for idx in np.flatnonzero(mask):
            c = self.cards[int(idx)]
            s = float(sims[int(idx)])
            if s > best_per_card.get(c, -1.0):
                best_per_card[c] = s
        ranked = sorted(best_per_card.items(), key=lambda kv: -kv[1])
        top_card, top_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else 0.0
        if top_sim < self.min_sim or (top_sim - second_sim) < self.min_margin:
            return None, top_sim
        return top_card, top_sim


def _mask_badge_digits(bgr64: np.ndarray) -> np.ndarray:
    """Erase the white level digit inside enemy red badges so the CNN is 100% level-agnostic."""
    out = bgr64.copy()
    top = out[:36]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((H >= 164) | (H <= 6)) & (S >= 105) & (V >= 95)
    closed = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if 10 <= bh <= 22 and bw >= 9 and area >= 80:
            bx0, bx1 = x + 2, min(x + 12, x + bw - 1)
            by0, by1 = y + 2, min(y + 13, y + bh - 1)
            if bx1 > bx0 and by1 > by0:
                out[by0:by1, bx0:bx1] = (55, 42, 185)
    return out


def _conv3x3_s2_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pure-NumPy Conv2d(k=3, stride=2, padding=1) + ReLU matching PyTorch bit-for-bit."""
    n, c_in, h, wd = x.shape
    c_out = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    # sliding_window_view over H, W -> (N, C_in, H, W, 3, 3), then stride=2 -> (N, C_in, H/2, W/2, 3, 3)
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
    ho, wo = win.shape[2], win.shape[3]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c_in * 9)
    w_mat = w.reshape(c_out, c_in * 9).T
    with np.errstate(all="ignore"):
        out = cols @ w_mat + b
    np.maximum(out, 0.0, out=out)
    return out.reshape(n, ho, wo, c_out).transpose(0, 3, 1, 2)


class EnemyCardCNN:
    """Fast pure-NumPy 4-layer CNN for level-agnostic enemy card classification (~1 ms/frame)."""

    DEFAULT_PATH = os.path.join(HERE, "templates", "enemy_card_cnn.npz")

    def __init__(self, path: Optional[str] = None):
        self.path = path or self.DEFAULT_PATH
        self.classes: Tuple[str, ...] = ()
        self._layers: List[Tuple[np.ndarray, np.ndarray]] = []
        self._fc1: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._fc2: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if os.path.exists(self.path):
            self.load(self.path)

    def load(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.classes = tuple(str(x) for x in d["classes"])
        self._layers = [(d[f"c{i}_w"].astype(np.float32), d[f"c{i}_b"].astype(np.float32)) for i in (1, 2, 3, 4)]
        self._fc1 = (d["fc1_w"].astype(np.float32), d["fc1_b"].astype(np.float32))
        self._fc2 = (d["fc2_w"].astype(np.float32), d["fc2_b"].astype(np.float32))

    @property
    def ready(self) -> bool:
        return len(self.classes) > 0

    def predict_batch(self, crops_bgr64: List[np.ndarray]) -> np.ndarray:
        """Return (N, num_classes) float32 logits for a batch of 64x64 BGR enemy unit crops."""
        if not self.ready or not crops_bgr64:
            return np.zeros((0, len(self.classes)), dtype=np.float32)
        xs = []
        for im in crops_bgr64:
            m = _mask_badge_digits(im)
            sub = cv2.resize(m[4:60, 4:60], (48, 48), interpolation=cv2.INTER_AREA)
            rgb = sub[..., ::-1].astype(np.float32) / 127.5 - 1.0
            xs.append(rgb.transpose(2, 0, 1))
        x = np.stack(xs, axis=0).astype(np.float32)
        for w, b in self._layers:
            x = _conv3x3_s2_relu(x, w, b)
        x = x.mean(axis=(2, 3))
        with np.errstate(all="ignore"):
            x = np.maximum(0.0, x @ self._fc1[0].T + self._fc1[1])
            logits = x @ self._fc2[0].T + self._fc2[1]
        return logits.astype(np.float32)


# ---------------------------------------------------------------------------
# Priority 3 & 4: Multi-Frame Tracker + Kinematic/Visual Class Classifier
# ---------------------------------------------------------------------------

@dataclass
class _Track:
    track_id: int
    owner: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    hp_frac: float = 1.0
    confidence: float = 1.0
    source: str = "badge"
    bbox_px: Tuple[int, int, int, int] = (0, 0, 0, 0)
    age: int = 1
    hits: int = 1
    missed: int = 0
    last_t: float = 0.0
    last_seen_t: float = 0.0        # timestamp of last REAL (non-predicted) match
    first_t: float = 0.0
    start_x: float = 0.0
    start_y: float = 0.0
    ever_badged: bool = False       # True if ever matched by a real badge or clock
    last_badge_t: float = -1e9      # timestamp of the last badge / clock match
    from_play: bool = False         # ally track born where one of our plays landed
    bar_lens: deque = field(default_factory=lambda: deque(maxlen=12))
    seen_bar_count: int = 0
    clock_frames: int = 0
    air_score: float = 0.0
    air_hits: int = 0
    bldg_score: float = 0.0
    tank_score: float = 0.0
    off_bridge_river_frames: int = 0
    crossed_off_bridge: bool = False
    hp_samples: deque = field(default_factory=lambda: deque(maxlen=16))
    pos_samples: deque = field(default_factory=lambda: deque(maxlen=16))
    area_ema: float = 0.0
    card_votes: Dict[str, float] = field(default_factory=dict)
    card_logits: Optional[np.ndarray] = None
    card_logit_n: float = 0.0
    cnn_classes: Tuple[str, ...] = ()

    @property
    def med_bar_len(self) -> float:
        return float(np.median(self.bar_lens)) if self.bar_lens else 0.0

    def update_from_det(self, det: _RawDet, t: float, cnn_classes: Tuple[str, ...] = ()):
        dt = max(0.04, t - self.last_seen_t) if self.last_seen_t > 0 else 0.25
        # Cap velocity extrapolation across long dormant gaps so re-ID snaps cleanly without overshoot
        extrap_dt = min(dt, 0.55)
        pred_x = self.x + self.vx * extrap_dt
        pred_y = self.y + self.vy * extrap_dt
        # When waking from a dormant gap, trust direct measurement strongly
        if self.missed > 1:
            alpha = 0.88
            beta = 0.25
        else:
            alpha = 0.72 if det.source in ("badge", "clock") else 0.58
            beta = 0.35
        rx = det.ex - pred_x
        ry = det.ey - pred_y
        self.x = float(np.clip(pred_x + alpha * rx, 0.0, L.ARENA_W))
        self.y = float(np.clip(pred_y + alpha * ry, 0.0, L.ARENA_H))
        inst_vx = (det.ex - self.x) / max(dt, 0.15) if self.missed > 1 else rx / dt
        inst_vy = (det.ey - self.y) / max(dt, 0.15) if self.missed > 1 else ry / dt
        self.vx = float(np.clip(self.vx + beta * (inst_vx - self.vx), -6.5, 6.5))
        self.vy = float(np.clip(self.vy + beta * (inst_vy - self.vy), -6.5, 6.5))

        if det.has_bar:
            self.seen_bar_count += 1
            self.bar_lens.append(det.bar_len)
            if self.seen_bar_count == 1:
                self.hp_frac = det.hp_frac
            else:
                if det.hp_frac > self.hp_frac + 0.14:
                    self.hp_frac = 0.85 * self.hp_frac + 0.15 * det.hp_frac
                else:
                    self.hp_frac = 0.65 * self.hp_frac + 0.35 * det.hp_frac
        elif self.seen_bar_count == 0:
            self.hp_frac = 1.0

        self.confidence = max(det.confidence, 0.75 * self.confidence + 0.25 * det.confidence)
        self.source = det.source
        if det.source in ("badge", "clock"):
            self.ever_badged = True
            self.last_badge_t = t
        self.bbox_px = det.bbox_px
        self.age += 1
        self.hits += 1
        self.missed = 0
        self.last_t = t
        self.last_seen_t = t
        if det.source == "clock":
            self.clock_frames += 1

        if det.sprite_area > 0:
            self.area_ema = det.sprite_area if self.area_ema <= 0 else (0.7 * self.area_ema + 0.3 * det.sprite_area)

        self.hp_samples.append((t, self.hp_frac))
        self.pos_samples.append((t, self.x, self.y))

        self.air_score = 0.72 * self.air_score + 0.28 * det.air_cue
        if det.air_cue >= 0.45:
            self.air_hits += 1
        self.bldg_score = 0.75 * self.bldg_score + 0.25 * det.bldg_cue
        self.tank_score = 0.75 * self.tank_score + 0.25 * det.tank_cue

        # Only count as flying over the river if deep in open water (not standing on riverbanks
        # or crossing wide on a bridge) across >= 2 real frames (or 1 frame with air_cue).
        if 15.35 <= self.y <= 16.65 and det.source != "predicted":
            near_bridge = any(abs(self.x - bx) <= 2.15 for bx in BRIDGE_X)
            if not near_bridge:
                self.off_bridge_river_frames += 1
                if self.off_bridge_river_frames >= 2 or det.air_cue >= 0.35:
                    self.crossed_off_bridge = True

        if det.card_hint and det.card_sim > 0:
            self.card_votes[det.card_hint] = self.card_votes.get(det.card_hint, 0.0) + det.card_sim
        if det.card_logits is not None and det.source != "clock":
            if self.card_logits is None:
                self.card_logits = det.card_logits.copy()
                self.card_logit_n = 1.0
            else:
                # Capped EMA (effective window ~6 frames): smooths single-frame occlusions
                # while adapting promptly if a track ever transitions out of a dense melee.
                self.card_logit_n = min(self.card_logit_n + 1.0, 6.0)
                a_lg = 1.0 / self.card_logit_n
                self.card_logits = (1.0 - a_lg) * self.card_logits + a_lg * det.card_logits
            if cnn_classes and not self.cnn_classes:
                self.cnn_classes = cnn_classes

    def best_card_with_prob(self, allowed_units: Optional[set] = None) -> Tuple[Optional[str], float]:
        """Return (best_card_name, confidence_prob) using CNN temporal fusion + kinematic priors."""
        disp = math.hypot(self.x - self.start_x, self.y - self.start_y)
        speed = math.hypot(self.vx, self.vy)
        moving = (disp > 0.85 or speed > 0.60)

        if self.card_logits is not None and self.card_logit_n > 0 and self.cnn_classes:
            lg = self.card_logits.copy()
            mbl = self.med_bar_len
            is_bldg_bar = (mbl >= 35.0 and speed < 0.55 and disp < 1.0)
            is_tank_bar = (30.0 <= mbl <= 34.8 and (disp >= 0.35 or self.tank_score >= 0.4))
            is_air_kin = (self.crossed_off_bridge or self.air_hits >= 2)
            for idx, cname in enumerate(self.cnn_classes):
                c_cls = CARD_TO_CLASS.get(cname, "ground")
                if moving and c_cls == "building":
                    lg[idx] -= 10.0
                elif is_bldg_bar and c_cls != "building":
                    lg[idx] -= 8.0
                if is_tank_bar:
                    if c_cls == "targets_buildings":
                        lg[idx] += 1.8
                    elif cname in ("skeletons", "goblins", "spear_goblins", "archers", "minions"):
                        lg[idx] -= 3.0
                if is_air_kin and c_cls == "air":
                    lg[idx] += 2.2
                if allowed_units is not None and cname not in allowed_units:
                    lg[idx] -= 2.5
            lg -= float(lg.max())
            exps = np.exp(lg)
            probs = exps / (float(exps.sum()) + 1e-8)
            best_i = int(np.argmax(probs))
            best_p = float(probs[best_i])
            min_p = 0.52 if self.card_logit_n < 2.0 else 0.38
            if best_p >= min_p:
                return self.cnn_classes[best_i], best_p
            return None, best_p

        if not self.card_votes:
            return None, 0.0
        cands = [(c, s) for c, s in self.card_votes.items()
                 if not (moving and CARD_TO_CLASS.get(c) == "building")]
        if not cands:
            return None, 0.0
        card, score = max(cands, key=lambda kv: kv[1])
        if score >= 0.88:
            return card, min(1.0, score / 2.0)
        return None, 0.0

    def best_card(self, allowed_units: Optional[set] = None) -> Optional[str]:
        card, _ = self.best_card_with_prob(allowed_units=allowed_units)
        return card

    def classify(self, allowed_units: Optional[set] = None) -> str:
        """Classify into 'air' | 'ground' | 'targets_buildings' | 'building'."""
        elapsed = self.last_t - self.first_t
        disp = math.hypot(self.x - self.start_x, self.y - self.start_y)
        speed = math.hypot(self.vx, self.vy)

        recent_disp = disp
        recent_dt = elapsed
        if len(self.pos_samples) >= 3:
            t0, x0, y0 = self.pos_samples[0]
            recent_dt = self.last_t - t0
            recent_disp = math.hypot(self.x - x0, self.y - y0)

        hp_drop = 0.0
        if len(self.hp_samples) >= 3:
            hp_drop = self.hp_samples[0][1] - self.hp_samples[-1][1]

        # 0. CNN card identification directly determines exact class
        #    (fixes air vs ground for Mega Minion / Minions even over crowds or bridges,
        #    Giant targets_buildings even at 100% HP, and prevents impossible card/class pairs).
        cnn_card, _ = self.best_card_with_prob(allowed_units=allowed_units)
        if self.card_logits is not None and cnn_card and cnn_card in CARD_TO_CLASS:
            c_cls = CARD_TO_CLASS[cnn_card]
            if not (c_cls == "building" and (disp > 0.85 or speed > 0.60)):
                return c_cls

        # 1. BUILDING: wide median bar (>= 35 px) AND stationary, OR stationary decaying bar
        mbl = self.med_bar_len
        non_clock_hits = self.hits - self.clock_frames
        if mbl >= 35.0 and speed < 0.60 and (recent_dt < 0.8 or recent_disp < 1.1):
            return "building"
        if (
            self.seen_bar_count >= 3
            and non_clock_hits >= 3
            and recent_dt >= 1.0
            and recent_disp < 0.42
            and speed < 0.40
            and (hp_drop > 0.015 or mbl >= 25.0)
        ):
            near_opp_tower = any(
                math.hypot(self.x - TOWERS[k][0], self.y - TOWERS[k][1]) < 3.6
                for k in (TOWER_ORDER[3:] if self.owner == "ally" else TOWER_ORDER[:3])
            )
            if not near_opp_tower:
                return "building"
        if self.bldg_score >= 0.72 and speed < 0.45 and recent_disp < 0.55:
            return "building"

        # 2. AIR (require multi-frame detached shadow or verified off-bridge river flight)
        if self.crossed_off_bridge or (self.air_score >= 0.48 and self.air_hits >= 2) or (
            self.ever_badged and self.hits == 1 and self.air_score >= 0.65
        ):
            return "air"

        # 3. TARGETS_BUILDINGS
        if 30.0 <= mbl <= 34.5 and (recent_disp >= 0.35 or self.tank_score >= 0.4):
            return "targets_buildings"
        if self.tank_score >= 0.55:
            return "targets_buildings"

        # 4. Card prototype refinement (only if consistent with kinematics: never building on a moving unit!)
        if cnn_card and cnn_card in CARD_TO_CLASS and self.card_votes.get(cnn_card, 0.0) >= 1.75:
            c_cls = CARD_TO_CLASS[cnn_card]
            if c_cls != "building":
                return c_cls

        return "ground"


class UnitTracker:
    """Time-aware Hungarian tracker with dormant re-ID buffer to prevent track fragmentation.

    - Emits predicted (coasting) positions for at most `emit_missed_sec` (~0.45 s) after a
      detection drops out so dead units vanish promptly.
    - Retains confirmed badge/building tracks silently in a dormant buffer up to
      `reid_missed_sec` (~1.05 s, or 1.45 s for buildings) so brief spell explosions,
      hit-flashes, or swarm overlaps resume the exact same track ID instead of fragmenting.
    - Prunes stationary unbadged foreground-only ally artifacts (real ally buildings ALWAYS
      show a blue badge+HP bar!).
    """

    def __init__(
        self,
        emit_missed_sec: float = 0.45,
        reid_missed_sec: float = 1.05,
        bldg_reid_sec: float = 1.45,
        max_match_dist: float = 3.0,
    ):
        self.emit_missed_sec = emit_missed_sec
        self.reid_missed_sec = reid_missed_sec
        self.bldg_reid_sec = bldg_reid_sec
        self.max_match_dist = max_match_dist
        self._next_id = 1
        self.tracks: List[_Track] = []
        self.ally_plays: List[Tuple[float, float, float]] = []
        self._play_budget: dict = {}     # play -> units it can still give to new tracks
        self._lost_legit: dict = {}      # track id -> our dropped track, for revival

    def reset(self):
        self._next_id = 1
        self.tracks.clear()
        self._play_budget = {}
        self._lost_legit = {}

    # Foreground blobs (no level badge) are taken as ally troops, because only undamaged
    # allies show no badge. But an enemy's red badge also disappears under spell effects, a
    # spinning Valkyrie or overlapping sprites, and its body then shows up as a "new ally"
    # right where it was: Training Camp, 2026-11-28, five Barbarians turned into allies
    # in front of our tower and the policy waited instead of defending.
    HIDDEN_ENEMY_GATE = 1.0        # tiles, plus HIDDEN_ENEMY_SPEED x seconds since last seen
    HIDDEN_ENEMY_SPEED = 1.6       # tiles / s (Barbarians, Knights, Mini PEKKA ~1.5)
    HIDDEN_ENEMY_SEC = 1.05        # same as the dormant re-ID window
    HIDDEN_ENEMY_MAX_SEC = 4.0     # a hidden enemy lives on foreground blobs at most this long
                                   # after its last badge (long fights under a Valkyrie spin)
    PLAY_WINDOW = 3.5              # s: our troops appear this soon after a play (AllyCards)
    PLAY_RADIUS = 2.5              # tiles around the played cell
    LEGIT_REBIRTH_SEC = 3.0        # a lost troop of ours can be picked up again this long
    REVIVE_GATE = 0.8              # tiles, plus REVIVE_SPEED x seconds lost
    FRESH_PLAY_RADIUS = 2.2        # tiles: a blob this close to a landing play is the new troop
    FRESH_PLAY_AGE = (0.4, 2.6)    # s after the play (deploy takes ~1 s)
    REVIVE_SPEED = 1.5

    def _reclaim_hidden_enemies(self, dets: List[_RawDet], t: float) -> int:
        """Give foreground "ally" detections back to a badged enemy that just lost its badge.

        An enemy track counts as hidden when it was badged, was seen within HIDDEN_ENEMY_SEC
        and has no enemy detection near its predicted position in this frame. A foreground
        detection within reach of a hidden enemy becomes an enemy detection, unless one of
        our badged units is closer (then it can be our own troop, e.g. Skeletons dropped on
        the attackers). Returns how many detections were reassigned."""
        enemy_now = [(d.ex, d.ey) for d in dets if d.owner == "enemy"]
        hidden = []
        for tr in self.tracks:
            if tr.owner != "enemy" or not tr.ever_badged:
                continue
            gap = t - tr.last_seen_t
            if gap > self.HIDDEN_ENEMY_SEC or t - tr.last_badge_t > self.HIDDEN_ENEMY_MAX_SEC:
                continue
            dt = min(0.6, max(0.0, gap))
            px, py = tr.x + tr.vx * dt * 0.5, tr.y + tr.vy * dt * 0.5
            if any(math.hypot(px - x, py - y) < 1.0 for x, y in enemy_now):
                continue        # its badge is visible this frame
            hidden.append((px, py, self.HIDDEN_ENEMY_GATE + self.HIDDEN_ENEMY_SPEED * gap))
        if not hidden:
            return 0
        # Known allies: badged ones, and badge-less troops born from one of our plays (so a
        # dead enemy's track cannot ride on our own undamaged troop standing where it died).
        allies = [(tr.x, tr.y) for tr in self.tracks if tr.owner == "ally"
                  and (tr.ever_badged or tr.from_play) and t - tr.last_seen_t <= 0.5]
        allies += [(d.ex, d.ey) for d in dets if d.owner == "ally" and d.source != "foreground"]
        n = 0
        for d in dets:
            if d.source != "foreground" or d.owner != "ally":
                continue
            if self._near_play(d.ex, d.ey, t):
                continue        # our own fresh troop, dropped on the attackers
            de = min((math.hypot(d.ex - x, d.ey - y) - g for x, y, g in hidden), default=1e9)
            if de > 0.0:
                continue        # out of reach of every hidden enemy
            da = min((math.hypot(d.ex - x, d.ey - y) for x, y in allies), default=1e9)
            de_raw = min(math.hypot(d.ex - x, d.ey - y) for x, y, _ in hidden)
            if da < de_raw:
                continue
            d.owner = "enemy"
            d.card_hint, d.card_sim = None, 0.0     # ally prototypes; not for an enemy
            n += 1
        return n

    def _near_play(self, x: float, y: float, t: float) -> bool:
        return any(0.0 <= t - p[0] <= self.PLAY_WINDOW and math.hypot(x - p[1], y - p[2]) <= self.PLAY_RADIUS
                   for p in self.ally_plays)

    def _fresh_play_time(self, x: float, y: float, t: float):
        """Time of a play landing right here (with units left to give), else None."""
        for p in self.ally_plays:
            key = (round(p[0], 3), round(p[1], 2), round(p[2], 2))
            left = self._play_budget.get(key, int(p[3]) if len(p) > 3 else 1)
            age = t - p[0]
            if (left > 0 and self.FRESH_PLAY_AGE[0] <= age <= self.FRESH_PLAY_AGE[1]
                    and math.hypot(x - p[1], y - p[2]) <= self.FRESH_PLAY_RADIUS):
                return p[0]
        return None

    def _play_with_budget(self, x: float, y: float, t: float):
        """Closest recent play in reach that still has units to give: (key, distance)."""
        best, bd = None, 1e9
        for p in self.ally_plays:
            key = (round(p[0], 3), round(p[1], 2), round(p[2], 2))
            if key not in self._play_budget:
                self._play_budget[key] = int(p[3]) if len(p) > 3 else 1
            dist = math.hypot(x - p[1], y - p[2])
            if (self._play_budget[key] > 0 and 0.0 <= t - p[0] <= self.PLAY_WINDOW
                    and dist <= self.PLAY_RADIUS and dist < bd):
                best, bd = key, dist
        return best, bd

    def update(
        self,
        dets: List[_RawDet],
        t: float,
        cnn_classes: Tuple[str, ...] = (),
        enemy_allowed_units: Optional[set] = None,
        ally_plays: Optional[List[Tuple[float, float, float]]] = None,
    ) -> List[UnitDetection]:
        """ally_plays: (time, ego x, ego y[, units]) of our recent plays, same clock as t."""
        self.ally_plays = list(ally_plays or [])
        live = {(round(p[0], 3), round(p[1], 2), round(p[2], 2)) for p in self.ally_plays}
        self._play_budget = {k: v for k, v in self._play_budget.items() if k in live}
        matched_t = set()
        matched_d = set()
        self.reassigned = self._reclaim_hidden_enemies(dets, t)

        # A badge-less blob right on one of our plays while its card is landing is that new
        # troop: keep older ally tracks from jumping onto it (a Valkyrie dropped among our
        # Minions was taken by a Minion track, so the policy saw an air unit instead).
        fresh_play_t = {}
        for di, d in enumerate(dets):
            if d.owner == "ally" and d.source == "foreground":
                pt = self._fresh_play_time(d.ex, d.ey, t)
                if pt is not None:
                    fresh_play_t[di] = pt

        for owner in ("ally", "enemy"):
            t_idx = [i for i, tr in enumerate(self.tracks) if tr.owner == owner]
            d_idx = [i for i, d in enumerate(dets) if d.owner == owner]
            if not t_idx or not d_idx:
                continue

            cost = np.full((len(t_idx), len(d_idx)), 1e3, dtype=np.float32)
            for ri, ti in enumerate(t_idx):
                tr = self.tracks[ti]
                dt_miss = max(0.0, t - tr.last_seen_t)
                dt_step = max(0.04, min(0.60, t - tr.last_t)) if tr.last_t > 0 else 0.25
                # Stationary buildings shouldn't drift during occlusion; moving troops extrapolate gently
                is_bldg = (tr.med_bar_len >= 34.0 or tr.bldg_score >= 0.7)
                if is_bldg:
                    px, py = tr.x, tr.y
                else:
                    damp = 0.45 if tr.missed > 0 else 1.0
                    px = tr.x + tr.vx * dt_step * damp
                    py = tr.y + tr.vy * dt_step * damp

                for ci, di in enumerate(d_idx):
                    d = dets[di]
                    dist_pred = math.hypot(d.ex - px, d.ey - py)
                    # Also check distance to last real seen position (handles units stopping/turning in melee!)
                    dist_raw = math.hypot(d.ex - tr.x, d.ey - tr.y)
                    dist = min(dist_pred, dist_raw + 0.25)

                    if is_bldg and d.bldg_cue >= 0.5:
                        gate = 1.6
                    else:
                        gate = self.max_match_dist + min(1.4, 1.0 * dt_miss)
                    if dist <= gate:
                        # Prefer active tracks slightly over dormant tracks at equal distance
                        dorm_pen = 0.20 * min(dt_miss, 1.5)
                        # Mild HP consistency penalty (ignore big HP drops after spells/bursts)
                        hp_pen = 0.25 * max(0.0, d.hp_frac - tr.hp_frac) if (d.has_bar and tr.seen_bar_count > 0) else 0.0
                        # CNN appearance consistency penalty (prevents crossing units like Mega Minion
                        # flying over Barbarians from swapping track IDs!)
                        app_pen = 0.0
                        if tr.card_logits is not None and d.card_logits is not None:
                            tn = float(np.linalg.norm(tr.card_logits))
                            dn = float(np.linalg.norm(d.card_logits))
                            if tn > 1e-3 and dn > 1e-3:
                                cos = float(np.dot(tr.card_logits, d.card_logits) / (tn * dn))
                                if cos < 0.25:
                                    app_pen = 1.6 * (0.25 - cos)
                        if di in fresh_play_t and tr.first_t < fresh_play_t[di] - 0.3 and dist_raw > 0.8:
                            continue    # older track jumping onto a landing troop: not a match
                        cost[ri, ci] = dist + dorm_pen + hp_pen + app_pen

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 100.0:
                    ti, di = t_idx[r], d_idx[c]
                    self.tracks[ti].update_from_det(dets[di], t, cnn_classes=cnn_classes)
                    matched_t.add(ti)
                    matched_d.add(di)

        alive_tracks: List[_Track] = []
        for i, tr in enumerate(self.tracks):
            if i in matched_t:
                alive_tracks.append(tr)
            else:
                tr.missed += 1
                miss_sec = max(0.0, t - tr.last_seen_t)
                is_bldg = (tr.med_bar_len >= 34.0 or tr.bldg_score >= 0.7)
                if tr.hits <= 1:
                    # Never coast 1-frame glitches into 3-frame ghost tracks!
                    max_sec = 0.0
                elif not tr.ever_badged:
                    # Confirmed unbadged ally tracks (>=3 hits) get a silent dormant re-ID
                    # window (0.85 s) to stitch across bridges/popups/tint toggles without
                    # emitting past 0.28 s!
                    max_sec = 0.85 if tr.hits >= 3 else 0.28
                elif tr.hits == 2:
                    max_sec = self.emit_missed_sec
                elif is_bldg:
                    max_sec = self.bldg_reid_sec
                else:
                    max_sec = self.reid_missed_sec

                if miss_sec <= max_sec + 1e-4:
                    dt = max(0.04, min(0.45, t - tr.last_t)) if tr.last_t > 0 else 0.20
                    emit_lim = self.emit_missed_sec if tr.ever_badged else 0.28
                    if not is_bldg and miss_sec <= emit_lim:
                        tr.x = float(np.clip(tr.x + tr.vx * dt * 0.55, 0.0, L.ARENA_W))
                        tr.y = float(np.clip(tr.y + tr.vy * dt * 0.55, 0.0, L.ARENA_H))
                    tr.last_t = t
                    tr.source = "predicted"
                    tr.confidence *= 0.80
                    alive_tracks.append(tr)
                elif tr.owner == "ally" and (tr.ever_badged or tr.from_play):
                    self._lost_legit[tr.track_id] = tr      # one of ours, may be picked up again

        # With our plays known (live play), a badge-less ally can only be born where we played
        # (at most as many as the card has units) or be one of our troops that was lost and
        # shows up again (it gets its old track back). Our deck spawns nothing else, so any
        # other new "ally" is a hidden enemy (near a recent enemy) or noise (dropped).
        self._lost_legit = {k: tr for k, tr in self._lost_legit.items()
                            if t - tr.last_seen_t <= self.LEGIT_REBIRTH_SEC}
        lost_ours = [tr for tr in alive_tracks if tr.owner == "ally" and tr.missed > 0
                     and (tr.ever_badged or tr.from_play)] + list(self._lost_legit.values())
        recent_enemies = [(tr.x, tr.y, t - tr.last_seen_t) for tr in self.tracks
                          if tr.owner == "enemy" and t - tr.last_seen_t <= self.HIDDEN_ENEMY_MAX_SEC]
        self.orphans_to_enemy = self.orphans_dropped = self.revived = 0
        for i, d in enumerate(dets):
            if i in matched_d:
                continue
            born_from_play = False
            if d.owner == "ally" and d.source == "foreground" and ally_plays is not None:
                key_play, d_play = self._play_with_budget(d.ex, d.ey, t)
                best, d_lost = None, 1e9
                for tr in lost_ours:
                    gap = t - tr.last_seen_t
                    dist = math.hypot(d.ex - tr.x, d.ey - tr.y)
                    if dist <= self.REVIVE_GATE + self.REVIVE_SPEED * gap and dist < d_lost:
                        best, d_lost = tr, dist
                if best is not None and d_lost <= d_play:
                    best.update_from_det(d, t, cnn_classes=cnn_classes)
                    lost_ours.remove(best)
                    if best.track_id in self._lost_legit:
                        del self._lost_legit[best.track_id]
                        alive_tracks.append(best)
                    self.revived += 1
                    continue
                if key_play is not None:
                    self._play_budget[key_play] -= 1
                    born_from_play = True
                elif any(math.hypot(d.ex - x, d.ey - y) <= self.HIDDEN_ENEMY_GATE + self.HIDDEN_ENEMY_SPEED * g
                         for x, y, g in recent_enemies):
                    d.owner = "enemy"
                    d.card_hint, d.card_sim = None, 0.0
                    self.orphans_to_enemy += 1
                else:
                    self.orphans_dropped += 1
                    continue
            tr = _Track(
                track_id=self._next_id,
                owner=d.owner,
                x=d.ex,
                y=d.ey,
                hp_frac=d.hp_frac,
                confidence=d.confidence,
                source=d.source,
                bbox_px=d.bbox_px,
                last_t=t,
                last_seen_t=t,
                first_t=t,
                start_x=d.ex,
                start_y=d.ey,
                ever_badged=(d.source in ("badge", "clock")),
                last_badge_t=t if d.source in ("badge", "clock") else -1e9,
                from_play=(d.owner == "ally" and (born_from_play or self._near_play(d.ex, d.ey, t))),
                seen_bar_count=1 if d.has_bar else 0,
                clock_frames=1 if d.source == "clock" else 0,
                air_score=d.air_cue,
                air_hits=1 if d.air_cue >= 0.45 else 0,
                bldg_score=d.bldg_cue,
                tank_score=d.tank_cue,
                area_ema=d.sprite_area,
            )
            if d.has_bar:
                tr.bar_lens.append(d.bar_len)
            tr.hp_samples.append((t, d.hp_frac))
            tr.pos_samples.append((t, d.ex, d.ey))
            if d.card_hint and d.card_sim > 0:
                tr.card_votes[d.card_hint] = d.card_sim
            if d.card_logits is not None and d.source != "clock":
                tr.card_logits = d.card_logits.copy()
                tr.card_logit_n = 1.0
                tr.cnn_classes = cnn_classes
            self._next_id += 1
            alive_tracks.append(tr)

        # Collect active enemy positions for foreground stationary-artifact pruning
        enemy_pts = [(tr.x, tr.y) for tr in alive_tracks if tr.owner == "enemy" and tr.missed == 0]
        opp_towers = [(TOWERS[k][0], TOWERS[k][1]) for k in TOWER_ORDER[3:]]

        # Prune stationary unbadged foreground-only ally artifacts (real ally buildings ALWAYS have blue bars!)
        cleaned_tracks: List[_Track] = []
        for tr in alive_tracks:
            if not tr.ever_badged and tr.owner == "ally" and not tr.from_play:
                # (troops born from one of our plays are ours by construction, even standing still)
                age_sec = t - tr.first_t
                disp = math.hypot(tr.x - tr.start_x, tr.y - tr.start_y)
                if age_sec >= 1.1 and disp < 0.38:
                    near_target = any(math.hypot(tr.x - ex, tr.y - ey) < 5.2 for ex, ey in enemy_pts + opp_towers)
                    if not near_target:
                        continue  # background/tower-skin/bridge artifact -> drop track!
            cleaned_tracks.append(tr)

        self.tracks = cleaned_tracks

        out: List[UnitDetection] = []
        for tr in self.tracks:
            # Never emit dormant re-ID tracks (unbadged foreground coasts at most 0.28 s)
            emit_lim = self.emit_missed_sec if tr.ever_badged else 0.28
            if tr.missed > 0 and (t - tr.last_seen_t) > emit_lim + 1e-4:
                continue
            if not tr.ever_badged and tr.hits == 1 and tr.confidence < 0.78:
                continue
            allowed = enemy_allowed_units if tr.owner == "enemy" else None
            uclass = tr.classify(allowed_units=allowed)
            out.append(UnitDetection(
                id=tr.track_id,
                owner=tr.owner,
                x=tr.x,
                y=tr.y,
                hp_frac=tr.hp_frac,
                unit_class=uclass,
                card=tr.best_card(allowed_units=allowed),
                vx=tr.vx,
                vy=tr.vy,
                confidence=tr.confidence,
                source=tr.source,
                bbox_px=tr.bbox_px,
            ))
        return out


# ---------------------------------------------------------------------------
# Main Unified Detector Class
# ---------------------------------------------------------------------------

class UnitDetector:
    """End-to-end Clash Royale unit + spell detector and tracker."""

    def __init__(
        self,
        calib: Optional[dict] = None,
        init_bg: Optional[np.ndarray] = None,
        prototype_path: Optional[str] = None,
        cnn_path: Optional[str] = None,
        detect_undamaged_allies: bool = True,
    ):
        self.calib = calib if calib is not None else L.load_calib()
        self.detect_undamaged_allies = detect_undamaged_allies
        self.badge_excl, self.fg_tower, self.arena_mask, self.river_nb = _build_static_exclusions(self.calib)
        self.bg_model = ArenaBackground(self.calib, init_bg_bgr=init_bg)
        self.tracker = UnitTracker()
        self.spell_det = SpellDetector(self.calib)
        self.card_clf = CardClassifier(prototype_path)
        self.enemy_cnn = EnemyCardCNN(cnn_path)
        self._enemy_allowed_units: Optional[set] = None
        self._frame_count = 0
        self._last_t = 0.0
        self._toast_y: Optional[Tuple[int, int]] = None
        self._toast_t: float = -10.0

    def set_opponent_deck(self, deck_cards: Optional[List[str]]):
        """Optionally supply the opponent's known 8-card deck as a soft classification prior."""
        if deck_cards and len(deck_cards) >= 8:
            self._enemy_allowed_units = set(expand_deck_units(list(deck_cards)))
        else:
            self._enemy_allowed_units = None

    def reset(self, keep_bg: bool = True):
        self.tracker.reset()
        self.spell_det.reset()
        if not keep_bg:
            self.bg_model = ArenaBackground(self.calib)
        self._enemy_allowed_units = None
        self._frame_count = 0
        self._last_t = 0.0
        self._toast_y = None
        self._toast_t = -10.0

    def _normalize(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] == NORM_H and frame.shape[1] == NORM_W:
            return frame
        return cv2.resize(frame, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)

    def _detect_foreground_allies(
        self,
        bgr_roi: np.ndarray,
        hsv_roi: np.ndarray,
        diff_mag: np.ndarray,
        shadow_mask: np.ndarray,
        ui_mask: np.ndarray,
        claimed_mask: np.ndarray,
        spells: List[SpellDetection],
        tinted: bool,
    ) -> List[_RawDet]:
        """Segment undamaged ally troops (which have NO blue badge) from arena foreground."""
        h, w = bgr_roi.shape[:2]
        H, S, V = hsv_roi[..., 0], hsv_roi[..., 1], hsv_roi[..., 2]

        fg = (diff_mag > 38.0) & (~shadow_mask) & self.arena_mask & (~self.fg_tower) & (~ui_mask)
        x_l = max(20, int(self.calib["arena_left"] * NORM_W) + 6)
        x_r = min(NORM_W - 20, int(self.calib["arena_right"] * NORM_W) - 6)
        y_t = max(0, int(self.calib["arena_top"] * NORM_H) - ROI_Y0 + 2)
        y_b = min(h, int(self.calib["arena_bottom"] * NORM_H) - ROI_Y0 - 6)
        fg[:y_t, :] = False
        fg[y_b:, :] = False
        fg[:, :x_l] = False
        fg[:, x_r:] = False

        # Mask out active spell regions
        for sp in spells:
            spx, spy = L.ego_to_px(sp.x, sp.y, NORM_W, NORM_H, self.calib)
            rad = 92 if sp.spell == "arrows" else 65
            cv2.circle(fg.view(np.uint8), (int(spx), int(spy - ROI_Y0)), rad, 0, -1)

        # On tinted frames, mask the 4-px bright red territory border line at y_tint_roi
        y_tint_roi = self.bg_model.y_tint_roi
        if tinted:
            fg[max(0, y_tint_roi - 5):min(h, y_tint_roi + 6), :] = False

        # Suppress river shimmer / animated moat water ONLY off the bridges!
        fg &= ~(self.river_nb & (diff_mag < 78.0))
        fg_unclaimed = fg & (~claimed_mask)

        fg_clean = cv2.morphologyEx(fg_unclaimed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        n, labels, stats, cents = cv2.connectedComponentsWithStats(fg_clean)
        dets: List[_RawDet] = []

        floor_hsv = self.bg_model.floor_hsv

        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 82 or bw < 8 or bh < 10:
                continue
            if area > 4000 or bw > 105 or bh > 110:
                continue
            if tinted and y < y_tint_roi and (x < 24 or x + bw > 426 or y < 55 or (y + bh > y_tint_roi - 10 and bw > 42)):
                continue

            comp_mask = (labels[y:y + bh, x:x + bw] == i)
            sub_h = H[y:y + bh, x:x + bw][comp_mask]
            sub_s = S[y:y + bh, x:x + bw][comp_mask]
            sub_v = V[y:y + bh, x:x + bw][comp_mask]

            # ARENA-AGNOSTIC ANTI-GHOST CHECK:
            # Reject stale background ghosts that are actually empty arena floor (green grass,
            # bone-pit sand, stone, or orange-tinted enemy floor) or blue river water!
            if tinted and y < y_tint_roi:
                floor_like = ((sub_h >= 10) & (sub_h <= 28) & (sub_s >= 95) & (sub_s <= 215) & (sub_v >= 115) & (sub_v <= 210)).mean()
            elif floor_hsv is not None:
                fh, fs, fv = floor_hsv
                dh = np.minimum(np.abs(sub_h.astype(np.float32) - fh), 180.0 - np.abs(sub_h.astype(np.float32) - fh))
                floor_like = ((dh <= 12.0) & (np.abs(sub_s.astype(np.float32) - fs) <= 65.0) & (np.abs(sub_v.astype(np.float32) - fv) <= 55.0)).mean()
            else:
                floor_like = ((sub_h >= 29) & (sub_h <= 49) & (sub_s >= 90) & (sub_s <= 205) & (sub_v >= 115) & (sub_v <= 205)).mean()
            if floor_like > 0.54:
                continue

            # Reject animated river/water blobs AND stale wooden bridge-plank ghosts inside river band
            y_full_mid = y + 0.5 * bh + ROI_Y0
            if 385 <= y_full_mid <= 448:
                water_like = ((sub_h >= 94) & (sub_h <= 116) & (sub_s >= 115) & (sub_v >= 135)).mean()
                if water_like > 0.65 and bh < 22:
                    continue
                wood_like = ((sub_h >= 8) & (sub_h <= 25) & (sub_s >= 60) & (sub_s <= 195) & (sub_v >= 70) & (sub_v <= 195)).mean()
                wht_pop = ((sub_s <= 45) & (sub_v >= 200)).mean()
                # Pure scenery mix (grass/floor + brown bridge planks + river water) with no white/unit highlights
                if (wood_like + floor_like + water_like) > 0.72 and wood_like > 0.25 and wht_pop < 0.05:
                    continue

            sub_gray = bgr_roi[y:y + bh, x:x + bw, 1][comp_mask]
            if float(sub_gray.std()) < 17.0 and floor_like > 0.25:
                continue
            dirt_like = ((sub_h >= 12) & (sub_h <= 25) & (sub_s >= 70) & (sub_s <= 175) & (sub_v >= 140) & (sub_v <= 215)).mean()
            if dirt_like > 0.62 and float(sub_gray.std()) < 21.0:
                continue

            mean_diff = float(diff_mag[y:y + bh, x:x + bw][comp_mask].mean())
            if mean_diff < (60.0 if (tinted and y < y_tint_roi) else 48.0):
                continue

            # Split touching swarm sprites (e.g. 3 Skeletons / 3 Minions) via distance transform peaks
            # Keep solidity/peak separation strict so single bulky troops (Giant/Valkyrie/Musketeer)
            # do not randomly split and fragment their tracks across frames.
            sub_centers = []
            if area >= 280 and (bw >= 34 or bh >= 36):
                dist_t = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 5)
                dil = cv2.dilate(dist_t, np.ones((19, 19), np.uint8))
                pks = (dist_t == dil) & (dist_t >= 4.5)
                py_l, px_l = np.where(pks)
                if 2 <= len(px_l) <= 6:
                    hull = cv2.convexHull(np.argwhere(comp_mask)[:, ::-1])
                    hull_area = max(1.0, float(cv2.contourArea(hull)))
                    solidity = area / hull_area
                    if solidity < 0.68 or (bw / max(1, bh) > 1.85) or (bh / max(1, bw) > 1.95):
                        for pkx, pky in zip(px_l, py_l):
                            sub_centers.append((
                                x + float(pkx), y + float(pky), area / len(px_l),
                                (x + max(0, int(pkx - 10)), y + max(0, int(pky - 12)),
                                 x + min(bw, int(pkx + 10)), y + min(bh, int(pky + 12))),
                            ))

            if not sub_centers:
                sub_centers.append((float(cents[i][0]), float(cents[i][1]), float(area),
                                    (x, y, x + bw, y + bh)))

            invalid_sh = self.fg_tower | ui_mask
            for scx, scy, sarea, sbbox in sub_centers:
                sx0, sy0, sx1, sy1 = sbbox
                air_cue, sh_xy = _probe_air_shadow(
                    shadow_mask, fg_clean > 0, scx, sy1, claimed_mask, invalid_sh
                )
                if air_cue >= 0.45 and sh_xy is not None:
                    base_x, base_y_roi = sh_xy
                else:
                    base_x, base_y_roi = scx, float(sy1 - 2)

                base_y_full = base_y_roi + ROI_Y0
                ex, ey = L.px_to_ego(base_x, base_y_full, NORM_W, NORM_H, self.calib)
                if not (0.0 <= ex <= L.ARENA_W and 0.0 <= ey <= L.ARENA_H):
                    continue

                patch_h = H[sy0:sy1, sx0:sx1]
                patch_s = S[sy0:sy1, sx0:sx1]
                blue_accent = ((patch_h >= 96) & (patch_h <= 122) & (patch_s >= 90)).mean()
                conf = float(np.clip(0.56 + 0.005 * (mean_diff - 44.0) + 0.35 * blue_accent, 0.50, 0.92))
                if tinted and base_y_roi < y_tint_roi and mean_diff < 85.0:
                    conf *= 0.82

                tank_cue = 0.65 if (sarea >= 560 and (sy1 - sy0) >= 36 and (sx1 - sx0) >= 24 and air_cue < 0.3) else 0.0

                card_hint, card_sim = None, 0.0
                if self.card_clf.ready:
                    feat = unit_crop_feature(bgr_roi, scx, scy)
                    card_hint, card_sim = self.card_clf.predict(feat, "ally")

                dets.append(_RawDet(
                    owner="ally",
                    px=base_x, py=base_y_full,
                    ex=float(ex), ey=float(ey),
                    hp_frac=1.0,
                    has_bar=False,
                    bar_len=0,
                    source="foreground",
                    confidence=conf,
                    bbox_px=(sx0, sy0 + ROI_Y0, sx1, sy1 + ROI_Y0),
                    sprite_area=sarea,
                    air_cue=air_cue,
                    tank_cue=tank_cue,
                    card_hint=card_hint,
                    card_sim=card_sim,
                ))

        return dets

    def detect(self, frame: np.ndarray, t: Optional[float] = None,
               ally_plays: Optional[List[Tuple[float, float, float]]] = None) -> FrameResult:
        """Detect and track all units and active spells in a single BGR frame.

        ally_plays: (time, ego x, ego y) of our recent troop plays in the clock of t
        (play.py's AllyCards); lets the tracker tell our fresh troops from enemies whose
        badge is hidden."""
        t0 = time.perf_counter()
        self._frame_count += 1
        if t is None:
            t = self._last_t + 0.25 if self._frame_count > 1 else 0.0
        self._last_t = t

        bgr = self._normalize(frame)
        bgr_roi = bgr[ROI_Y0:ROI_Y1]
        hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)

        # Compute diff & cast shadow mask against current half-res background (~2.5 ms)
        diff_mag, shadow_mask, tinted = self.bg_model.diff(bgr_roi)

        # Transient HUD banners mask (with short memory so fading 'Not enough Elixir!' stays masked)
        prev_ty = self._toast_y if (t - self._toast_t <= 0.85) else None
        ui_mask, toast_band = _detect_ui_overlay_mask(hsv_roi, prev_toast_y=prev_ty)
        if toast_band is not None:
            self._toast_y = toast_band
            self._toast_t = t

        # Priority 1 & 2: Level badges + HP bars (run BEFORE spells so ally unit hit-flashes
        # can be excluded from Zap detection!).
        badges = detect_badges(hsv_roi, self.badge_excl, ui_mask, self.arena_mask)

        # Build ally-unit exclusion mask for Zap (prevents hit-flashing Giants/Mini PEKKAs
        # from firing false Zaps; real Zap R~55px spills far outside any single troop box).
        unit_flash_excl = np.zeros((ROI_H, NORM_W), dtype=bool)
        for b in badges:
            if b["owner"] != "ally":
                continue
            cx_a = b["bx"] + 0.5 * (BADGE_W + (b["bar_len"] if b["has_bar"] else 0))
            cv2.rectangle(
                unit_flash_excl.view(np.uint8),
                (max(0, int(cx_a - 36)), max(0, b["by"] - 8)),
                (min(NORM_W - 1, int(cx_a + 36)), min(ROI_H - 1, b["by"] + 74)),
                1, -1,
            )
        for tr in self.tracker.tracks:
            if tr.owner == "ally" and tr.missed <= 3 and tr.hits >= 2:
                x0, y0, x1, y1 = tr.bbox_px
                if x1 > x0 and y1 > y0:
                    cv2.rectangle(
                        unit_flash_excl.view(np.uint8),
                        (max(0, int(x0 - 30)), max(0, int(y0 - ROI_Y0 - 20))),
                        (min(NORM_W - 1, int(x1 + 30)), min(ROI_H - 1, int(y1 - ROI_Y0 + 30))),
                        1, -1,
                    )

        # Priority 5: Active spells
        spells = self.spell_det.detect(
            bgr_roi, hsv_roi, diff_mag, self.fg_tower, tinted, t, unit_excl=unit_flash_excl
        )

        # Deploy clocks
        clocks = detect_deploy_clocks(hsv_roi, self.badge_excl, self.arena_mask)

        fg_sprite = (diff_mag > 34.0) & (~shadow_mask) & self.arena_mask
        invalid_sh = self.fg_tower | ui_mask
        claimed_mask = np.zeros((ROI_H, NORM_W), dtype=bool)
        raw_dets: List[_RawDet] = []

        # First pass: mark all badge sprite footprints into a quick neighbor mask for shadow disambiguation
        other_mask = np.zeros((ROI_H, NORM_W), dtype=bool)
        for b in badges:
            cx_tmp = b["bx"] + 0.5 * (BADGE_W + (b["bar_len"] if b["has_bar"] else 0))
            cv2.rectangle(
                other_mask.view(np.uint8),
                (max(0, int(cx_tmp - 18)), max(0, b["by"])),
                (min(NORM_W - 1, int(cx_tmp + 18)), min(ROI_H - 1, b["by"] + 46)),
                1, -1,
            )

        for b in badges:
            bx, by = b["bx"], b["by"]
            owner = b["owner"]
            has_bar = b["has_bar"]
            bar_len = b["bar_len"]
            hp_frac = b["hp_frac"]

            cx = bx + 0.5 * (BADGE_W + bar_len) if has_bar else bx + 0.5 * BADGE_W

            win_x0 = max(0, int(cx - 24))
            win_x1 = min(NORM_W, int(cx + 24))
            win_y0 = min(ROI_H, by + BADGE_H)
            win_y1 = min(ROI_H, by + BADGE_H + 54)
            sp_patch = fg_sprite[win_y0:win_y1, win_x0:win_x1]
            sp_area = float(sp_patch.sum())

            if bar_len >= 35:
                dy_base = 46.0
                bldg_cue, tank_cue = 0.85, 0.0
            elif bar_len >= 30:
                dy_base = 44.0
                bldg_cue, tank_cue = 0.0, 0.72
            elif bar_len >= 23:
                dy_base = 34.0
                bldg_cue, tank_cue = 0.15, 0.0
            else:
                dy_base = 30.0
                bldg_cue, tank_cue = 0.0, 0.0

            sprite_bot_y = by + dy_base
            if bldg_cue < 0.5 and sp_area >= 60:
                # Require >= 3 fg px per row so a 1-px badge-edge artifact at r=0 never
                # breaks the contiguous walk across a floating air unit's badge-to-head gap!
                rows_fg = np.flatnonzero(sp_patch.sum(axis=1) >= 3)
                if len(rows_fg) > 0:
                    start_idx = 0
                    while start_idx + 1 < len(rows_fg) and rows_fg[start_idx] <= 3 and rows_fg[start_idx + 1] - rows_fg[start_idx] > 5 and rows_fg[start_idx + 1] <= 18:
                        start_idx += 1
                    bot_r = rows_fg[start_idx]
                    for r in rows_fg[start_idx + 1:]:
                        if r - bot_r <= 6:
                            bot_r = r
                        else:
                            break
                    if 12 <= bot_r <= 50:
                        sprite_bot_y = float(win_y0 + bot_r)
                        if not has_bar and sp_area >= 480 and bot_r >= 32:
                            tank_cue = max(tank_cue, 0.60)

            air_cue, sh_xy = (0.0, None)
            if bldg_cue < 0.5:
                # Build neighbor exclusion excluding THIS unit's own footprint
                air_cue, sh_xy = _probe_air_shadow(
                    shadow_mask, fg_sprite, cx, sprite_bot_y, None, invalid_sh
                )
                # Verify the found shadow doesn't belong to another badge sitting directly over it
                if sh_xy is not None:
                    for ob in badges:
                        if ob is b:
                            continue
                        ocx = ob["bx"] + 0.5 * (BADGE_W + (ob["bar_len"] if ob["has_bar"] else 0))
                        if abs(ocx - sh_xy[0]) < 24 and (ob["by"] <= sh_xy[1] <= ob["by"] + 58):
                            air_cue, sh_xy = 0.0, None
                            break

            if air_cue >= 0.45 and sh_xy is not None:
                base_x, base_y_roi = sh_xy
            else:
                base_x, base_y_roi = cx, sprite_bot_y

            base_y_full = base_y_roi + ROI_Y0
            ex, ey = L.px_to_ego(base_x, base_y_full, NORM_W, NORM_H, self.calib)
            ex = float(np.clip(ex, 0.0, L.ARENA_W))
            ey = float(np.clip(ey, 0.0, L.ARENA_H))

            rad_x = 28 if bar_len >= 30 else 22
            cv2.rectangle(
                claimed_mask.view(np.uint8),
                (max(0, int(cx - rad_x)), max(0, by - 4)),
                (min(NORM_W - 1, int(cx + rad_x)), min(ROI_H - 1, int(max(base_y_roi, sprite_bot_y) + 14))),
                1, -1,
            )

            card_hint, card_sim = None, 0.0
            if self.card_clf.ready:
                feat = unit_crop_feature(bgr_roi, cx, by + BADGE_H + 16)
                card_hint, card_sim = self.card_clf.predict(feat, owner)

            bbox = (
                int(max(0, cx - 16)),
                by + ROI_Y0,
                int(min(NORM_W, cx + 16)),
                int(min(NORM_H, sprite_bot_y + ROI_Y0)),
            )
            raw_dets.append(_RawDet(
                owner=owner,
                px=base_x, py=base_y_full,
                ex=ex, ey=ey,
                hp_frac=hp_frac,
                has_bar=has_bar,
                bar_len=bar_len,
                source="badge",
                confidence=float(np.clip(b["score"], 0.65, 1.0)),
                bbox_px=bbox,
                sprite_area=sp_area,
                air_cue=air_cue,
                bldg_cue=bldg_cue,
                tank_cue=tank_cue,
                badge_xy=(bx, by + ROI_Y0),
                card_hint=card_hint,
                card_sim=card_sim,
            ))

        for ck in clocks:
            cx, cy_roi = float(ck["cx"]), float(ck["cy"])
            cy_full = cy_roi + ROI_Y0
            owner = ck["owner"]
            already = any(
                rd.owner == owner and abs(rd.px - cx) < 30 and abs(rd.py - cy_full) < (64 if rd.bldg_cue >= 0.5 else 44)
                for rd in raw_dets
            )
            cv2.rectangle(
                claimed_mask.view(np.uint8),
                (max(0, int(cx - 26)), max(0, int(cy_roi - 62))),
                (min(NORM_W - 1, int(cx + 26)), min(ROI_H - 1, int(cy_roi + 20))),
                1, -1,
            )
            if already:
                continue
            ex, ey = L.px_to_ego(cx, cy_full, NORM_W, NORM_H, self.calib)
            raw_dets.append(_RawDet(
                owner=owner,
                px=cx, py=cy_full,
                ex=float(np.clip(ex, 0.0, L.ARENA_W)),
                ey=float(np.clip(ey, 0.0, L.ARENA_H)),
                hp_frac=1.0,
                has_bar=False,
                bar_len=0,
                source="clock",
                confidence=0.88,
                bbox_px=(int(cx - 12), int(cy_full - 12), int(cx + 12), int(cy_full + 12)),
            ))

        if self.detect_undamaged_allies and (self._frame_count >= 2 or len(self.bg_model._buf) >= 2):
            fg_dets = self._detect_foreground_allies(
                bgr_roi, hsv_roi, diff_mag, shadow_mask, ui_mask, claimed_mask, spells, tinted
            )
            raw_dets.extend(fg_dets)

        # Batch-classify all enemy badged units in one fast pure-NumPy CNN pass (~1 ms/frame!)
        if self.enemy_cnn.ready:
            en_idx = [i for i, rd in enumerate(raw_dets) if rd.owner == "enemy" and rd.source == "badge"]
            if en_idx:
                crops64 = []
                bh_img, bw_img = bgr.shape[:2]
                for i in en_idx:
                    rd = raw_dets[i]
                    cx_c = int(round(rd.px))
                    cy_c = int(round(rd.py - 22.0))
                    x0, y0 = cx_c - 32, cy_c - 32
                    x1, y1 = cx_c + 32, cy_c + 32
                    if x0 >= 0 and y0 >= 0 and x1 <= bw_img and y1 <= bh_img:
                        crops64.append(bgr[y0:y1, x0:x1])
                    else:
                        crop = np.zeros((64, 64, 3), dtype=np.uint8)
                        sx0, sy0 = max(0, x0), max(0, y0)
                        sx1, sy1 = min(bw_img, x1), min(bh_img, y1)
                        if sx1 > sx0 and sy1 > sy0:
                            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = bgr[sy0:sy1, sx0:sx1]
                        crops64.append(crop)
                logits_batch = self.enemy_cnn.predict_batch(crops64)
                for k, i in enumerate(en_idx):
                    raw_dets[i].card_logits = logits_batch[k]

        # Update background AFTER detections so active buildings/units never bake into bg!
        self.bg_model.update(exclude_mask_roi=claimed_mask | ui_mask)

        units = self.tracker.update(
            raw_dets, t,
            cnn_classes=self.enemy_cnn.classes,
            enemy_allowed_units=self._enemy_allowed_units,
            ally_plays=ally_plays,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(units=units, spells=spells, elapsed_ms=elapsed_ms)


# ---------------------------------------------------------------------------
# Observation Integration Helper (matches s2s.py / clash26.h)
# ---------------------------------------------------------------------------

def encode_units_to_obs(
    units: List[UnitDetection],
    spells: Optional[List[SpellDetection]] = None,
    specs: Optional[dict] = None,
    scale=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode detected units & spells into clash26 observation grid (8 x layout.GRID_CELLS) and entities (2x16x14).

    Mirrors compute_obs_for_side() in ocean/clash26/clash26.h and perceived_units() in s2s.py.
    Supports:
      - Exact 40-card sim cards (absolute HP & semantic features matching clash26.h)
      - Known non-sim Clash Royale cards via NON_SIM_CARD_SPECS (true HP + functional sim proxy)
      - Class/size-calibrated HP scaling for still-unknown units (so Skeleton != Giant)
    """
    grid = np.zeros((8, L.GRID_CELLS), dtype=np.float32)
    ents = np.zeros((2, 16, 14), dtype=np.float32)
    spec_d = specs or P.load_specs()
    cards = spec_d["cards"]
    n_unit_types = spec_d.get("num_unit_types", NUM_UNIT_TYPES)
    from obs import card_ids_for
    ids = card_ids_for(spec_d)
    obs_uid = spec_d.get("obs_uid")   # v4.4: entity ids keep the v4 numbering
    # Since the 45-card sim, compute_obs_for_side() sorts the entity list: allies by ego y
    # descending (frontline first), enemies by ego y ascending (closest threat first).
    entity_sorted = bool(spec_d.get("entity_sorted", 0))
    pending_ents = ([], [])

    for u in units:
        ally = (u.owner == "ally")
        gx = min(max(int(u.x * L.GRID_X / L.ARENA_W), 0), L.GRID_X - 1)
        gy = min(max(int(u.y * L.GRID_Y / L.ARENA_H), 0), L.GRID_Y - 1)
        cell = gy * L.GRID_X + gx
        a = 0 if ally else 3
        cid = ids.get(u.card) if u.card else None
        if cid is not None and cid >= len(cards):
            cid = None          # card not in this sim version (or a spawned token unit)
        ent_cid = cid
        if cid is not None:
            # Card known in 40-card sim: class from the card and absolute HP on the sim's scale
            # (sem[3] = card HP / 5200), exactly as compute_obs_for_side() writes it.
            sem = cards[cid]["sem"]
            is_air, is_tgtb, is_bld = sem[7] > 0.5, sem[9] > 0.5, sem[5] > 0.5
            # Unit max HP = card HP x level scale (spawn_unit); scale(cid, ally) from ObsBuilder.
            lvl_sc = scale(cid, ally) if scale is not None else 1.0
            hp = u.hp_frac * sem[3] * 5200.0 * lvl_sc
            v_air, v_tgtb, v_gnd, v_bld = hp / 1600.0, hp / 2000.0, hp / 1200.0, hp / 1200.0
        elif u.card and u.card in NON_SIM_CARD_SPECS:
            # Known non-sim card (Bomber, Barbarians, Spear Goblins, Goblins, Goblin Hut/Cage):
            # encode true Tournament-Standard HP + exact class + closest functional sim proxy.
            hp_ts, _, u_cls, proxy_name = NON_SIM_CARD_SPECS[u.card]
            ent_cid = ids.get(u.card) if (obs_uid and u.card in ids) else ids.get(proxy_name)
            is_air = (u_cls == "air")
            is_tgtb = (u_cls == "targets_buildings")
            is_bld = (u_cls == "building")
            hp = u.hp_frac * hp_ts
            v_air, v_tgtb, v_gnd, v_bld = hp / 1600.0, hp / 2000.0, hp / 1200.0, hp / 1200.0
        else:
            # Truly unknown card: class + sprite-size calibrated HP instead of flat 1200-HP!
            is_air = (u.unit_class == "air")
            is_tgtb = (u.unit_class == "targets_buildings")
            is_bld = (u.unit_class == "building")
            bw = max(0, u.bbox_px[2] - u.bbox_px[0])
            bh = max(0, u.bbox_px[3] - u.bbox_px[1])
            if is_tgtb:
                hp = 2600.0 * u.hp_frac
            elif is_bld:
                hp = 850.0 * u.hp_frac
            elif is_air:
                hp = 450.0 * u.hp_frac
            elif bw > 0 and bw <= 22 and bh <= 26:
                hp = 220.0 * u.hp_frac
            else:
                hp = 600.0 * u.hp_frac
            v_air, v_tgtb, v_gnd, v_bld = hp / 1600.0, hp / 2000.0, hp / 1200.0, hp / 1200.0

        if is_air:
            grid[a + 2, cell] += v_air
        elif is_tgtb:
            grid[a + 0, cell] += v_tgtb
        else:
            grid[a + 1, cell] += v_gnd
        if is_bld:
            grid[6, cell] += v_bld * (1.0 if ally else -1.0)

        b = 0 if ally else 1
        e = np.zeros(14, dtype=np.float32)
        e[0] = u.x / L.ARENA_W
        e[1] = u.y / L.ARENA_H
        e[2] = u.hp_frac
        if ent_cid is not None and obs_uid and ent_cid < len(obs_uid):
            e[3] = obs_uid[ent_cid]               # v4.4: c26_obs_uid(card)
        elif ent_cid is not None and ent_cid < len(cards):
            e[3] = (ent_cid + 1) / n_unit_types   # sim: (card + 1) / NUM_UNIT_TYPES
        if ent_cid is not None and ent_cid < len(cards):
            cs = cards[ent_cid]
            e[7] = float(cs["sem"][8])
            e[8] = float(cs["sem"][10])
        e[4] = 1.0 if is_air else 0.0
        e[5] = 1.0 if is_bld else 0.0
        e[6] = 1.0 if is_tgtb else 0.0
        e[11] = float(np.clip(u.vx / 3.0, -2.0, 2.0))
        e[12] = float(np.clip(u.vy / 3.0, -2.0, 2.0))
        pending_ents[b].append((u.y, e))

    for b in (0, 1):
        lst = pending_ents[b]
        if entity_sorted:
            # Stable sort, like the sim's insertion sort: ties keep detection order.
            lst = sorted(lst, key=lambda t: -t[0]) if b == 0 else sorted(lst, key=lambda t: t[0])
        for k, (_, e) in enumerate(lst[:16]):
            ents[b, k] = e

    if spells:
        for sp in spells:
            gx = min(max(int(sp.x * L.GRID_X / L.ARENA_W), 0), L.GRID_X - 1)
            gy = min(max(int(sp.y * L.GRID_Y / L.ARENA_H), 0), L.GRID_Y - 1)
            cell = gy * L.GRID_X + gx
            sign = 1.0 if sp.owner == "ally" else -1.0
            wgt = 0.5 if sp.spell == "log" else (0.75 if sp.spell == "poison" else 1.0)
            grid[7, cell] += sign * wgt

    return grid, ents


# ---------------------------------------------------------------------------
# Visualization Helper
# ---------------------------------------------------------------------------

CLASS_SHORT = {
    "ground": "G",
    "air": "A",
    "targets_buildings": "TB",
    "building": "B",
}


def draw_detections(frame: np.ndarray, res: FrameResult, calib: dict) -> np.ndarray:
    """Render detected units, track IDs, velocities, HP, classes, and spells onto a copy of frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    sx, sy = w / float(NORM_W), h / float(NORM_H)

    for u in res.units:
        px, py = L.ego_to_px(u.x, u.y, w, h, calib)
        ix, iy = int(round(px)), int(round(py))
        col = (255, 190, 40) if u.owner == "ally" else (60, 60, 255)
        if u.source == "foreground":
            col = (255, 255, 80)
        elif u.source == "predicted":
            col = (180, 180, 180)

        x0, y0, x1, y1 = u.bbox_px
        if x1 > x0 and y1 > y0:
            cv2.rectangle(out, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), col, 1)

        cv2.circle(out, (ix, iy), max(3, int(4 * sx)), col, -1)
        cv2.circle(out, (ix, iy), max(4, int(5 * sx)), (0, 0, 0), 1)

        if math.hypot(u.vx, u.vy) > 0.25:
            vx_px, vy_px = L.ego_to_px(u.x + 0.5 * u.vx, u.y + 0.5 * u.vy, w, h, calib)
            cv2.arrowedLine(out, (ix, iy), (int(round(vx_px)), int(round(vy_px))),
                            (0, 255, 255), 1, tipLength=0.35)

        tag = f"#{u.id} {CLASS_SHORT.get(u.unit_class, '?')} {int(round(u.hp_frac * 100))}%"
        if u.card:
            tag += f" {u.card[:5]}"
        ty = max(14, int(y0 * sy) - 3) if y1 > y0 else max(14, iy - 12)
        tx = max(2, ix - 22)
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * sx, (0, 0, 0), 2)
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34 * sx, col, 1)

    for sp in res.spells:
        px, py = L.ego_to_px(sp.x, sp.y, w, h, calib)
        ix, iy = int(round(px)), int(round(py))
        scol = (0, 220, 255) if sp.owner == "ally" else (0, 100, 255)
        rad = int((75 if sp.spell == "arrows" else 50) * sx)
        cv2.circle(out, (ix, iy), rad, scol, 2)
        stxt = f"SPELL:{sp.spell}({sp.owner[0].upper()},{sp.phase[:3]})"
        cv2.putText(out, stxt, (max(4, ix - 40), max(18, iy - rad - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * sx, (0, 0, 0), 3)
        cv2.putText(out, stxt, (max(4, ix - 40), max(18, iy - rad - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * sx, scol, 1)

    hdr = f"units={len(res.units)} spells={len(res.spells)} {res.elapsed_ms:.1f}ms"
    cv2.putText(out, hdr, (6, int(92 * sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sx, (0, 0, 0), 3)
    cv2.putText(out, hdr, (6, int(92 * sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sx, (0, 255, 0), 1)
    return out


# ---------------------------------------------------------------------------
# CLI: run on a recording folder or single PNG image
# ---------------------------------------------------------------------------

def main():
    import argparse
    import glob

    ap = argparse.ArgumentParser(description="Run Clash Royale unit & spell detector on frames.")
    ap.add_argument("input", help="Path to a PNG file or a recording folder (e.g. out/rec_083919)")
    ap.add_argument("--out-dir", default=None, help="Directory to save annotated PNGs & detections.jsonl")
    ap.add_argument("--max-frames", type=int, default=0, help="Limit number of frames (0 = all)")
    ap.add_argument("--save-every", type=int, default=5, help="Save every Nth annotated PNG")
    ap.add_argument("--bg", default=None, help="Optional clean arena background PNG")
    ap.add_argument("--no-fg", action="store_true", help="Disable unbadged ally foreground detection")
    args = ap.parse_args()

    init_bg = cv2.imread(args.bg) if args.bg else None
    det = UnitDetector(init_bg=init_bg, detect_undamaged_allies=not args.no_fg)

    if os.path.isfile(args.input):
        img = cv2.imread(args.input)
        res = det.detect(img, t=0.0)
        print(json.dumps(res.to_dict(), indent=2))
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.out_dir, "annotated.png"), draw_detections(img, res, det.calib))
        return

    ts_map = {}
    log_path = os.path.join(args.input, "log.jsonl")
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                d = json.loads(line)
                if "frame" in d:
                    ts_map[d["frame"]] = float(d["t"])

    files = sorted(glob.glob(os.path.join(args.input, "*.png")))
    if args.max_frames > 0:
        files = files[:args.max_frames]

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_log = open(os.path.join(args.out_dir, "detections.jsonl"), "w")
    else:
        out_log = None

    times = []
    tot_units = 0
    tot_spells = 0
    for idx, fp in enumerate(files):
        img = cv2.imread(fp)
        fn = int(os.path.splitext(os.path.basename(fp))[0])
        t = ts_map.get(fn, idx * 0.25)
        res = det.detect(img, t=t)
        times.append(res.elapsed_ms)
        tot_units += len(res.units)
        tot_spells += len(res.spells)
        if out_log:
            out_log.write(json.dumps({"frame": fn, "t": t, **res.to_dict()}) + "\n")
            if idx % args.save_every == 0:
                cv2.imwrite(os.path.join(args.out_dir, f"{fn:04d}.png"),
                            draw_detections(img, res, det.calib))
    if out_log:
        out_log.close()

    arr = np.array(times)
    print(f"Processed {len(files)} frames: mean={arr.mean():.1f} ms, p95={np.percentile(arr, 95):.1f} ms, "
          f"max={arr.max():.1f} ms | avg units/frame={tot_units / max(1, len(files)):.2f}, "
          f"total spell detections={tot_spells}")


if __name__ == "__main__":
    main()
