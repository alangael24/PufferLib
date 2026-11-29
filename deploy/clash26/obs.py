"""Build the clash26 observation and the flat action mask from perceived state.

Sizes follow the grid in layout.py: 1755 floats / 577 actions on the v3 9x16 grid,
5211 floats / 2305 actions on the v4 18x32 grid (layout.set_grid()).

Mirrors compute_obs_for_side() and compute_action_mask() in ocean/clash26/clash26.h for
the parts the screen gives us: elixir, time, towers, crowns, hand / next cards, our own
pending plays, and (when the caller passes them) detected units, spells and the opponent
tracker. Not perceived: tower freeze/slow. Card specs come from specs.json (gen_specs.sh), so numbers match the sim.
"""
import numpy as np

import layout as L
from perception import load_specs


OBS_TAIL_V46 = 3 * 16 + 1     # own cycle after the next card + drill time (always 0 here)


def obs_size(num_cards, n_global=18, tail=0):
    """18 global (21 in v4.4) + 12 towers + 4x16 hand + 16 next + tracker (one per card) +
    grid + entities (+ the v4.6 tail)."""
    return n_global + 12 + 64 + 16 + num_cards + L.GRID_CELLS * 8 + 2 * 16 * 14 + tail


ARENA_W, ARENA_H = 18.0, 32.0
RIVER_Y0, RIVER_Y1 = 15.0, 17.0
MAX_ELIXIR = 10.0
STARTING_ELIXIR = 6.0
REG_TIME, DOUBLE_TIME, TRIPLE_TIME, MAX_TIME = 180.0, 120.0, 240.0, 300.0
PRINCESS_HP, KING_HP = 3052.0, 4824.0
DECK_N = 8
# Our card levels in the sim's "custom low-level profile" (p0_level = -1): every card Lv 4
# except these, towers Lv 4. Same numbers as init_side() in clash26.h.
USER_LEVELS = {"giant": 4, "musketeer": 5, "skeletons": 2, "arrows": 6, "archers": 4,
               "valkyrie": 5, "minions": 1, "fireball": 4}
USER_DEFAULT_LEVEL, USER_TOWER_LEVEL = 4, 4
F_BUILDING, F_SPELL, F_ANYWHERE = 1 << 0, 1 << 1, 1 << 8
CARD_LOG = 7

# Template names -> sim card ids (ocean/clash26/clash26.h CARD_* enum).
CARD_IDS = {
    "hog_rider": 0, "musketeer": 1, "ice_golem": 2, "cannon": 3, "skeletons": 4,
    "ice_spirit": 5, "fireball": 6, "the_log": 7, "log": 7, "knight": 8, "archers": 9,
    "tesla": 10, "xbow": 11, "x_bow": 11, "goblin_barrel": 12, "princess": 13,
    "goblin_gang": 14, "inferno_tower": 15, "rocket": 16, "lava_hound": 17, "balloon": 18,
    "mega_minion": 19, "minions": 20, "tombstone": 21, "zap": 22, "golem": 23,
    "baby_dragon": 24, "mini_pekka": 25, "lightning": 26, "pekka": 27, "battle_ram": 28,
    "dark_prince": 29, "prince": 30, "poison": 31, "royal_giant": 32, "valkyrie": 33,
    "giant": 34, "arrows": 35, "miner": 36, "wall_breakers": 37, "bats": 38,
    "bomb_tower": 39,
    # 45-card sim (specs num_cards = 45); ignored by 40-card specs.
    "barbarians": 40, "skeleton_army": 41, "bomber": 42, "wizard": 43, "witch": 44,
}



def _gen_ids():
    """v4.4 names -> ids from ocean/clash26/clash26_cards_gen.h: CARD_GOBLIN_CAGE = 106 ->
    "goblin_cage" (cards) and TOK_GOBLIN_BRAWLER -> "goblin_brawler" (spawned units)."""
    import os
    import re
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ocean",
                        "clash26", "clash26_cards_gen.h")
    out = {}
    try:
        txt = open(path).read()
    except OSError:
        return out
    for kind, name, val in re.findall(r"^\s+(CARD|TOK)_([A-Z0-9_]+) = (\d+),", txt, re.M):
        out.setdefault(name.lower(), int(val))
    return out


# v4.4 (109 cards): the 45 above plus the generated cards and spawned token units.
CARD_IDS_V44 = dict(CARD_IDS)
for _n, _i in _gen_ids().items():
    CARD_IDS_V44.setdefault(_n, _i)
CARD_IDS_V44.setdefault("spear_goblin", CARD_IDS_V44.get("spear_goblins"))


def card_ids_for(specs):
    """Name -> sim id table matching a specs file (v4.4 layout or the 45-card one)."""
    return CARD_IDS_V44 if specs and specs.get("layout") in ("v44", "v46") else CARD_IDS


# Tower footprints in world coords for owner 0 (us at the bottom): x, y, size.
TOWERS = {
    "my_left": (3.5, 6.5, 3.0), "my_right": (14.5, 6.5, 3.0), "my_king": (9.0, 3.0, 4.0),
    "opp_left": (3.5, 25.5, 3.0), "opp_right": (14.5, 25.5, 3.0), "opp_king": (9.0, 29.0, 4.0),
}
TOWER_ORDER = ["my_left", "my_right", "my_king", "opp_left", "opp_right", "opp_king"]
TOWER_MAX = [PRINCESS_HP, PRINCESS_HP, KING_HP, PRINCESS_HP, PRINCESS_HP, KING_HP]


def elixir_rate(t):
    if t >= TRIPLE_TIME:
        return 10.0 / 9.3
    if t >= DOUBLE_TIME:
        return 10.0 / 14.0
    return 10.0 / 28.0


def cell_to_ego(cell):
    return L.cell_to_ego(cell)


def _overlaps(x0, y0, s0, x1, y1, s1):
    half = 0.5 * (s0 + s1) - 1e-3
    return abs(x0 - x1) < half and abs(y0 - y1) < half


class ObsBuilder:
    def __init__(self, deck_id=0, specs=None, belief="self", levels=None, tower_level=11,
                 opp_level=11, opp_tower_level=None):
        """belief: what goes in the opponent-elixir belief (obs 10).
        "self": our own elixir. The screen does not show the opponent spending, so a
                regen-only belief sits at 10 and the policy plays as if the opponent always
                had full elixir (sim2sim: 28 % -> 65 % wins with "self").
        "regen": the sim's regen with no opponent plays (matches the sim when nothing
                was played; used by test_obs.py)."""
        self.belief_mode = belief
        self.specs = specs or load_specs()
        self.cards = self.specs["cards"]
        self.deck_id = deck_id
        self.num_decks = self.specs.get("num_decks", 10)
        self.num_cards = self.specs.get("num_cards", 40)
        self.n_global = int(self.specs.get("obs_global", 18))
        self.card_ids = card_ids_for(self.specs)
        self.tail = OBS_TAIL_V46 if self.specs.get("layout") == "v46" else 0
        self.obs_size = obs_size(self.num_cards, self.n_global, self.tail)
        decks = self.specs.get("decks") or []
        self.deck_cids = list(decks[deck_id]["cards"]) if deck_id < len(decks) else []
        self.grid = (L.GRID_X, L.GRID_Y)   # fixed at construction; set_grid() first
        # Card / tower levels, as the sim's p0_level / p1_level (11 = tournament standard,
        # what checkpoints trained without levels saw). levels: None (all `default`),
        # "user" (USER_LEVELS profile), or {card name: level}.
        self.level_scale = self.specs.get("level_scale", [1.0] * 16)
        default = USER_DEFAULT_LEVEL if levels == "user" else 11
        lv = USER_LEVELS if levels == "user" else (levels or {})
        self.my_level = {cid: lv.get(name, default) for name, cid in self.card_ids.items()}
        if levels == "user" and tower_level == 11:
            tower_level = USER_TOWER_LEVEL
        self.opp_level = opp_level
        ph = self.specs.get("tower_princess_hp", [PRINCESS_HP] * 16)
        kh = self.specs.get("tower_king_hp", [KING_HP] * 16)
        otl = tower_level if opp_tower_level is None else opp_tower_level
        self.my_tower_max = [ph[tower_level], ph[tower_level], kh[tower_level]]
        self.opp_tower_max = [ph[otl], ph[otl], kh[otl]]
        self._legal = {}                   # (card, alive towers) -> legal cell mask
        self.reset()

    def reset(self):
        self.belief = STARTING_ELIXIR      # opponent elixir belief (regen only for now)
        self.overflow = 0.0
        self.last_t = None
        self.pending = []                  # (time played, wx, wy) of our own plays
        self.cycle_log = []                # (match time, card id) of our plays, in order

    # ------------------------------------------------------------------ helpers
    def card_id(self, name):
        cid = self.card_ids.get(name) if name else None
        return cid if cid is not None and cid < self.num_cards else None

    def scale(self, cid, ally=True):
        """HP / damage multiplier of a card at its level (CARD_LVL_SCALE)."""
        lvl = self.my_level.get(cid, 11) if ally else self.opp_level
        return float(self.level_scale[int(lvl)]) if lvl != 11 else 1.0

    def sem(self, cid, elixir):
        """write_card_sem_features(): HP and DPS features scale with our card level."""
        c = self.cards[cid]
        v = np.array(c["sem"], dtype=np.float32)
        v[2] = 1.0 if elixir + 1e-4 >= c["cost"] else 0.0
        sc = self.scale(cid)
        if sc != 1.0 and "hp" in c:
            v[3] = c["hp"] * sc / 5200.0
            v[4] = min(max(c["dps"] * sc / 600.0, 0.0), 2.5)
        return v

    def note_play(self, match_time, cell, deploy_delay=1.0, card=None):
        """Call when we send a play, so it shows as pending for `deploy_delay` seconds.
        `card` (name) also records it for our own cycle (v4.6)."""
        ex, ey = cell_to_ego(cell)
        self.pending.append((match_time + deploy_delay, ex, ey))
        if card is not None:
            self.note_cycle(card, match_time)

    def note_cycle(self, card, match_time):
        """A card of ours was played: it goes to the back of our cycle."""
        cid = self.card_id(card)
        if cid is not None:
            self.cycle_log.append((float(match_time), cid))

    def cycle_after_next(self, hand_ids, next_id):
        """Card ids in our cycle after the next card, front to back, None where unknown.
        They are the deck cards not in hand or next; the queue is FIFO, so cards not played
        yet this match are at the front (in an order we cannot see) and played ones follow
        by when they were last played, as in the sim's deck[5..7] with played_mask."""
        rest = [c for c in self.deck_cids if c not in hand_ids and c != next_id]
        if len(rest) != 3:
            return [None, None, None]          # hand not fully perceived
        last = {}
        for t, cid in self.cycle_log:
            last[cid] = t
        played = sorted((c for c in rest if c in last), key=lambda c: last[c])
        return [None] * (3 - len(played)) + played

    def cancel_play(self, match_time, cell, deploy_delay=1.0, card=None):
        """Remove a previously noted pending play if live confirmation showed it never entered."""
        if card is not None:
            cid = self.card_id(card)
            for i in range(len(self.cycle_log) - 1, -1, -1):
                if self.cycle_log[i][1] == cid:
                    self.cycle_log.pop(i)
                    break
        if cell is None:
            return False
        ex, ey = cell_to_ego(cell)
        for i, (pt, px, py) in enumerate(self.pending):
            if abs(px - ex) < 1e-3 and abs(py - ey) < 1e-3 and pt >= match_time - 0.1:
                self.pending.pop(i)
                return True
        return False

    def legal_cells(self, cid, state):
        """Bool mask over the ego cells, as cell_legal_for_card() without units."""
        key = (cid, tuple(bool(a) for a in state["alive"]))
        if key not in self._legal:
            self._legal[key] = self._legal_cells(cid, state)
        return self._legal[key]

    def _legal_cells(self, cid, state):
        flags = self.cards[cid]["flags"]
        fp = self.cards[cid]["footprint"]
        alive = state["alive"]
        assert self.grid == (L.GRID_X, L.GRID_Y), "layout.set_grid() changed after ObsBuilder()"
        fine = L.fine_grid()
        # v4 (1-tile cells) dropped the half-tile slack at the river and the pocket midline.
        terr_y0 = RIVER_Y0 if fine else RIVER_Y0 + 0.5
        pocket_y0 = RIVER_Y1 if fine else RIVER_Y1 - 0.5
        mid_eps = 0.0 if fine else 0.01
        out = np.zeros(L.GRID_CELLS, dtype=bool)
        for cell in range(L.GRID_CELLS):
            ex, ey = cell_to_ego(cell)
            if (flags & F_ANYWHERE) and (flags & F_SPELL):
                out[cell] = True
                continue
            towers = [TOWERS[k] for k, a in zip(TOWER_ORDER, alive) if a]
            if flags & F_ANYWHERE:      # Miner
                out[cell] = not any(_overlaps(ex, ey, 1.0, tx, ty, ts) for tx, ty, ts in towers)
                continue
            in_terr = ey < terr_y0
            if not in_terr and pocket_y0 <= ey <= 22.0:
                if ex <= ARENA_W * 0.5 + mid_eps and not alive[3]:
                    in_terr = True
                if ex >= ARENA_W * 0.5 - mid_eps and not alive[4]:
                    in_terr = True
            if not in_terr:
                continue
            if cid == CARD_LOG:
                out[cell] = True
                continue
            is_bld = bool(flags & F_BUILDING)
            my_fp = fp if is_bld else 1.0
            if is_bld:
                half = 0.5 * my_fp - 0.01
                if ey < half or ey > ARENA_H - half or ex < half or ex > ARENA_W - half:
                    continue
                if ey + half > RIVER_Y0 and ey - half < RIVER_Y1:
                    continue
            if any(_overlaps(ex, ey, my_fp, tx, ty, ts) for tx, ty, ts in towers):
                continue
            out[cell] = True
        return out

    # ------------------------------------------------------------------ main
    def build(self, state):
        """state: dict with
            match_time   seconds since the start (0..300)
            elixir       our elixir (float)
            hp           6 tower HP fractions in TOWER_ORDER
            alive        6 bools in TOWER_ORDER
            hand         4 card names (or None), next: card name (or None)
        Returns (obs float32[obs_size], mask bool[layout.NUM_ACTIONS]) with the flat
        action layout of layout.py (v4 policies split it into card / tile themselves)."""
        t = float(state["match_time"])
        elixir = float(state["elixir"])
        hp, alive = state["hp"], state["alive"]
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.belief = min(MAX_ELIXIR, self.belief + elixir_rate(t) * dt)
        self.overflow = self.overflow + dt if elixir >= MAX_ELIXIR - 0.05 else 0.0
        self.pending = [p for p in self.pending if p[0] > t]

        obs = np.zeros(self.obs_size, dtype=np.float32)
        o = 0
        my_crowns = (not alive[3]) + (not alive[4]) + (3 if not alive[5] else 0)
        op_crowns = (not alive[0]) + (not alive[1]) + (3 if not alive[2] else 0)
        my_king_active = (not alive[0]) or (not alive[1]) or hp[2] < 0.999
        op_king_active = (not alive[3]) or (not alive[4]) or hp[5] < 0.999
        tmax = self.my_tower_max + self.opp_tower_max      # tower HP at their levels
        hp_abs = [h * m for h, m in zip(hp, tmax)]
        emult = 1.0 if t >= TRIPLE_TIME else (0.667 if t >= DOUBLE_TIME else 0.333)
        opp = state.get("opp_state")
        if opp is not None:
            opp_el_hi = float(opp["belief_hi"])
            opp_el_spread = max(0.0, opp_el_hi - float(opp["belief_lo"]))
            opp_rev_frac = min(int(opp["rev_cnt"]), DECK_N) / float(DECK_N)
        else:
            opp_el_hi = elixir if self.belief_mode == "self" else self.belief
            opp_el_spread = 0.0
            opp_rev_frac = 0.0

        g = [
            elixir / MAX_ELIXIR,
            np.clip((MAX_TIME - t) / MAX_TIME, 0.0, 1.0),
            emult,
            1.0 if t >= REG_TIME else 0.0,
            min(my_crowns, 3) / 3.0,
            min(op_crowns, 3) / 3.0,
            float(my_king_active),
            float(op_king_active),
            float(not alive[3]),                 # ego left pocket open
            float(not alive[4]),                 # ego right pocket open
            opp_el_hi / MAX_ELIXIR,
            opp_el_spread / MAX_ELIXIR,
            np.clip(self.overflow / 4.0, 0.0, 1.0),
            len(self.pending) / 4.0,
            sum(hp_abs[:3]) / sum(self.my_tower_max),
            sum(hp_abs[3:]) / sum(self.opp_tower_max),
            self.deck_id / self.num_decks,
            opp_rev_frac,                        # revealed opponent cards / 8
        ]
        obs[o:o + 18] = g
        o += 18
        # v4.4: champion alive / ability ready / ability active. Our deck has no champion
        # and the deploy never presses the ability, so these stay 0.
        o += self.n_global - 18
        obs[o:o + 6] = hp                        # tower HP fractions (ego order)
        o += 12                                  # + freeze/slow flags (not perceived)

        cids = [self.card_id(n) for n in state["hand"]]
        for cid in cids:
            if cid is not None:
                obs[o:o + 16] = self.sem(cid, elixir)
            o += 16
        nid = self.card_id(state.get("next"))
        if nid is not None:
            obs[o:o + 16] = self.sem(nid, elixir)
        o += 16
        if opp is not None:
            rev = opp["revealed"]
            cdist = opp["cycle_dist"]
            for c in range(min(self.num_cards, len(rev))):
                if rev[c]:
                    obs[o + c] = 1.0 - 0.1875 * float(cdist[c])
        o += self.num_cards                      # opponent card tracker (one slot per card)

        gx_n, gy_n = self.grid
        cells = gx_n * gy_n
        grid = obs[o:o + cells * 8].reshape(8, cells)
        for _, ex, ey in self.pending:           # our pending plays, channel 7
            gx = min(int(ex / (ARENA_W / gx_n)), gx_n - 1)
            gy = min(int(ey / (ARENA_H / gy_n)), gy_n - 1)
            grid[7, gy * gx_n + gx] += 0.25
        ents_slice = obs[o + cells * 8:o + cells * 8 + 2 * 16 * 14]
        units = state.get("units")
        spells = state.get("spells")
        if units or spells:
            from units import encode_units_to_obs
            ugrid, uents = encode_units_to_obs(units or [], spells or [], specs=self.specs,
                                               scale=self.scale)
            grid[:7] += ugrid[:7]
            grid[7] += ugrid[7]
            ents_slice[:] = uents.reshape(-1)
        o += cells * 8
        o += 2 * 16 * 14
        if self.tail:
            for j, cid in enumerate(self.cycle_after_next(cids, nid)):
                if cid is not None:
                    obs[o + 16 * j:o + 16 * (j + 1)] = self.sem(cid, elixir)
            o += self.tail                       # + drill time left: 0 in a real match
        assert o == self.obs_size

        mask = np.zeros(1 + 4 * cells, dtype=bool)
        mask[0] = True
        for s, cid in enumerate(cids):
            if cid is None or elixir + 1e-4 < self.cards[cid]["cost"]:
                continue
            mask[1 + s * cells:1 + (s + 1) * cells] = self.legal_cells(cid, state)
        return obs, mask


class OpponentTracker:
    """FAIR public opponent elixir & 8-card cycle tracker built from detected enemy spawns/spells.

    Mirrors belief_elixir_lo/hi, opp_revealed[40], opp_cycle_dist[40], and opp_rev_cnt in
    ocean/clash26/clash26.h:
      - Groups swarm spawns of the same card within 2.4 s & 5.0 tiles into a single play.
      - Ignores spawner-generated tokens (Skeletons near Tombstone, Spear Goblins near
        Goblin Hut, Goblin Brawler near Goblin Cage) so they never double-deduct elixir.
      - Debounces multi-frame enemy spells (Fireball, Arrows, Zap, Log, Poison, Lightning).
      - Handles both 40-card sim cards and non-sim Training Camp / Arena 1-5 cards via
        units.NON_SIM_CARD_SPECS (using true elixir cost + closest functional sim proxy cid).
    """

    # Troop -> the cards that spawn it (a Battle Ram breaks into 2 Barbarians where it dies).
    _SPAWNED_FROM = {
        "skeletons": ("tombstone",),
        "spear_goblins": ("goblin_hut",),
        "goblin_brawler": ("goblin_cage",),
        "barbarians": ("battle_ram", "barbarian_hut"),
    }
    _SPAWNERS = {p for ps in _SPAWNED_FROM.values() for p in ps}
    _SPAWN_ONLY = {"goblin_brawler", "golemite", "lava_pup"}

    def __init__(self, cards=None, min_stable_frames=2):
        self.cards = cards if cards is not None else load_specs()["cards"]
        self.n_cards = len(self.cards)          # one tracker slot per sim card (45 or 109)
        self.card_ids = CARD_IDS_V44 if self.n_cards > len(set(CARD_IDS.values())) else CARD_IDS
        self.min_stable_frames = int(min_stable_frames)
        self.reset()

    def reset(self):
        self.belief_lo = STARTING_ELIXIR
        self.belief_hi = STARTING_ELIXIR
        self.last_t = None
        self.opp_revealed = [False] * self.n_cards
        self.opp_cycle_dist = [0] * self.n_cards
        self.revealed_names = []
        self.play_count = 0
        self._processed_tracks = set()
        self._track_first_seen = {}   # tid -> (t, x, y)
        self._track_card_streak = {}  # tid -> (last_card, count)
        self._recent_plays = []       # (t, card_name, x, y)
        self._recent_spells = {}      # spell_name -> last_t
        self._spawners = {}           # spawner_card -> [(last_seen_t, x, y)]
        self._last_seen = {}          # tid -> (t, card, x, y) for labelled enemy tracks

    MIN_DEPLOY_Y = 11.0
    _DEPLOY_ANYWHERE = {"miner", "goblin_barrel", "goblins", "graveyard"}
    REID_WINDOW = 4.0   # s a lost track can come back under a new id
    REID_RADIUS = 2.0   # tiles, plus REID_SPEED tiles per second the track was gone
    REID_SPEED = 1.5

    def _is_reidentified(self, tid, card, t0, x0, y0):
        for other, (tl, c, xl, yl) in self._last_seen.items():
            if other == tid or c != card or other not in self._processed_tracks:
                continue
            gap = t0 - tl
            if -0.5 <= gap <= self.REID_WINDOW and \
                    np.hypot(x0 - xl, y0 - yl) <= self.REID_RADIUS + self.REID_SPEED * max(gap, 0.0):
                return True
        return False

    def _card_cost_and_cid(self, card_name):
        from units import NON_SIM_CARD_SPECS
        cid = self.card_ids.get(card_name)
        if cid is not None and cid < self.n_cards:
            return float(self.cards[cid]["cost"]), cid
        if card_name in NON_SIM_CARD_SPECS:
            _, cost, _, proxy = NON_SIM_CARD_SPECS[card_name]
            return float(cost), self.card_ids.get(proxy)
        return None, None

    AFFORD_SLACK = 1.5  # elixir

    def _record_play(self, t, card_name, x, y, troop=False):
        cost, cid = self._card_cost_and_cid(card_name)
        if cost is None or cost <= 0.0:
            return
        # belief_hi is an upper bound on the opponent's elixir (start + regen - plays seen),
        # so a troop it could not afford is a unit the detector lost and found again.
        if troop and cost > self.belief_hi + self.AFFORD_SLACK:
            return
        self.belief_lo = max(0.0, self.belief_lo - cost)
        self.belief_hi = max(0.0, self.belief_hi - cost)
        for c in range(self.n_cards):
            if self.opp_cycle_dist[c] > 0:
                self.opp_cycle_dist[c] -= 1
        if cid is not None and 0 <= cid < self.n_cards:
            self.opp_revealed[cid] = True
            self.opp_cycle_dist[cid] = 4
        if card_name not in self.revealed_names and len(self.revealed_names) < DECK_N:
            self.revealed_names.append(card_name)
        self._recent_plays.append((t, card_name, x, y))
        self.play_count += 1

    def update(self, match_time, units, spells=None):
        t = float(match_time)
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        rate = elixir_rate(t)
        self.belief_lo = min(MAX_ELIXIR, self.belief_lo + rate * dt)
        self.belief_hi = min(MAX_ELIXIR, self.belief_hi + rate * dt)

        # Keep recent spawner locations for 4.0 s after destruction (catches death spawns!)
        for k in list(self._spawners.keys()):
            self._spawners[k] = [p for p in self._spawners[k] if t - p[0] <= 4.0]
        self._recent_plays = [p for p in self._recent_plays if t - p[0] <= 3.0]

        for u in units or ():
            if u.owner != "enemy" or u.source == "predicted":
                continue
            if u.card in self._SPAWNERS:
                self._spawners.setdefault(u.card, []).append((t, u.x, u.y))

        seen_now = set()
        for u in units or ():
            if u.owner != "enemy" or u.source == "predicted":
                continue
            seen_now.add(u.id)
            if u.id not in self._track_first_seen:
                self._track_first_seen[u.id] = (t, u.x, u.y)
            if u.id in self._processed_tracks or not u.card:
                continue

            # Require the same card label across min_stable_frames consecutive observations
            # so a 1-frame transient CNN guess never deducts phantom elixir or pollutes the deck!
            prev_c, prev_n = self._track_card_streak.get(u.id, (None, 0))
            streak = (prev_n + 1) if prev_c == u.card else 1
            self._track_card_streak[u.id] = (u.card, streak)
            if streak < self.min_stable_frames:
                continue

            self._processed_tracks.add(u.id)
            t0, x0, y0 = self._track_first_seen[u.id]

            # 0a. Re-identified unit: the detector lost a troop (typically while it walked
            # behind a princess tower) and picked it up again under a new track id. A new
            # track of the same card that starts near where an old one vanished shortly
            # before is that same troop, not a new play.
            if self._is_reidentified(u.id, u.card, t0, x0, y0):
                continue
            # 0b. A troop first seen deep in our half cannot have been deployed there (the
            # enemy's pocket after one of our princesses falls ends around y 11): it is a
            # unit the detector picked up late.
            if y0 < self.MIN_DEPLOY_Y and u.card not in self._DEPLOY_ANYWHERE:
                continue

            # 0. Spawn-only tokens (e.g. Goblin Brawler from Goblin Cage) never cost extra elixir
            if u.card in self._SPAWN_ONLY:
                continue

            # 1. Exclude spawner-generated troops (Tombstone->Skeletons, Hut->Spear Goblins, Cage->Brawler)
            if any(
                np.hypot(x0 - sx, y0 - sy) <= 4.5
                for parent in self._SPAWNED_FROM.get(u.card, ())
                for _, sx, sy in self._spawners.get(parent, ())
            ):
                continue

            # 2. Merge swarm units of the same card deployed together into one card play
            if any(
                pc == u.card and (t - pt) <= 2.4 and np.hypot(x0 - px, y0 - py) <= 5.2
                for pt, pc, px, py in self._recent_plays
            ):
                continue

            self._record_play(t, u.card, x0, y0, troop=True)

        for u in units or ():
            if u.owner == "enemy" and u.source != "predicted" and u.card:
                self._last_seen[u.id] = (t, u.card, u.x, u.y)
        self._last_seen = {k: v for k, v in self._last_seen.items()
                           if k in seen_now or t - v[0] <= self.REID_WINDOW}

        for sp in spells or ():
            if sp.owner != "enemy":
                continue
            last_sp = self._recent_spells.get(sp.spell, -1e9)
            if t - last_sp >= 3.5:
                self._recent_spells[sp.spell] = t
                self._record_play(t, sp.spell, sp.x, sp.y)

        return self.obs_dict()

    def obs_dict(self):
        return {
            "belief_lo": round(self.belief_lo, 3),
            "belief_hi": round(self.belief_hi, 3),
            "rev_cnt": min(len(self.revealed_names), DECK_N),
            "revealed": list(self.opp_revealed),
            "cycle_dist": list(self.opp_cycle_dist),
            "deck_names": list(self.revealed_names),
        }
