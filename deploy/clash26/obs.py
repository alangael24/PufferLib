"""Build the 1750-float clash26 observation and the 577-action mask from perceived state.

Mirrors compute_obs_for_side() and compute_action_mask() in ocean/clash26/clash26.h for
the parts the screen gives us today: elixir, time, towers, crowns, hand / next cards, and
our own pending plays. Not perceived yet (left at zero): the opponent card tracker, the
9x16 unit grid and the entity list, tower freeze/slow, and opponent plays in the elixir
belief. Card specs come from specs.json (gen_specs.sh), so numbers match the sim.
"""
import numpy as np

from perception import load_specs

OBS_SIZE = 1750
NUM_ACTIONS = 577
ARENA_W, ARENA_H = 18.0, 32.0
GRID_X, GRID_Y = 9, 16
GRID_CELLS = GRID_X * GRID_Y
RIVER_Y0, RIVER_Y1 = 15.0, 17.0
MAX_ELIXIR = 10.0
STARTING_ELIXIR = 6.0
REG_TIME, DOUBLE_TIME, TRIPLE_TIME, MAX_TIME = 180.0, 120.0, 240.0, 300.0
PRINCESS_HP, KING_HP = 3052.0, 4824.0
DECK_N = 8
# Our card levels in the sim's "custom low-level profile" (p0_level = -1): every card Lv 4
# except these, towers Lv 4. Same numbers as init_side() in clash26.h.
USER_LEVELS = {"giant": 4, "musketeer": 4, "skeletons": 2, "arrows": 4, "archers": 3,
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
}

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
    gx, gy = cell % GRID_X, cell // GRID_X
    return (gx + 0.5) * (ARENA_W / GRID_X), (gy + 0.5) * (ARENA_H / GRID_Y)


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
        # Card / tower levels, as the sim's p0_level / p1_level (11 = tournament standard,
        # what checkpoints trained without levels saw). levels: None (all `default`),
        # "user" (USER_LEVELS profile), or {card name: level}.
        self.level_scale = self.specs.get("level_scale", [1.0] * 16)
        default = USER_DEFAULT_LEVEL if levels == "user" else 11
        lv = USER_LEVELS if levels == "user" else (levels or {})
        self.my_level = {cid: lv.get(name, default) for name, cid in CARD_IDS.items()}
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

    # ------------------------------------------------------------------ helpers
    def card_id(self, name):
        return CARD_IDS.get(name) if name else None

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

    def note_play(self, match_time, cell, deploy_delay=1.0):
        """Call when we send a play, so it shows as pending for `deploy_delay` seconds."""
        ex, ey = cell_to_ego(cell)
        self.pending.append((match_time + deploy_delay, ex, ey))

    def cancel_play(self, match_time, cell, deploy_delay=1.0):
        """Remove a previously noted pending play if live confirmation showed it never entered."""
        if cell is None:
            return False
        ex, ey = cell_to_ego(cell)
        for i, (pt, px, py) in enumerate(self.pending):
            if abs(px - ex) < 1e-3 and abs(py - ey) < 1e-3 and pt >= match_time - 0.1:
                self.pending.pop(i)
                return True
        return False

    def legal_cells(self, cid, state):
        """Bool mask over the 144 ego cells, as cell_legal_for_card() without units."""
        key = (cid, tuple(bool(a) for a in state["alive"]))
        if key not in self._legal:
            self._legal[key] = self._legal_cells(cid, state)
        return self._legal[key]

    def _legal_cells(self, cid, state):
        flags = self.cards[cid]["flags"]
        fp = self.cards[cid]["footprint"]
        alive = state["alive"]
        out = np.zeros(GRID_CELLS, dtype=bool)
        for cell in range(GRID_CELLS):
            ex, ey = cell_to_ego(cell)
            if (flags & F_ANYWHERE) and (flags & F_SPELL):
                out[cell] = True
                continue
            towers = [TOWERS[k] for k, a in zip(TOWER_ORDER, alive) if a]
            if flags & F_ANYWHERE:      # Miner
                out[cell] = not any(_overlaps(ex, ey, 1.0, tx, ty, ts) for tx, ty, ts in towers)
                continue
            in_terr = ey < RIVER_Y0 + 0.5
            if not in_terr and RIVER_Y1 - 0.5 <= ey <= 22.0:
                if ex <= ARENA_W * 0.5 + 0.01 and not alive[3]:
                    in_terr = True
                if ex >= ARENA_W * 0.5 - 0.01 and not alive[4]:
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
        Returns (obs float32[1750], mask bool[577])."""
        t = float(state["match_time"])
        elixir = float(state["elixir"])
        hp, alive = state["hp"], state["alive"]
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.belief = min(MAX_ELIXIR, self.belief + elixir_rate(t) * dt)
        self.overflow = self.overflow + dt if elixir >= MAX_ELIXIR - 0.05 else 0.0
        self.pending = [p for p in self.pending if p[0] > t]

        obs = np.zeros(OBS_SIZE, dtype=np.float32)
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
            for c in range(40):
                if rev[c]:
                    obs[o + c] = 1.0 - 0.1875 * float(cdist[c])
        o += 40                                  # opponent card tracker

        grid = obs[o:o + GRID_CELLS * 8].reshape(8, GRID_CELLS)
        for _, ex, ey in self.pending:           # our pending plays, channel 7
            gx = min(int(ex / (ARENA_W / GRID_X)), GRID_X - 1)
            gy = min(int(ey / (ARENA_H / GRID_Y)), GRID_Y - 1)
            grid[7, gy * GRID_X + gx] += 0.25
        ents_slice = obs[o + GRID_CELLS * 8:o + GRID_CELLS * 8 + 2 * 16 * 14]
        units = state.get("units")
        spells = state.get("spells")
        if units or spells:
            from units import encode_units_to_obs
            ugrid, uents = encode_units_to_obs(units or [], spells or [], specs=self.specs,
                                               scale=self.scale)
            grid[:7] += ugrid[:7]
            grid[7] += ugrid[7]
            ents_slice[:] = uents.reshape(-1)
        o += GRID_CELLS * 8
        o += 2 * 16 * 14
        assert o == OBS_SIZE

        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[0] = True
        for s, cid in enumerate(cids):
            if cid is None or elixir + 1e-4 < self.cards[cid]["cost"]:
                continue
            mask[1 + s * GRID_CELLS:1 + (s + 1) * GRID_CELLS] = self.legal_cells(cid, state)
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

    _SPAWNED_FROM = {
        "skeletons": "tombstone",
        "spear_goblins": "goblin_hut",
        "goblin_brawler": "goblin_cage",
    }
    _SPAWN_ONLY = {"goblin_brawler", "golemite", "lava_pup"}

    def __init__(self, cards=None, min_stable_frames=2):
        self.cards = cards if cards is not None else load_specs()["cards"]
        self.min_stable_frames = int(min_stable_frames)
        self.reset()

    def reset(self):
        self.belief_lo = STARTING_ELIXIR
        self.belief_hi = STARTING_ELIXIR
        self.last_t = None
        self.opp_revealed = [False] * 40
        self.opp_cycle_dist = [0] * 40
        self.revealed_names = []
        self.play_count = 0
        self._processed_tracks = set()
        self._track_first_seen = {}   # tid -> (t, x, y)
        self._track_card_streak = {}  # tid -> (last_card, count)
        self._recent_plays = []       # (t, card_name, x, y)
        self._recent_spells = {}      # spell_name -> last_t
        self._spawners = {}           # spawner_card -> [(last_seen_t, x, y)]

    def _card_cost_and_cid(self, card_name):
        from units import NON_SIM_CARD_SPECS
        cid = CARD_IDS.get(card_name)
        if cid is not None:
            return float(self.cards[cid]["cost"]), cid
        if card_name in NON_SIM_CARD_SPECS:
            _, cost, _, proxy = NON_SIM_CARD_SPECS[card_name]
            return float(cost), CARD_IDS.get(proxy)
        return None, None

    def _record_play(self, t, card_name, x, y):
        cost, cid = self._card_cost_and_cid(card_name)
        if cost is None or cost <= 0.0:
            return
        self.belief_lo = max(0.0, self.belief_lo - cost)
        self.belief_hi = max(0.0, self.belief_hi - cost)
        for c in range(40):
            if self.opp_cycle_dist[c] > 0:
                self.opp_cycle_dist[c] -= 1
        if cid is not None and 0 <= cid < 40:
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
            if u.card in ("tombstone", "goblin_hut", "goblin_cage"):
                self._spawners.setdefault(u.card, []).append((t, u.x, u.y))

        for u in units or ():
            if u.owner != "enemy" or u.source == "predicted":
                continue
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

            # 0. Spawn-only tokens (e.g. Goblin Brawler from Goblin Cage) never cost extra elixir
            if u.card in self._SPAWN_ONLY:
                continue

            # 1. Exclude spawner-generated troops (Tombstone->Skeletons, Hut->Spear Goblins, Cage->Brawler)
            parent_spawner = self._SPAWNED_FROM.get(u.card)
            if parent_spawner and any(
                np.hypot(x0 - sx, y0 - sy) <= 4.5 for _, sx, sy in self._spawners.get(parent_spawner, ())
            ):
                continue

            # 2. Merge swarm units of the same card deployed together into one card play
            if any(
                pc == u.card and (t - pt) <= 2.4 and np.hypot(x0 - px, y0 - py) <= 5.2
                for pt, pc, px, py in self._recent_plays
            ):
                continue

            self._record_play(t, u.card, x0, y0)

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
