"""Run the clash26 policy on a live match in MuMu.

    python3 deploy/clash26/play.py --dry            # perceive + decide, never touch
    python3 deploy/clash26/play.py --live           # also send the chosen plays

Every 0.25 s (the sim's policy step): grab the newest stream frame, read elixir / timer /
towers / hand, build the observation and mask, sample the policy (as in training), and in
--live mode swipe the chosen card. Annotated frames and a JSONL log go to out/play_<time>/.
Units and spells on the board come from units.UnitDetector; our own units get their card
from the plays we sent (AllyCards), so their HP is encoded on the sim's absolute scale.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import nav  # noqa: E402
import perception as P  # noqa: E402
from device import Device  # noqa: E402
from obs import CARD_IDS, ObsBuilder, OpponentTracker, elixir_rate, obs_size, OBS_TAIL_V46  # noqa: E402
from perception import load_specs  # noqa: E402
from policy import load_policy  # noqa: E402
from units import CARD_TO_CLASS, SPELL_CARD_SET, UnitDetector, draw_detections  # noqa: E402

DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/clash26/1795750504725/0000000999817216.bin")
STEP = 0.25


class PlayCorrection:
    """Apply our own plays to the perceived state until the screen catches up.

    In the sim a play takes the elixir and refills the slot with the "next" card at once.
    On screen both show up ~0.5-1 s later, so without this the policy keeps seeing the
    card and the elixir it just spent and repeats the play 2-3 times. For HOLD seconds
    after each play: elixir is capped at (elixir at play - cost + regen since), and a slot
    still showing the played card shows the card that refills it (the "next" at play time).

    In live play (`reconcile()` + `mask_pending()`):
      - Locks a played slot in the action mask until the old card actually leaves and the
        refill card finishes sliding in, plus a global MIN_PLAY_GAP so two ADB touch
        sequences never collide.
      - Confirms each play once the slot changes or perceived elixir drops; if neither
        happens within CONFIRM_TIMEOUT s, marks the play dropped and rolls back the
        optimistic elixir/hand/pending/AllyCards state.
    """
    HOLD = 1.25
    CONFIRM_TIMEOUT = 1.50
    MIN_PLAY_GAP = 0.40
    SLOT_SETTLE = 0.25

    def __init__(self, cards):
        self.cards = cards
        self.reset()

    def reset(self):
        self.plays = []
        self.last_play_wall = -1e9
        self.sent_count = 0
        self.confirmed_count = 0
        self.dropped_count = 0
        self._reconciling = False
        self._prev_perc_el = None
        self._prev_match_t = None

    def note(self, wall, state, slot, cell=None, perceived_elixir=None):
        card = state["hand"][slot]
        cost = self.cards[CARD_IDS[card]]["cost"]
        el_base = float(state["elixir"]) if perceived_elixir is None else float(perceived_elixir)
        self.plays.append({
            "wall": wall,
            "t": state["match_time"],
            "slot": slot,
            "cell": cell,
            "card": card,
            "cost": float(cost),
            "refill": state["next"],
            "elixir": max(0.0, state["elixir"] - cost),
            "el_base": el_base,
            "el_credit": 0.0,
            "confirmed": False,
            "el_dropped": False,
            "card_left": False,
            "seen_card": False,
            "none_ticks": 0,
            "refilled_wall": None,
        })
        self.last_play_wall = wall
        self.sent_count += 1

    def reconcile(self, wall, match_time, perceived, builder=None, ally_cards=None):
        """Compare pending plays against raw screen perception; confirm or roll back drops."""
        self._reconciling = True
        events = []
        perc_el = float(perceived["elixir"])
        perc_hand = perceived["hand"]

        tick_drop = 0.0
        if self._prev_perc_el is not None and self._prev_match_t is not None:
            # Use exact wall-clock dt (match_time is quantized to whole seconds by DigitReader!).
            dt_w = max(0.0, wall - self._prev_match_t)
            expected = min(10.0, self._prev_perc_el + elixir_rate(match_time) * dt_w)
            raw_drop = max(0.0, expected - perc_el)
            # Require actual downward bar movement (or spending from near-full cap) so
            # slight read_elixir jitter during double/triple regen never fakes a drop.
            if perc_el <= self._prev_perc_el - 0.25 or (self._prev_perc_el >= 9.3 and raw_drop >= 0.55):
                tick_drop = raw_drop

        # 1. Per-slot hand-change detection (never cross-talks across slots).
        #    Ignore if the slot was already showing a DIFFERENT card when sent (only count
        #    transitions away from p["card"] after seeing p["card"], or explicit refill).
        for p in self.plays:
            ph = perc_hand[p["slot"]]
            if ph == p["card"]:
                p["seen_card"] = True
            elif ph is not None:
                if p["seen_card"] or (wall - p["wall"]) >= 0.45:
                    p["card_left"] = True
                    if p["refilled_wall"] is None:
                        p["refilled_wall"] = wall
            else:
                # ph is None (refill animation). Only attribute to this play if we actually
                # observed p["card"] in this slot (or no older play owns this slot).
                older_same_slot = any(
                    q is not p and q["slot"] == p["slot"] and q["wall"] < p["wall"]
                    for q in self.plays
                )
                if not older_same_slot and (wall - p["wall"]) >= 0.20:
                    p["none_ticks"] += 1
                    p["card_left"] = True

        # 2. Attribute any real screen elixir drop: prefer plays whose card already left,
        #    then FIFO among remaining un-dropped plays.
        #    Ignore 1-frame 0.00 screen-fade glitches if expected post-play elixir > 1.5.
        newly_dropped = []
        if tick_drop >= 0.45:
            rem = tick_drop
            undropped = [p for p in self.plays if not p["el_dropped"]]
            order = [p for p in undropped if p["card_left"]] + [p for p in undropped if not p["card_left"]]
            for p in order:
                if rem <= 0.10:
                    break
                if perc_el <= 0.02 and (p["el_base"] - p["cost"]) > 1.5 and not p["card_left"]:
                    continue
                need = max(0.0, p["cost"] - p["el_credit"])
                take = min(rem, need)
                p["el_credit"] += take
                rem -= take
                if p["el_credit"] >= max(0.55, p["cost"] - 0.85):
                    p["el_dropped"] = True
                    newly_dropped.append(p)

        # Whenever an earlier play's elixir drops on screen, adjust el_base of any still-undropped
        # play that was sent BEFORE that drop so cumulative fallback never double-counts it!
        for q in newly_dropped:
            for p in self.plays:
                if p is not q and not p["el_dropped"]:
                    p["el_base"] = max(0.0, p["el_base"] - q["cost"])

        # Single-play cumulative fallback (handles small multi-frame bar animations).
        # Uses exact wall-clock regen AND requires perc_el to actually fall below el_base
        # (unless capped near 10.0) so quantized regen never falsely confirms a 1-cost card!
        undropped = [p for p in self.plays if not p["el_dropped"]]
        if len(undropped) == 1:
            p = undropped[0]
            if not (perc_el <= 0.02 and (p["el_base"] - p["cost"]) > 1.5 and not p["card_left"]):
                dt_w = max(0.0, wall - p["wall"])
                regen = elixir_rate(match_time) * dt_w
                cum_drop = min(10.0, p["el_base"] + regen) - perc_el
                actually_fell = (perc_el <= p["el_base"] - 0.35) or (p["el_base"] >= 9.3 and perc_el <= 9.5)
                if actually_fell and cum_drop >= max(0.55, p["cost"] - 0.85):
                    p["el_dropped"] = True

        # 3. Confirm newly confirmed plays, retire settled plays, roll back timed-out drops.
        kept = []
        for p in self.plays:
            age = wall - p["wall"]
            if not p["confirmed"] and (p["el_dropped"] or p["card_left"]):
                p["confirmed"] = True
                self.confirmed_count += 1
                via = "both" if (p["el_dropped"] and p["card_left"]) else (
                    "elixir" if p["el_dropped"] else "hand")
                events.append({
                    "status": "confirmed", "slot": p["slot"], "card": p["card"],
                    "cell": p["cell"], "latency": round(age, 3), "via": via,
                })

            if p["confirmed"]:
                ph = perc_hand[p["slot"]]
                refilled = (ph is not None and ph != p["card"]
                            and p["refilled_wall"] is not None
                            and (wall - p["refilled_wall"]) >= self.SLOT_SETTLE)
                done_el = p["el_dropped"] or age >= self.HOLD
                if done_el and (refilled or age >= self.HOLD):
                    continue
                if age < max(self.HOLD, 2.0):
                    kept.append(p)
            else:
                if age >= self.CONFIRM_TIMEOUT:
                    self.dropped_count += 1
                    if builder is not None:
                        builder.cancel_play(p["t"], p["cell"], card=p["card"])
                    if ally_cards is not None:
                        ally_cards.cancel_play(p["wall"], p["card"], p["cell"])
                    events.append({
                        "status": "dropped", "slot": p["slot"], "card": p["card"],
                        "cell": p["cell"], "latency": round(age, 3),
                    })
                else:
                    kept.append(p)

        self.plays = kept
        self._prev_perc_el = perc_el
        self._prev_match_t = float(wall)
        return events

    def apply(self, wall, state):
        if not self._reconciling:
            self.plays = [p for p in self.plays if wall - p["wall"] < self.HOLD]
        for p in self.plays:
            if not p["el_dropped"]:
                regen = elixir_rate(state["match_time"]) * max(0.0, state["match_time"] - p["t"])
                state["elixir"] = min(state["elixir"], min(10.0, p["elixir"] + regen))
            cur = state["hand"][p["slot"]]
            if cur == p["card"] or (p["confirmed"] and cur is None):
                state["hand"][p["slot"]] = p["refill"]
                if state["next"] == p["refill"]:     # the new "next" is not known yet
                    state["next"] = None
        return state

    def mask_pending(self, wall, mask, perceived_hand):
        """Block playing a slot that hasn't finished refilling, and enforce MIN_PLAY_GAP."""
        if wall - self.last_play_wall < self.MIN_PLAY_GAP:
            mask[1:] = False
            return mask
        for p in self.plays:
            s = p["slot"]
            ph = perceived_hand[s]
            settling = (p["refilled_wall"] is not None
                        and (wall - p["refilled_wall"]) < self.SLOT_SETTLE)
            if (not p["confirmed"]) or ph == p["card"] or ph is None or settling:
                mask[1 + s * L.GRID_CELLS:1 + (s + 1) * L.GRID_CELLS] = False
        return mask


class AllyCards:
    """Name our own units after the plays we sent.

    A new ally track that shows up within WINDOW s of one of our plays and within RADIUS
    tiles of its cell is that card. Only tracks first seen after the play are named, and a
    play names at most as many tracks as the card has units (Giant 1, Archers 2, Minions 3):
    before, every ally track near a play took its name, and one Giant play turned five
    nearby tracks into "giant" (Training Camp, 2026-11-28). Tracks keep the name for as
    long as the detector keeps their id.
    """
    WINDOW = 3.5
    RADIUS = 2.5
    BORN_SLACK = 0.3    # s: a track first seen this long before the play still counts

    def __init__(self, deck=None, counts=None):
        # Our units can only be cards of our deck: a detector guess outside it (prototypes
        # from older decks) is dropped, so it cannot put a wrong HP scale into the grid.
        self.deck = set(deck) if deck else None
        self.counts = dict(counts or {})     # card name -> units per play (default 1)
        self.reset()

    def reset(self):
        self.plays = []        # [wall time, card, ego x, ego y, names left]
        self.by_track = {}
        self.first_seen = {}   # track id -> wall time first seen

    def note(self, wall, card, cell):
        if not card or card in SPELL_CARD_SET:
            return
        from obs import cell_to_ego
        x, y = cell_to_ego(cell)
        self.plays.append([wall, card, x, y, self.counts.get(card, 1)])

    def cancel_play(self, wall, card, cell):
        """Remove a dropped play so it cannot misname nearby ally tracks."""
        if cell is None:
            return False
        from obs import cell_to_ego
        x, y = cell_to_ego(cell)
        for i, (pw, pcard, px, py, _) in enumerate(self.plays):
            if pcard == card and abs(pw - wall) < 0.05 and abs(px - x) < 1e-3 and abs(py - y) < 1e-3:
                self.plays.pop(i)
                return True
        return False

    def play_points(self, wall):
        """(time, ego x, ego y, units) of the recent troop plays, for UnitDetector.detect()."""
        return [(p[0], p[2], p[3], self.counts.get(p[1], 1)) for p in self.plays
                if wall - p[0] < self.WINDOW]

    def apply(self, wall, units):
        self.plays = [p for p in self.plays if wall - p[0] < self.WINDOW]
        for u in units:
            if u.owner != "ally":
                continue
            born = self.first_seen.setdefault(u.id, wall)
            if self.deck is not None and u.card not in self.deck:
                u.card = None
            if u.id in self.by_track:
                u.card = self.by_track[u.id]
            else:
                # Prefer our own recorded plays over the visual prototype guess (ground truth!),
                # but only plays this track appeared after and that still have units to name.
                near = [(np.hypot(u.x - p[2], u.y - p[3]), k) for k, p in enumerate(self.plays)
                        if p[4] > 0 and born >= p[0] - self.BORN_SLACK]
                near = [d for d in near if d[0] < self.RADIUS]
                if near:
                    p = self.plays[min(near)[1]]
                    p[4] -= 1
                    u.card = p[1]
                    self.by_track[u.id] = u.card
                elif u.card:
                    self.by_track[u.id] = u.card
            if u.card and u.card in CARD_TO_CLASS:
                u.unit_class = CARD_TO_CLASS[u.card]
        return units


def unit_counts(builder):
    """Units per play for every card name (count feature of the sim specs, sem[14] * 6)."""
    return {name: max(1, int(round(builder.cards[cid]["sem"][14] * 6)))
            for name, cid in CARD_IDS.items() if cid < len(builder.cards)}


def deck_card_names(builder, deck_id):
    """Template names of the cards in sim deck `deck_id` (all aliases of each card id)."""
    ids = set(builder.specs["decks"][deck_id]["cards"])
    return [name for name, cid in CARD_IDS.items() if cid in ids]


def annotate(frame, calib, state, action, value, mask, step):
    big = cv2.resize(frame, (450, 1000))
    out = L.draw_overlay(big, calib, mask=mask, action=action if action else None,
                         label=" ")
    d = L.decode_action(action)
    txt = "WAIT" if d is None else f"slot {d[0]} ({state['hand'][d[0]]}) -> cell {d[1]}"
    opp = state.get("opp_state")
    opp_txt = f" opp={opp['belief_hi']:.1f}({opp['rev_cnt']}/8)" if opp else ""
    lines = [f"step {step} t={state['match_time']:.0f}s el={state['elixir']:.1f}{opp_txt} V={value:+.2f}",
             f"hand {[h or '?' for h in state['hand']]} next {state['next']}",
             "towers " + " ".join(f"{h:.2f}" if a else "X" for h, a in zip(state['hp'], state['alive'])),
             f"action: {txt}"]
    for i, s in enumerate(lines):
        cv2.putText(out, s, (6, 62 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3)
        cv2.putText(out, s, (6, 62 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--deck-id", type=int, default=9, help="sim deck id fed to the policy (9 = GIANTBEAT)")
    ap.add_argument("--levels", choices=("none", "user"), default="none",
                    help="card/tower levels the checkpoint was trained with: none = Lv 11 "
                         "(older checkpoints), user = the sim's p0_level -1 profile "
                         "(G4/M4/S2/Arw4/Arc3/V5/Min1/FB4, towers 4)")
    ap.add_argument("--opp-level", type=int, default=None,
                    help="opponent card level used to scale enemy unit HP (default: 11 with "
                         "--levels none, 4 with --levels user = Training Camp)")
    ap.add_argument("--opp-tower-level", type=int, default=None,
                    help="opponent tower level (default: same as ours)")
    # A match with overtime runs past 300 s of wall time (intro, 3:00, up to 2:00 of overtime);
    # the loop also ends on its own once the battle timer is gone. The old 200 s default
    # stopped playing in the middle of overtime.
    ap.add_argument("--seconds", type=float, default=360)
    ap.add_argument("--start-training", action="store_true",
                    help="start a Training Camp match once everything is loaded, so the policy "
                         "plays from the first second (never a ranked match)")
    ap.add_argument("--save-every", type=int, default=2, help="save every Nth annotated step")
    ap.add_argument("--save-raw", action="store_true",
                    help="also save every raw frame (raw/NNNN.png, step numbers as in log.jsonl) "
                         "so perception can be replayed offline with our plays")
    ap.add_argument("--play-mode", choices=("tap", "swipe"), default=None,
                    help="input method for playing cards (default: calib.json play_mode = tap)")
    ap.add_argument("--tap-delay-ms", type=int, default=None,
                    help="pause in ms between tapping the card and tapping the arena cell")
    ap.add_argument("--swipe-ms", type=int, default=None,
                    help="swipe duration in ms when --play-mode swipe is used")
    ap.add_argument("--greedy", action="store_true",
                    help="argmax instead of sampling. v2 checkpoints under-play with it (play "
                         "probability spread over hundreds of cells, 'wait' is one); v3 uses "
                         "the two-stage wait rule, v4 the best card then its best tile")
    args = ap.parse_args()
    if args.live and not args.start_training:
        # The bot plays Training Camp only, never a ranked match against people: --live never
        # joins a battle already on screen, it always starts its own Training Camp match.
        ap.error("--live plays only Training Camp: add --start-training (it starts the match "
                 "from the main menu itself)")
    np.seterr(all="ignore")

    calib = L.load_calib()
    play_mode = args.play_mode or calib.get("play_mode", "tap")
    tap_delay_ms = calib.get("tap_delay_ms", 90) if args.tap_delay_ms is None else args.tap_delay_ms
    swipe_ms = calib.get("swipe_ms", 220) if args.swipe_ms is None else args.swipe_ms

    policy = load_policy(args.ckpt)
    L.set_grid(*policy.grid)            # 9x16 up to v3, 18x32 (1 tile) from v4
    # The checkpoint's input size says which sim version it was trained on: 1750 = 40 cards
    # (specs_obs1750.json), otherwise the current clash26.h (specs.json).
    specs = load_specs()
    if getattr(policy, "obs_layout", "") == "v44":
        specs = load_specs(os.path.join(HERE, "specs_v44.json"))     # 109 cards
    elif getattr(policy, "obs_layout", "") == "v46":
        specs = load_specs(os.path.join(HERE, "specs_v46.json"))     # 109 cards + own cycle
    elif policy.obs_size != obs_size(specs["num_cards"]):
        old = os.path.join(HERE, "specs_obs1750.json")
        specs = json.load(open(old))
    tail = OBS_TAIL_V46 if specs.get("layout") == "v46" else 0
    assert policy.obs_size == obs_size(specs["num_cards"], specs.get("obs_global", 18), tail), \
        f"checkpoint expects obs {policy.obs_size}; no specs file matches"
    print(f"checkpoint obs {policy.obs_size}: {specs['num_cards']} cards, {specs['num_decks']} decks, "
          f"{type(policy).__name__} grid {L.GRID_X}x{L.GRID_Y}")
    opp_level = args.opp_level or (4 if args.levels == "user" else 11)
    builder = ObsBuilder(deck_id=args.deck_id, specs=specs, levels=None if args.levels == "none" else "user",
                         opp_level=opp_level, opp_tower_level=args.opp_tower_level)
    print(f"levels: ours={args.levels} opp cards Lv {opp_level} "
          f"towers ours={builder.my_tower_max} opp={builder.opp_tower_max}")
    opp_tracker = OpponentTracker(builder.cards)
    correction = PlayCorrection(builder.cards)
    detector = UnitDetector()
    ally_cards = AllyCards(deck=deck_card_names(builder, args.deck_id), counts=unit_counts(builder))
    hands = P.HandTracker(calib)
    towers = P.TowerTracker()
    digits = P.DigitReader()
    dev = Device()
    st = dev.stream(scale=0.5)
    st.latest()
    if args.start_training:
        # Everything is loaded: start Training Camp now, so no seconds are lost to start-up.
        frame0, _ = st.latest()
        state0 = nav.screen_state(frame0)
        if state0 not in ("menu", "results", "other_tab"):
            # Only navigate from screens we recognise (never tap blindly on, e.g., a
            # ranked results screen with "Play Again").
            print(f"--start-training: screen is '{state0}', not the main menu; doing nothing")
            st.close()
            dev.close()
            return
        if state0 == "results":
            dev.tap(int(0.5 * dev.width), int(0.825 * dev.height))
            time.sleep(4)
        if not nav.start_training(dev):
            print("could not start Training Camp")
            st.close()
            dev.close()
            return
        print("Training Camp match started")

    out_dir = os.path.join(HERE, "out", time.strftime("play_%H%M%S"))
    os.makedirs(out_dir)
    if args.save_raw:
        os.makedirs(os.path.join(out_dir, "raw"))
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    t0 = time.time()
    last_secs, last_secs_t, lost = None, None, 0
    overtime = False
    step = 0
    while time.time() - t0 < args.seconds:
        tick = time.time()
        frame, _ = st.latest()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        secs = digits.seconds_left(frame, hsv)
        if secs is None and last_secs is not None and digits.timer_visible(frame, hsv) \
                and last_secs - (tick - last_secs_t) > -3.0:
            # Red digits (last 30 s of regulation / overtime): the clock is on screen but our
            # white digit templates cannot read it. Keep counting down from the last reading
            # so the battle goes on and the 0:00 -> 2:00 overtime switch is still seen.
            lost = 0
            secs = max(0.0, last_secs - (tick - last_secs_t))
            last_secs, last_secs_t = secs, tick
        elif secs is None:
            lost += 1
            if lost * STEP > 3.0 and last_secs is not None:
                print("timer gone for 3 s: match over")
                break
            if last_secs is None:
                time.sleep(STEP)
                continue
            secs = last_secs - (tick - last_secs_t)          # extrapolate briefly
        else:
            lost = 0
            if last_secs is None:
                policy.reset()
                builder.reset()
                opp_tracker.reset()
                correction.reset()
                detector.reset()
                ally_cards.reset()
            # Overtime: the clock restarts at 2:00 ("Overtime") after regulation hits 0:00. The
            # first overtime frame was once read as 3:00 (match_time 0 for a step): cap it.
            if last_secs is not None and last_secs < 15 and secs > 120:
                secs = 120
            if last_secs is not None and not overtime and last_secs < 15 and secs > last_secs + 60:
                overtime = True
                print("overtime")
            last_secs, last_secs_t = secs, tick
        hand, nxt = hands.update(frame)
        det = detector.detect(frame, t=tick, ally_plays=ally_cards.play_points(tick))
        units = ally_cards.apply(tick, det.units)
        match_time = float(np.clip((300.0 - secs) if overtime else (180.0 - secs), 0.0, 300.0))
        opp_state = opp_tracker.update(match_time, units, det.spells)
        if opp_state["rev_cnt"] >= 8:
            detector.set_opponent_deck(opp_state["deck_names"])
        state = {
            # Sim time: 180 s of regulation, then up to 120 s of overtime (MAX_TIME 300).
            "match_time": match_time,
            "elixir": P.read_elixir(frame, hsv),
            "hp": towers.update(P.read_tower_bars(frame, hsv)),
            "alive": list(towers.alive),
            "hand": list(hand), "next": nxt,
            "units": units, "spells": det.spells,
            "opp_state": opp_state,
        }
        perceived = {"elixir": state["elixir"], "hand": list(hand), "next": nxt}
        play_events = correction.reconcile(tick, match_time, perceived,
                                           builder=builder, ally_cards=ally_cards)
        for ev in play_events:
            if ev["status"] == "dropped":
                print(f"t={match_time:5.1f} [DROP] slot {ev['slot']} ({ev['card']}) -> cell {ev['cell']} "
                      f"did not enter after {ev['latency']:.2f}s (rolled back)")
        state = correction.apply(tick, state)
        obs, mask = builder.build(state)
        if args.live:
            mask = correction.mask_pending(tick, mask, perceived["hand"])
        action, value, _ = policy.act(obs, mask, greedy=args.greedy)
        sent = False
        # Only touch on a battle screen: never on results or menus, even while the timer
        # is being extrapolated.
        if args.live and action != 0 and nav.screen_state(frame) == "battle":
            (x1, y1), (x2, y2) = L.action_to_swipe(action, dev.width, dev.height, calib)
            if play_mode == "tap":
                dev.tap_play(x1, y1, x2, y2, delay_ms=tap_delay_ms)
            else:
                dev.swipe(x1, y1, x2, y2, swipe_ms)
            slot, cell = L.decode_action(action)
            card = state["hand"][slot]
            builder.note_play(state["match_time"], cell, card=card)
            correction.note(tick, state, slot, cell=cell, perceived_elixir=perceived["elixir"])
            ally_cards.note(tick, card, cell)
            sent = True
        log.write(json.dumps({"step": step, "wall": round(tick - t0, 3),
                              **{k: v for k, v in state.items() if k not in ("units", "spells", "opp_state")},
                              "opp_elixir": opp_state["belief_hi"],
                              "opp_revealed": opp_state["deck_names"],
                              "units": [u.to_dict() for u in units],
                              "spells": [sp.to_dict() for sp in det.spells],
                              "perceived": perceived,
                              "action": action, "value": round(value, 4), "sent": sent,
                              "play_events": play_events,
                              "legal": int(mask.sum())}) + "\n")
        if args.save_raw:
            cv2.imwrite(os.path.join(out_dir, "raw", f"{step:04d}.png"), frame,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if step % args.save_every == 0 or action != 0:
            cv2.imwrite(os.path.join(out_dir, f"{step:04d}.png"),
                        annotate(draw_detections(frame, det, calib), calib, state, action,
                                 value, mask, step))
        if action != 0:
            d = L.decode_action(action)
            print(f"t={state['match_time']:5.1f} el={state['elixir']:4.1f} "
                  f"{'PLAY' if sent else 'would play'} {state['hand'][d[0]]} -> cell {d[1]} "
                  f"(x {L.cell_to_ego(d[1])[0]:.1f}, y {L.cell_to_ego(d[1])[1]:.1f}) V={value:+.2f}")
        step += 1
        time.sleep(max(0.0, STEP - (time.time() - tick)))
    log.close()
    st.close()
    dev.close()
    s_tot = correction.sent_count
    c_tot = correction.confirmed_count
    d_tot = correction.dropped_count
    pct = (100.0 * c_tot / s_tot) if s_tot else 0.0
    print(f"{step} steps, frames + log in {out_dir}")
    if args.live:
        print(f"execution ({play_mode}): sent={s_tot} confirmed={c_tot} ({pct:.1f}%) dropped={d_tot}")


if __name__ == "__main__":
    main()
