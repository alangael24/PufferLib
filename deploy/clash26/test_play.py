"""Offline verification suite for play execution, PlayCorrection rollback, and AllyCards.

Tests:
  1. Device.tap_play emits tap(card) -> delay -> tap(cell) in order.
  2. PlayCorrection slot-locking and MIN_PLAY_GAP prevent same-slot double-plays & overlapping inputs.
  3. PlayCorrection confirms entered plays (via elixir drop and/or hand change) and clears overrides.
  4. PlayCorrection detects dropped plays after CONFIRM_TIMEOUT (1.5 s) and rolls back
     elixir/hand overrides, ObsBuilder.pending, and AllyCards.plays.
  5. Staggered multi-slot plays do NOT cross-confirm each other's elixir drops.
  6. AllyCards prioritizes recorded plays over visual prototype guesses, ignores spells, and
     syncs unit_class from the known card.
  7. Backwards compatibility with s2s.py's PlayCorrection(cards).apply()/note() API.
  8. Offline replay on real recorded play_* logs verifying drop detection & slot-lock catches.

Usage:
    python3 deploy/clash26/test_play.py
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
from device import Device  # noqa: E402
from obs import CARD_IDS, ObsBuilder, OpponentTracker  # noqa: E402
from play import AllyCards, PlayCorrection  # noqa: E402
from units import SpellDetection, UnitDetection, encode_units_to_obs  # noqa: E402


def _make_state(t=30.0, elixir=9.0, hand=None, nxt="fireball"):
    return {
        "match_time": t,
        "elixir": elixir,
        "hp": [1.0] * 6,
        "alive": [True] * 6,
        "hand": list(hand or ["giant", "valkyrie", "archers", "arrows"]),
        "next": nxt,
    }


def test_device_tap_play():
    dev = object.__new__(Device)
    buf = io.StringIO()

    class _FakeShell:
        stdin = buf

    dev._shell = _FakeShell()
    t0 = time.perf_counter()
    dev.tap_play(615.8, 1800.2, 540.1, 1210.9, delay_ms=40)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    lines = buf.getvalue().strip().splitlines()
    assert lines == ["input tap 615 1800", "input tap 540 1210"], lines
    assert dt_ms >= 35.0, f"Expected >=35ms delay, got {dt_ms:.1f}ms"
    print(f"[PASS] Device.tap_play: {lines} ({dt_ms:.1f} ms)")


def test_play_correction_confirm_and_slot_lock():
    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)

    st = _make_state(t=30.0, elixir=9.0)
    # Send archers (slot 2, cost 3) at wall=10.0
    corr.note(10.0, st, slot=2, cell=41, perceived_elixir=9.0)
    builder.note_play(30.0, 41)

    # At wall=10.25 (< MIN_PLAY_GAP=0.40): ALL play actions must be masked out!
    st1 = _make_state(t=30.25, elixir=9.09)
    perc1 = {"elixir": 9.09, "hand": list(st1["hand"]), "next": st1["next"]}
    evs = corr.reconcile(10.25, 30.25, perc1, builder=builder)
    assert evs == [], evs
    st1 = corr.apply(10.25, st1)
    assert abs(st1["elixir"] - (6.0 + 0.25 * (10.0 / 28.0))) < 0.05, st1["elixir"]
    assert st1["hand"][2] == "fireball", st1["hand"]
    _, mask1 = builder.build(st1)
    mask1 = corr.mask_pending(10.25, mask1, perc1["hand"])
    assert mask1[0] and not mask1[1:].any(), "MIN_PLAY_GAP should block all plays at +0.25s"

    # At wall=10.50 (> MIN_PLAY_GAP, still unrefilled): slot 2 locked, slot 0 unlocked!
    st2 = _make_state(t=30.50, elixir=9.18)
    perc2 = {"elixir": 9.18, "hand": list(st2["hand"]), "next": st2["next"]}
    corr.reconcile(10.50, 30.50, perc2, builder=builder)
    st2 = corr.apply(10.50, st2)
    _, mask2 = builder.build(st2)
    mask2 = corr.mask_pending(10.50, mask2, perc2["hand"])
    assert not mask2[1 + 2 * L.GRID_CELLS:1 + 3 * L.GRID_CELLS].any(), "Unrefilled slot 2 must stay masked!"
    assert mask2[1 + 0 * L.GRID_CELLS:1 + 1 * L.GRID_CELLS].any(), "Other affordable slots should be playable!"

    # At wall=10.75: game registers play! Elixir drops to 6.2 and hand[2] switches to fireball
    perc3 = {"elixir": 6.2, "hand": ["giant", "valkyrie", "fireball", "arrows"], "next": "minions"}
    evs3 = corr.reconcile(10.75, 30.75, perc3, builder=builder)
    assert len(evs3) == 1 and evs3[0]["status"] == "confirmed", evs3
    assert corr.confirmed_count == 1 and corr.dropped_count == 0

    # At wall=11.05 (> SLOT_SETTLE after refill): slot 2 unlocks cleanly!
    st4 = _make_state(t=31.05, elixir=6.3, hand=perc3["hand"], nxt="minions")
    corr.reconcile(11.05, 31.05, {"elixir": 6.3, "hand": list(perc3["hand"]), "next": "minions"}, builder=builder)
    st4 = corr.apply(11.05, st4)
    _, mask4 = builder.build(st4)
    mask4 = corr.mask_pending(11.05, mask4, perc3["hand"])
    assert mask4[1 + 2 * L.GRID_CELLS:1 + 3 * L.GRID_CELLS].any(), "Refilled slot 2 should unlock after settle!"
    assert len(corr.plays) == 0, f"Settled confirmed play should retire, got {corr.plays}"
    print("[PASS] PlayCorrection confirm, MIN_PLAY_GAP, and per-slot refill lock")


def test_play_correction_drop_rollback():
    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)
    ally = AllyCards(deck=["giant", "valkyrie", "archers", "arrows", "fireball", "musketeer", "minions", "skeletons"])

    st = _make_state(t=25.0, elixir=9.0)
    corr.note(20.0, st, slot=2, cell=41, perceived_elixir=9.0)
    builder.note_play(25.0, 41, deploy_delay=2.0)
    ally.note(20.0, "archers", 41)
    assert len(builder.pending) == 1 and len(ally.plays) == 1

    # Simulate 5 ticks (1.25 s) where play NEVER enters: elixir rises to 9.45, hand[2] stays archers
    for k in range(1, 6):
        dt = 0.25 * k
        el = min(10.0, 9.0 + dt * (10.0 / 28.0))
        perc = {"elixir": el, "hand": ["giant", "valkyrie", "archers", "arrows"], "next": "fireball"}
        evs = corr.reconcile(20.0 + dt, 25.0 + dt, perc, builder=builder, ally_cards=ally)
        assert evs == [], (k, evs)

    # At +1.50 s: CONFIRM_TIMEOUT fires -> rollback everything!
    perc_end = {"elixir": 9.54, "hand": ["giant", "valkyrie", "archers", "arrows"], "next": "fireball"}
    evs = corr.reconcile(21.50, 26.50, perc_end, builder=builder, ally_cards=ally)
    assert len(evs) == 1 and evs[0]["status"] == "dropped", evs
    assert corr.dropped_count == 1 and corr.confirmed_count == 0
    assert len(corr.plays) == 0, "Dropped play must be removed from PlayCorrection"
    assert len(builder.pending) == 0, "Dropped play must be removed from ObsBuilder.pending"
    assert len(ally.plays) == 0, "Dropped play must be removed from AllyCards.plays"

    st_after = _make_state(t=26.50, elixir=9.54)
    st_after = corr.apply(21.50, st_after)
    assert abs(st_after["elixir"] - 9.54) < 1e-6, "Elixir must immediately restore to real value"
    assert st_after["hand"][2] == "archers", "Hand slot must immediately restore to real card"
    obs_after, mask_after = builder.build(st_after)
    mask_after = corr.mask_pending(21.50, mask_after, perc_end["hand"])
    assert obs_after[13] == 0.0, "Pending count feature in obs must be 0 after rollback"
    assert mask_after[1 + 2 * L.GRID_CELLS:1 + 3 * L.GRID_CELLS].any(), "Slot 2 must unlock immediately after rollback"
    print("[PASS] PlayCorrection drop detection and full rollback (elixir, hand, ObsBuilder, AllyCards)")


def test_staggered_multi_slot_no_cross_confirm():
    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)

    # Play A: slot 0 (giant, cost 5) at t=0.0
    st0 = _make_state(t=50.0, elixir=9.0)
    corr.note(0.0, st0, slot=0, cell=20, perceived_elixir=9.0)
    # Initialize _prev_perc_el at t=0.25 before play B
    corr.reconcile(0.25, 50.25, {"elixir": 9.09, "hand": list(st0["hand"]), "next": "fireball"})

    # Play B: slot 2 (archers, cost 3) at t=0.50 (while Giant hasn't dropped on screen yet!)
    st1 = _make_state(t=50.50, elixir=9.18)
    st1 = corr.apply(0.50, st1)  # corrected elixir ~ 4.18, enough for archers (3)
    corr.note(0.50, st1, slot=2, cell=41, perceived_elixir=9.18)

    # At t=0.75: ONLY Giant entered! Elixir drops by 5.0 (9.18 -> 4.25), hand[0] changes to fireball,
    # while hand[2] STILL shows archers!
    perc2 = {"elixir": 4.25, "hand": ["fireball", "valkyrie", "archers", "arrows"], "next": "minions"}
    evs2 = corr.reconcile(0.75, 50.75, perc2)
    assert len(evs2) == 1 and evs2[0]["card"] == "giant" and evs2[0]["status"] == "confirmed", evs2
    assert len([p for p in corr.plays if p["card"] == "archers" and not p["confirmed"]]) == 1, \
        "Giant's elixir drop must NOT falsely confirm Archers!"

    # Advance to t=2.05 (1.55 s after Archers): Archers still never dropped -> Archers rolls back!
    evs_drop = []
    for k in range(4, 9):
        wt = 0.25 * k
        el = min(10.0, 4.25 + (wt - 0.75) * (10.0 / 28.0))
        evs_drop.extend(corr.reconcile(wt, 50.0 + wt, {"elixir": el, "hand": list(perc2["hand"]), "next": "minions"}))
    assert any(e["card"] == "archers" and e["status"] == "dropped" for e in evs_drop), evs_drop
    assert corr.confirmed_count == 1 and corr.dropped_count == 1
    print("[PASS] Staggered multi-slot FIFO accounting (no cross-play false confirmation)")


def test_ally_cards_priority_and_class_sync():
    ally = AllyCards(deck=["giant", "valkyrie", "archers", "arrows", "fireball", "musketeer", "minions", "skeletons"])
    # Spells must be ignored
    ally.note(10.0, "arrows", 41)
    ally.note(10.0, "fireball", 41)
    assert len(ally.plays) == 0

    # Record Musketeer at cell 41 -> ego (11.0, 9.0) and Minions at cell 20 -> ego (5.0, 5.0)
    ally.note(10.0, "musketeer", 41)
    ally.note(10.2, "minions", 20)
    ex_m, ey_m = L.cell_to_ego(41)
    ex_a, ey_a = L.cell_to_ego(20)

    # Detector wrongly guessed valkyrie + air on our Musketeer, and ground on our Minions!
    u1 = UnitDetection(id=1, owner="ally", x=ex_m + 0.3, y=ey_m, hp_frac=1.0, unit_class="air", card="valkyrie")
    u2 = UnitDetection(id=2, owner="ally", x=ex_a, y=ey_a + 0.2, hp_frac=1.0, unit_class="ground", card=None)
    ally.apply(11.0, [u1, u2])
    assert u1.card == "musketeer" and u1.unit_class == "ground", (u1.card, u1.unit_class)
    assert u2.card == "minions" and u2.unit_class == "air", (u2.card, u2.unit_class)
    print("[PASS] AllyCards prioritizes recorded plays, ignores spells, and syncs unit_class")


def test_s2s_compat():
    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)
    st = _make_state(t=10.0, elixir=8.0)
    corr.note(10.0, st, 0)  # legacy 3-arg call used by s2s.py
    st2 = _make_state(t=10.25, elixir=8.09)
    st2 = corr.apply(10.25, st2)
    assert st2["elixir"] < 3.5 and st2["hand"][0] == "fireball"
    # After HOLD=1.25 s, play expires automatically without reconcile()
    st3 = _make_state(t=11.30, elixir=8.46)
    st3 = corr.apply(11.30, st3)
    assert abs(st3["elixir"] - 8.46) < 1e-6 and st3["hand"][0] == "giant"
    print("[PASS] s2s.py legacy PlayCorrection API compatibility")


def test_ally_cards_unit_cap_and_birth():
    """One Giant play names one track, and tracks seen before a play are not renamed by it
    (Training Camp 2026-11-28: one Giant play turned five nearby ally tracks into giants)."""
    from units import UnitDetection
    ally = AllyCards(deck=["giant", "archers", "skeletons"], counts={"giant": 1, "archers": 2})
    old = UnitDetection(id=1, owner="ally", x=15.0, y=13.0, hp_frac=1.0, unit_class="ground")
    ally.apply(9.0, [old])                         # already on the board before the play
    cell = 7 * L.GRID_X + 7 if L.GRID_X == 9 else 14 * L.GRID_X + 14   # ego (15, 15)
    ally.note(10.0, "giant", cell)
    new = [UnitDetection(id=10 + k, owner="ally", x=14.5 + 0.3 * k, y=14.5, hp_frac=1.0,
                         unit_class="ground") for k in range(5)]
    out = ally.apply(11.0, [old] + new)
    giants = [u.id for u in out if u.card == "giant"]
    assert giants == [10], f"one Giant play must name exactly one new track, got {giants}"
    assert out[0].card is None, "a track seen before the play must not take its name"
    ally.note(12.0, "archers", cell)
    two = [UnitDetection(id=20 + k, owner="ally", x=14.5, y=14.5 + 0.2 * k, hp_frac=1.0,
                         unit_class="ground") for k in range(3)]
    out = ally.apply(12.5, two)
    assert sum(u.card == "archers" for u in out) == 2, [u.card for u in out]
    print("[PASS] AllyCards names at most the card's unit count, only tracks born after the play")


def test_replay_recorded_matches():
    builder = ObsBuilder(deck_id=9)
    out_dir = os.path.join(HERE, "out")
    matches = ["play_110309", "play_110752", "play_120656", "play_121144", "play_124243"]
    checked = 0
    for name in matches:
        lp = os.path.join(out_dir, name, "log.jsonl")
        if not os.path.exists(lp):
            continue
        checked += 1
        corr = PlayCorrection(builder.cards)
        blocked_double = 0
        rows = [json.loads(l) for l in open(lp)]
        for r in rows:
            w = float(r["wall"])
            mt = float(r["match_time"])
            perc = r["perceived"]
            corr.reconcile(w, mt, perc)
            if r.get("sent"):
                slot, cell = L.decode_action(r["action"])
                mask = np.ones(L.NUM_ACTIONS, dtype=bool)
                corr.mask_pending(w, mask, perc["hand"])
                if not mask[1 + slot * L.GRID_CELLS + cell]:
                    blocked_double += 1
                # Replay the recorded play as sent so reconcile tracks whether it entered
                st_r = {"match_time": mt, "elixir": float(r["elixir"]),
                        "hand": list(r["hand"]), "next": r["next"]}
                if st_r["hand"][slot] in CARD_IDS:
                    corr.note(w, st_r, slot, cell=cell, perceived_elixir=perc["elixir"])
        print(f"  replay {name}: sent={corr.sent_count:2d} confirmed={corr.confirmed_count:2d} "
              f"dropped={corr.dropped_count:2d} would_block_rapid_double={blocked_double}")
        if name == "play_110309":
            assert corr.dropped_count >= 5 and blocked_double >= 8
        if name == "play_124243":
            # Step 44 archers standalone drop + 4 rapid same-slot doubles (steps 31, 436, 584, 591)
            assert corr.dropped_count >= 1, f"Expected >=1 detected drop on play_124243, got {corr.dropped_count}"
            assert blocked_double >= 4, f"Expected >=4 blocked rapid double-plays on play_124243, got {blocked_double}"
    assert checked >= 1
    print(f"[PASS] Offline replay across {checked} recorded play_* matches")


def test_no_false_confirm_on_double_elixir_clock_jump():
    """Regression test for play_124243 step 443: rising elixir during 2x clock jump must NOT confirm."""
    builder = ObsBuilder(deck_id=9)
    corr = PlayCorrection(builder.cards)
    st = _make_state(t=129.0, elixir=2.10, hand=["musketeer", "skeletons", "fireball", "arrows"])
    corr.reconcile(113.44, 129.0, {"elixir": 2.10, "hand": list(st["hand"]), "next": "giant"})
    corr.note(113.69, st, slot=1, cell=64, perceived_elixir=2.10)
    # Match timer jumps from 129 -> 131 while elixir actually RISES 2.10 -> 2.22 and card stays skeletons!
    for w, mt, el in [(113.94, 129.0, 2.10), (114.20, 130.0, 2.16), (114.56, 131.0, 2.22),
                      (114.85, 131.0, 2.40), (115.25, 131.0, 2.65)]:
        evs = corr.reconcile(w, mt, {"elixir": el, "hand": list(st["hand"]), "next": "giant"})
        if w < 115.19:
            assert evs == [], f"Should NOT confirm when elixir rose ({w}, {evs})"
        else:
            assert len(evs) == 1 and evs[0]["status"] == "dropped", evs
    assert corr.confirmed_count == 0 and corr.dropped_count == 1
    print("[PASS] No false confirm on 2x elixir clock jump when elixir rises")


def test_opponent_tracker_and_nonsim_encoding():
    builder = ObsBuilder(deck_id=9)
    opp = OpponentTracker(builder.cards)

    # Start of match (t=0): belief = 6.0, 0 revealed
    s0 = opp.update(0.0, [], [])
    assert abs(s0["belief_hi"] - 6.0) < 1e-3 and s0["rev_cnt"] == 0

    # At t=8.4s (regen +3.0 -> 9.0), opponent drops Tombstone (cost 3 -> 6.0; confirmed on 2nd frame!)
    u_tomb = UnitDetection(id=1, owner="enemy", x=9.0, y=24.0, hp_frac=1.0, unit_class="building", card="tombstone")
    opp.update(8.15, [u_tomb], [])
    s1 = opp.update(8.4, [u_tomb], [])
    assert abs(s1["belief_hi"] - 6.0) < 0.05 and s1["rev_cnt"] == 1, s1
    assert s1["revealed"][CARD_IDS["tombstone"]] and s1["cycle_dist"][CARD_IDS["tombstone"]] == 4

    # At t=9.0s: 2 Skeletons spawn RIGHT NEXT to Tombstone -> must NOT deduct elixir or reveal skeletons!
    sk1 = UnitDetection(id=2, owner="enemy", x=9.2, y=22.5, hp_frac=1.0, unit_class="ground", card="skeletons")
    sk2 = UnitDetection(id=3, owner="enemy", x=8.8, y=22.5, hp_frac=1.0, unit_class="ground", card="skeletons")
    opp.update(8.75, [u_tomb, sk1, sk2], [])
    s2 = opp.update(9.0, [u_tomb, sk1, sk2], [])
    assert s2["rev_cnt"] == 1 and not s2["revealed"][CARD_IDS["skeletons"]], s2
    assert s2["belief_hi"] > 6.1, "Tombstone skeletons must NOT deduct elixir!"

    # 1-frame transient CNN flicker must NOT pollute revealed deck or deduct elixir!
    flick = UnitDetection(id=99, owner="enemy", x=14.0, y=20.0, hp_frac=1.0, unit_class="ground", card="giant")
    opp.update(9.25, [u_tomb, flick], [])
    assert not opp.opp_revealed[CARD_IDS["giant"]], "1-frame flicker must not lock into OpponentTracker!"

    # At t=11.0s: 5 Barbarians (sim card since the 45-card version, cost 5) drop together -> deducts 5 ONCE!
    barbs = [
        UnitDetection(id=10 + k, owner="enemy", x=3.5 + 0.3 * k, y=20.0, hp_frac=1.0, unit_class="ground", card="barbarians")
        for k in range(5)
    ]
    opp.update(10.75, [u_tomb] + barbs, [])
    el_before_barbs = min(10.0, s2["belief_hi"] + (10.0 / 28.0) * 2.0)
    s3 = opp.update(11.0, [u_tomb] + barbs, [])
    assert abs(s3["belief_hi"] - (el_before_barbs - 5.0)) < 0.08, (s3["belief_hi"], el_before_barbs)
    assert s3["rev_cnt"] == 2 and s3["revealed"][CARD_IDS["barbarians"]], s3
    assert s3["cycle_dist"][CARD_IDS["tombstone"]] == 3 and s3["cycle_dist"][CARD_IDS["barbarians"]] == 4

    # At t=13.0s: Enemy Fireball spell detected across 3 frames -> deducts 4 ONCE!
    fb = SpellDetection(spell="fireball", owner="enemy", x=4.0, y=7.0, phase="impact")
    s4 = opp.update(13.0, [u_tomb], [fb])
    s4b = opp.update(13.25, [u_tomb], [fb])
    assert s4["rev_cnt"] == 3 and s4["revealed"][CARD_IDS["fireball"]], s4
    assert s4b["belief_hi"] >= s4["belief_hi"], "Multi-frame enemy Fireball must not double-deduct!"

    # Verify obs.py populates obs[10], obs[17], obs[110:150] cleanly!
    st = _make_state(t=13.25, elixir=7.5)
    st["opp_state"] = s4b
    st["units"] = [u_tomb, barbs[0]]
    obs_vec, _ = builder.build(st)
    assert abs(obs_vec[10] - s4b["belief_hi"] / 10.0) < 1e-4
    assert abs(obs_vec[17] - 3.0 / 8.0) < 1e-4
    assert obs_vec[110 + CARD_IDS["fireball"]] > 0.2 and obs_vec[110 + CARD_IDS["tombstone"]] > 0.5

    # Verify NON_SIM_CARD_SPECS true HP scaling vs Skeleton vs Giant!
    g_skel, _ = encode_units_to_obs([UnitDetection(id=1, owner="enemy", x=4.0, y=20.0, hp_frac=1.0, unit_class="ground", card="skeletons")])
    g_barb, e_barb = encode_units_to_obs([UnitDetection(id=2, owner="enemy", x=4.0, y=20.0, hp_frac=1.0, unit_class="ground", card="barbarians")])
    g_giant, _ = encode_units_to_obs([UnitDetection(id=3, owner="enemy", x=4.0, y=20.0, hp_frac=1.0, unit_class="targets_buildings", card="giant")])
    assert g_skel.sum() < 0.15 < g_barb.sum() < 0.70 < g_giant.sum(), (g_skel.sum(), g_barb.sum(), g_giant.sum())
    assert e_barb[1, 0, 3] > 0.0, "Non-sim proxy card id must be encoded in entity slot!"
    print(f"[PASS] OpponentTracker (elixir/cycle/spawners/swarms) & non-sim HP scaling "
          f"(skel={g_skel.sum():.3f} < barb={g_barb.sum():.3f} < giant={g_giant.sum():.3f})")


def test_opponent_tracker_reidentification():
    """A troop the detector loses (e.g. behind a princess tower) and picks up again under a
    new track id must not count as a second play; neither must a troop first seen deep in
    our half or one the opponent could not have afforded."""
    from units import UnitDetection
    opp = OpponentTracker()
    opp.update(0.0, [], [])
    mk = UnitDetection(id=1, owner="enemy", x=9.0, y=30.0, hp_frac=1.0, unit_class="ground",
                       card="musketeer")
    opp.update(10.0, [mk], [])
    s1 = opp.update(10.5, [mk], [])
    assert abs(s1["belief_hi"] - 5.75) < 0.05, s1             # 6 + 10.5/2.8 - 4
    # Lost at (11, 27.5) at t=11.5, back as track 2 at (12.5, 26) at t=13.0.
    lost = UnitDetection(id=1, owner="enemy", x=11.0, y=27.5, hp_frac=1.0, unit_class="ground",
                         card="musketeer")
    opp.update(11.5, [lost], [])
    back = UnitDetection(id=2, owner="enemy", x=12.5, y=26.0, hp_frac=1.0, unit_class="ground",
                         card="musketeer")
    opp.update(13.0, [back], [])
    s2 = opp.update(13.25, [back], [])
    assert abs(s2["belief_hi"] - (s1["belief_hi"] + 2.75 / 2.8)) < 0.05, (s1, s2)
    assert opp.play_count == 1
    # A knight first seen at y=6 (our half, no pocket) is a late detection, not a play.
    late = UnitDetection(id=3, owner="enemy", x=4.0, y=6.0, hp_frac=1.0, unit_class="ground",
                         card="knight")
    opp.update(13.5, [late], [])
    opp.update(13.75, [late], [])
    assert opp.play_count == 1 and not opp.opp_revealed[CARD_IDS["knight"]]
    # A new Musketeer far away is a real second play.
    mk2 = UnitDetection(id=4, owner="enemy", x=3.0, y=20.0, hp_frac=1.0, unit_class="ground",
                        card="musketeer")
    opp.update(20.0, [mk2], [])
    opp.update(20.25, [mk2], [])
    assert opp.play_count == 2
    print("[PASS] OpponentTracker re-identification (lost tracks, late detections)")


def test_tower_tracker_near_dead_bar():
    """A princess bar with a few HP left has no visible fill. It must keep the tower alive
    once its HP is already low, and must not drop a full-HP tower (dimmed match intro)."""
    import perception as P
    t = P.TowerTracker()
    full = [1.0] * 6
    # Full-HP enemy right tower: empty-looking bars (intro) are treated as missing, briefly.
    for _ in range(4):
        t.update(full[:4] + [0.0, 1.0])
    assert t.alive[4] and t.hp[4] == 1.0
    # HP falls to the last fill reading, then only the empty bar is seen for a long time.
    for v in (0.6, 0.6, 0.2, 0.2, 0.01, 0.01):
        t.update(full[:4] + [v, 1.0])
    for _ in range(200):
        t.update(full[:4] + [0.0, 1.0])
    assert t.alive[4] and abs(t.hp[4] - 0.01) < 1e-6
    # The bar disappears for good: destroyed.
    for _ in range(t.miss_frames):
        t.update(full[:4] + [None, 1.0])
    assert not t.alive[4]
    # An empty bar never revives a destroyed tower.
    for _ in range(20):
        t.update(full[:4] + [0.0, 1.0])
    assert not t.alive[4]
    # Real frame (2026-11-28): enemy right tower at 46 HP, fill hidden by the bar's cap.
    path = os.path.join(HERE, "out", "play_200352", "raw", "0670.png")
    if os.path.exists(path):
        import cv2
        assert P.read_tower_bars(cv2.imread(path))[4] == 0.0
    print("[PASS] TowerTracker keeps a near-dead tower alive")


def test_tower_bar_matches_hp_number():
    """Princess bar fill = HP fraction. Real frames with the HP number on screen (towers
    1750 HP): the old 1.205 * frac - 0.205 fix read 211 HP as 1 % (2026-11-29)."""
    import perception as P
    import cv2
    cases = [("play_200846", 950, 0, 301), ("play_200846", 625, 0, 914),
             ("play_201921", 1125, 1, 154), ("play_201921", 725, 1, 768),
             ("play_200846", 1150, 3, 753), ("play_200352", 650, 4, 129),
             ("play_153421", 826, 4, 734), ("play_153421", 840, 4, 211)]
    n = 0
    for run, step, i, hp in cases:
        path = os.path.join(HERE, "out", run, "raw", "%04d.png" % step)
        if not os.path.exists(path):
            continue
        r = P.read_tower_bars(cv2.imread(path))[i]
        assert r is not None and abs(r - hp / 1750) < 0.035, (run, step, i, hp, r)
        n += 1
    print(f"[PASS] Tower bars match the on-screen HP number ({n} frames)")


def main():
    test_device_tap_play()
    test_play_correction_confirm_and_slot_lock()
    test_play_correction_drop_rollback()
    test_staggered_multi_slot_no_cross_confirm()
    test_no_false_confirm_on_double_elixir_clock_jump()
    test_ally_cards_priority_and_class_sync()
    test_ally_cards_unit_cap_and_birth()
    test_opponent_tracker_and_nonsim_encoding()
    test_opponent_tracker_reidentification()
    test_s2s_compat()
    test_replay_recorded_matches()
    test_tower_tracker_near_dead_bar()
    test_tower_bar_matches_hp_number()
    print("\nALL PLAY EXECUTION TESTS PASSED!")


if __name__ == "__main__":
    main()
