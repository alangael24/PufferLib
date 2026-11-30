# clash26 deploy (MuMuPlayer Pro)

Run a trained clash26 checkpoint against the real game in MuMuPlayer Pro on macOS.

| File | What it does |
|---|---|
| `policy.py` | NumPy port of the PufferNet CPU forward (encoder → 2× MinGRU → decoder). Loads the `.bin` checkpoints directly. ~0.4 ms/step. |
| `test_parity.py` + `parity_dump.c` | Compiles `src/puffercpu.c` and checks the NumPy logits match it. |
| `device.py` | ADB connection to MuMu (port from `mumutool`), H.264 screen stream decoded by ffmpeg, taps/swipes through one persistent `adb shell`. |
| `layout.py` | Sim grid / hand slots ↔ screen pixels, action → swipe, calibration overlay. |

```bash
python3 deploy/clash26/test_parity.py checkpoints/clash26/1795750504725/0000000999817216.bin
python3 deploy/clash26/layout.py --selftest
python3 deploy/clash26/device.py          # connect, stream, save out/screen.png
python3 deploy/clash26/layout.py --live   # grid overlay on the live screen -> out/overlay.png
```

Calibration: `calib.json` was measured on a MuMu phone device at 900×2000, DPI 300
(Training Camp): bridges/princess towers at x = 186 / 711 px (47.7 px per tile across),
princess tower bases 19 tiles apart at y = 500 / 1235 px (38.7 px per tile down), river
centre y ≈ 862 px. Tower sprites are drawn upward from their logical position, so the
base of a tower is its sim position. A swipe for slot 0 → cell (4,5) deployed the card
on that cell. If the resolution changes, re-measure with `layout.py --live`.

Measured on that device: H.264 stream ~70 fps at 450×1000, first frame after ~1.2 s,
tap → visibly changed frame ~330 ms (includes the game's own UI reaction).
ffmpeg must not get `-fflags nobuffer -flags low_delay`: with them it decodes nothing.

## Perception and play loop

| File | What it does |
|---|---|
| `perception.py` | Elixir (end of the pink fill), timer (digit templates), tower HP bars, hand + next cards (HOG-style templates; works on grey "not enough elixir" cards too). |
| `obs.py` | Builds the observation and flat action mask like `compute_obs_for_side` / `compute_action_mask`, on the grid `layout.set_grid()` picks: 9×16 cells of 2×2 tiles up to v3 (1755 floats, 577 actions), 18×32 single tiles from v4 (5211 floats, 2305 actions). |
| `policy.py` | NumPy ports of the CPU forward passes. `load_policy()` tells the version by file size: v2 linear encoder, v3 9×16 U-Net, v4 18×32 3-scale U-Net with a card head and a per-card tile pointer. Each policy has `.grid`; `act()` always returns the flat action (0 = wait, 1 + slot × cells + cell). |
| `sim_v3/clash26.h` | The v3 sim (9×16 grid), kept so `s2s.py` / `matchup_sweep.py` can still evaluate v3 checkpoints now that `ocean/clash26/clash26.h` is v4. `s2s.build_lib(grid)` compiles against the right one. |
| `test_obs.py` + `obs_dump.c` | Compares `obs.py` with the sim on constructed states, for both the v3 and v4 sims (all modelled indices and the mask match). |
| `specs.json` (`gen_specs.sh`, `dump_specs.c`) | Card specs, semantic features and meta decks exported from `clash26.h`. |
| `play.py` | The loop: `--dry` decides only, `--live` also plays, and only in Training Camp: it requires `--start-training`, which starts a Training Camp match from the main menu itself, so the policy plays from the first second. It never joins a battle already on screen (never ranked). Samples the policy by default. After each play it applies the play to the perceived state for 1.25 s (elixir minus cost, slot refilled with "next"), because the screen shows it ~0.5-1 s late and the policy would otherwise repeat it. |
| `nav.py` | Detects results / trophy road / menu / rate dialog / battle and starts a Training Camp match. |
| `record.py`, `build_digit_templates.py`, `build_card_templates.py` | Record frames and build the timer / card templates (`templates/`). |
| `units.py` (+ `build_unit_prototypes.py`, `test_units.py`) | Unit and spell detector: level badges / health bars / deploy clocks / foreground, tracker with ids and velocity, class and (optional) card. `encode_units_to_obs` writes the grid and entity list. |
| `test_unit_encoding.py` | Feeds the sim's units through `encode_units_to_obs` as a perfect detector would and checks grid + entities against the sim (bit-exact when the card is known). |
| `s2s.py` + `s2s.c` | Sim2sim: plays the device policy in the sim with the sim's observation, the deploy observation, or the deploy observation plus selected pieces, and reports win rate per mode. |

Measured on held-out recordings: timer read on every frame (1 glitch in 575), hand cards
24/24 on hand-labelled slots (grey and coloured), princess HP within ~2–4 % of the on-screen
number. The current templates are for the deck used while testing; a new deck needs new
card templates (`build_card_templates.py`).

Units and spells come from `units.py`. Our own units are named after the plays we sent
(`AllyCards` in `play.py`), so their HP goes in on the sim's absolute scale; units with an
unknown card go in as health-bar fractions. Overtime is detected when the clock jumps back up after 0:00 and maps to sim time 180-300 s. Tower bars: king rows measured (0.714 / 0.077); a bar must start full, may be crossed by its white HP digits, and must end in its dark empty part (so unit badges and the deploy name popup are not bars); the tracker lowers HP only on repeated readings, undoes drops that later read higher, and marks a princess destroyed only after 2 s without a bar at low HP (10 s at any HP). Not perceived yet (zeros): the opponent card
tracker, tower freeze/slow, opponent plays in the elixir belief, entity deploy timers.

Sim2sim (phase A policy, 160 games per row, mixed bots): sim observation 75.0 %, deploy
observation without units 44.4 %, plus exact units 72.5 %, plus detector-level units
(class + health fraction + 15 % misses + 0.4-tile jitter + 0.5 s lag) 60.6 %.

The policy only knows the 40 sim cards and the sim decks. Cards outside the sim are fed as
empty slots and masked; with a deck mostly outside the sim the policy almost never plays.

Deploy deck: sim deck 9, `GIANTBEAT` (Giant, Musketeer, Mega Minion, Valkyrie, Archers,
Skeletons, Fireball, Arrows), built only from cards owned on the MuMu account. It needs a
policy trained with `focus_deck = 9` (the default in `config/clash26.ini`). Before playing,
set this deck in the game and build its card templates (`record.py` + `build_card_templates.py`).
`play.py --deck-id` defaults to 9.
