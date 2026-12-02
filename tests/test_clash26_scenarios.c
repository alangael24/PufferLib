// Tests for the v4.5 training mix: our deck vs mirror / counter / random / meta decks
// (opp_mix), mixed adaptive scenario starts (scenario_frac), and the spell value reward
// (spell_value_scale), the elixir trade reward (trade_value_scale) and the counterpush
// scenario.
//   clang -O2 -Wall -I. -Isrc -Iocean/clash26 -Iraylib-5.5_macos/include \
//     tests/test_clash26_scenarios.c raylib-5.5_macos/lib/libraylib.a -framework Cocoa \
//     -framework IOKit -framework OpenGL -framework CoreVideo -lm -o /tmp/test_scen
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "clash26.h"

static obs_t OBS[2][OBS_SIZE];
static unsigned char MASK[2][MASK_SIZE];
static float ACT[2][NUM_ATNS];
static float REW[2], TERM[2];

static void setup(Env* env, float scen, float spell) {
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", -1);
    dict_set(&kw, "p1_deck", -1);
    dict_set(&kw, "p0_level", -3);
    dict_set(&kw, "p1_level", -3);
    dict_set(&kw, "focus_opp_level", -4);
    dict_set(&kw, "focus_deck", DECK_GIANTBEAT);
    dict_set(&kw, "focus_side", -1);
    dict_set(&kw, "hog26_bias", 1.0f);
    dict_set(&kw, "proc_deck_frac", 0.6f);
    dict_set(&kw, "opp_mix", 1);
    dict_set(&kw, "scenario_frac", scen);
    dict_set(&kw, "spell_value_scale", spell);
    memset(env, 0, sizeof(*env));
    env->rng = 99;
    puf_init(env, &kw);
    for (int i = 0; i < 2; i++) {
        env->agents[i].observations = OBS[i];
        env->agents[i].actions = ACT[i];
        env->agents[i].rewards = &REW[i];
        env->agents[i].terminals = &TERM[i];
        env->agents[i].action_mask = MASK[i];
    }
    puf_reset(env);
}

// The user's profile: Giant 7, Musk 5, Skel 5, Arrows 6, Archers 4, Valk 5, Minions 5,
// Fireball 4, towers 4.
static int is_user(const Side* s) {
    static const int cards[8] = {CARD_GIANT, CARD_MUSK, CARD_SKEL, CARD_ARROWS, CARD_ARCHERS,
        CARD_VALK, CARD_MINIONS, CARD_FIREBALL};
    static const int lv[8] = {7, 5, 5, 6, 4, 5, 5, 4};
    if (s->deck_id != DECK_GIANTBEAT || s->tower_level != 4) {
        return 0;
    }
    for (int i = 0; i < 8; i++) {
        if (fabsf(s->card_scale[cards[i]] - CARD_LVL_SCALE[lv[i]]) > 1e-6f) {
            return 0;
        }
    }
    return 1;
}

static void test_opp_mix(Env* env) {
    setup(env, 0.0f, 0.0f);
    int mirror = 0, proc = 0, meta = 0, n = 3000, counter_rich = 0;
    for (int i = 0; i < n; i++) {
        reset_match(env);
        // In the mirror both sides hold our deck; ours is the one at the user's levels.
        int fs = is_user(&env->sides[0]) ? 0 : 1;
        assert(is_user(&env->sides[fs]));
        const Side* me = &env->sides[fs];
        const Side* op = &env->sides[1 - fs];
        assert(me->deck_id == DECK_GIANTBEAT);
        // Our deck at the user's levels (Giant 4, Arrows 6, towers 4).
        assert(fabsf(me->card_scale[CARD_ARROWS] - CARD_LVL_SCALE[6]) < 1e-6f && me->tower_level == 4);
        int champs = 0, counters = 0;
        for (int a = 0; a < DECK_N; a++) {
            champs += CARD_EXT[op->deck[a]].champion;
            for (int b = a + 1; b < DECK_N; b++) {
                assert(op->deck[a] != op->deck[b]);
            }
            for (int c = 0; c < C26_N_GIANT_COUNTERS; c++) {
                counters += op->deck[a] == C26_GIANT_COUNTERS[c];
            }
        }
        assert(champs <= 1);
        if (op->deck_id == DECK_GIANTBEAT) {
            mirror++;
        } else if (op->deck_id == DECK_PROC) {
            proc++;
            counter_rich += counters >= 3;
        } else {
            meta++;
        }
    }
    float fm = (float)mirror / n, fp = (float)proc / n, fx = (float)meta / n;
    assert(fabsf(fm - 0.15f) < 0.03f && fabsf(fp - 0.65f) < 0.04f && fabsf(fx - 0.20f) < 0.03f);
    assert(counter_rich > n / 5);
    printf("opp mix: mirror %.0f%%, procedural %.0f%% (counter-rich %d), meta %.0f%%; our deck always at user levels\n",
        100 * fm, 100 * fp, counter_rich, 100 * fx);
}

static void test_scenarios(Env* env) {
    setup(env, 1.0f, 0.0f);
    int seen[C26_N_SCEN] = {0};
    int arch = 0;
    for (int i = 0; i < 4000; i++) {
        reset_match(env);
        int k = env->scen_type;
        seen[k]++;
        int crowns0 = 0, crowns1 = 0;
        for (int t = 0; t < 2; t++) {
            crowns1 += !env->sides[0].towers[t].alive;
            crowns0 += !env->sides[1].towers[t].alive;
            for (int s = 0; s < 2; s++) {
                const Tower* tw = &env->sides[s].towers[t];
                assert(tw->hp <= tw->max_hp + 1e-3f && (tw->alive ? tw->hp > 0.0f : tw->hp == 0.0f));
                if (!tw->alive) {
                    assert(env->sides[s].towers[TOWER_KING].active);
                }
            }
        }
        assert(env->sides[0].crowns == crowns0 && env->sides[1].crowns == crowns1);
        assert(env->match_time >= 0.0f && env->match_time < MAX_MATCH_TIME);
        if (env->match_time >= REG_TIME) {
            assert(crowns0 == crowns1);    // overtime only from level crowns
        }
        for (int s = 0; s < 2; s++) {
            assert(env->sides[s].elixir >= 0.0f && env->sides[s].elixir <= MAX_ELIXIR);
        }
        int units[2] = {0, 0};
        for (int u = 0; u < env->units_hi; u++) {
            if (env->units[u].alive) {
                units[env->units[u].owner]++;
                assert(env->units[u].deploy_timer == 0.0f || env->units[u].fuse > 0.0f);
            }
        }
        if (k == 1) {
            assert(units[0] + units[1] >= 2);
            // Archetype pushes bring cards from outside the attacker's deck.
            for (int u = 0; u < env->units_hi; u++) {
                const Unit* un = &env->units[u];
                if (!un->alive || un->card >= NUM_CARDS) {
                    continue;
                }
                int in_deck = 0;
                for (int c = 0; c < DECK_N; c++) {
                    in_deck |= env->sides[un->owner].deck[c] == un->card;
                }
                if (!in_deck) {
                    arch++;
                    break;
                }
            }
        }
        if (k == 7) {
            // The counterpushing side: damaged defenders on the board, its tank in hand and
            // the elixir for it; the other side is short on elixir.
            int a = env->sides[0].elixir > env->sides[1].elixir ? 0 : 1;
            const Side* sa = &env->sides[a];
            assert(env->sides[1 - a].elixir <= 3.0f + 1e-4f && sa->elixir >= 5.0f - 1e-4f);
            int damaged = 0;
            for (int u = 0; u < env->units_hi; u++) {
                const Unit* un = &env->units[u];
                if (un->alive && un->owner == a) {
                    assert(un->hp < un->max_hp);
                    damaged++;
                }
            }
            // Its tank: the troop with the most HP (building-targeters count double).
            int tank = -1;
            float best = 0.0f;
            for (int c = 0; c < DECK_N; c++) {
                int cid = sa->deck[c];
                float w = CARDS[cid].hp * ((CARDS[cid].flags & F_TGT_BLDG) ? 2.0f : 1.0f);
                if (c26_is_troop_card(cid) && w > best) {
                    best = w;
                    tank = cid;
                }
            }
            int tank_in_hand = 0;
            for (int h = 0; h < HAND_N; h++) {
                tank_in_hand |= sa->deck[h] == tank && sa->elixir + 1e-4f >= CARDS[tank].cost;
            }
            if (!(damaged >= 1 && tank_in_hand)) {
                printf("k7 fail: a=%d damaged=%d tank=%d elixir=%.2f hand %d %d %d %d\n", a, damaged,
                    tank, sa->elixir, sa->deck[0], sa->deck[1], sa->deck[2], sa->deck[3]);
            }
            assert(damaged >= 1 && tank_in_hand);
        }
        if (k == 4) {
            assert(env->match_time >= REG_TIME);
        }
        if (k == 6) {
            // The side without the clump holds a damage spell it can afford.
            int holder = (units[0] > 0) ? 1 : 0;
            const Side* h = &env->sides[holder];
            int ok = 0;
            for (int s = 0; s < HAND_N; s++) {
                ok |= c26_spell_valued(h->deck[s]) && h->elixir + 1e-4f >= CARDS[h->deck[s]].cost;
            }
            assert(ok && units[1 - holder] >= 2);
        }
    }
    for (int k = 1; k < C26_N_SCEN; k++) {
        assert(seen[k] > 200);
    }
    assert(arch > seen[1] / 4);
    // Adaptive: a scenario the focus side keeps losing gets drawn more often.
    for (int k = 1; k < C26_N_SCEN; k++) {
        env->scen_score[k] = 0.9f;
    }
    env->scen_score[3] = 0.1f;
    int hard = 0;
    for (int i = 0; i < 3000; i++) {
        hard += c26_pick_scenario(env) == 3;
    }
    assert(hard > 3000 * 0.25f);
    // Random games from scenario starts stay sane.
    unsigned int rng = 5;
    int games = 0;
    for (int st = 0; st < 30000 && games < 60; st++) {
        for (int a = 0; a < 2; a++) {
            int legal[CARD_ACT_N], nl = 0;
            for (int c = 0; c < CARD_ACT_N; c++) {
                if (MASK[a][c]) {
                    legal[nl++] = c;
                }
            }
            int c = legal[rand_r(&rng) % (unsigned)nl], tile = 0;
            if (c >= 1 && c <= HAND_N) {
                int tiles[GRID_CELLS], nt = 0;
                for (int t = 0; t < GRID_CELLS; t++) {
                    if (MASK[a][CARD_ACT_N + t] & (1u << (c - 1))) {
                        tiles[nt++] = t;
                    }
                }
                tile = tiles[rand_r(&rng) % (unsigned)nt];
            }
            ACT[a][0] = (float)c;
            ACT[a][1] = (float)tile;
        }
        puf_step(env);
        assert(isfinite(REW[0]) && isfinite(REW[1]));
        games += TERM[0] > 0.5f;
    }
    assert(games >= 60 && env->invalids == 0);
    printf("scenarios: all 7 drawn (%d %d %d %d %d %d %d of 4000 + %d normal; %d archetype pushes), "
        "states valid, adaptive mix favours the losing one (%d/3000), %d random games from "
        "scenario starts\n", seen[1], seen[2], seen[3], seen[4], seen[5], seen[6], seen[7], seen[0],
        arch, hard, games);
}

// Resolve a spell cast by side 0 at (x, y) and return side 0's spell reward.
static float cast_and_score(Env* env, int cid, float x, float y) {
    float p0 = 0.0f, p1 = 0.0f;
    execute_card_spawn(env, 0, cid, x, y, &p0, &p1);
    for (int i = 0; i < 80; i++) {
        env->match_time += PHYS_DT;
        step_physics(env, PHYS_DT, &p0, &p1);
    }
    assert(fabsf(p0 + p1) < 1e-4f || cid == CARD_ARROWS);   // zero-sum (arrows may whiff-penalise)
    return p0 - (p0 + p1) * 0.5f;
}

static void test_spell_value(Env* env) {
    setup(env, 0.0f, 0.02f);
    // Fireball on a clump of three troops in front of the enemy tower: well above cost.
    reset_match(env);
    for (int s = 0; s < 2; s++) {
        for (int t = 0; t < 3; t++) {
            env->sides[s].towers[t].active = 0;
        }
    }
    env->side_delay[0] = env->side_delay[1] = 0.0f;
    float tx = env->sides[1].towers[TOWER_LEFT].x, ty = env->sides[1].towers[TOWER_LEFT].y - 2.0f;
    spawn_unit_val(env, 1, CARD_MUSK, tx, ty, 4.0f);
    spawn_unit_val(env, 1, CARD_WIZARD, tx + 0.8f, ty, 5.0f);
    spawn_unit_val(env, 1, CARD_ARCHERS, tx - 0.8f, ty, 1.5f);
    for (int i = 0; i < env->units_hi; i++) {
        env->units[i].deploy_timer = 0.0f;
        env->units[i].freeze_timer = 9.0f;
    }
    float good = cast_and_score(env, CARD_FIREBALL, tx, ty + 0.8f);
    // Arrows on one Skeleton in the open: value far below cost.
    reset_match(env);
    for (int s = 0; s < 2; s++) {
        for (int t = 0; t < 3; t++) {
            env->sides[s].towers[t].active = 0;
        }
    }
    env->side_delay[0] = env->side_delay[1] = 0.0f;
    spawn_unit_val(env, 1, CARD_SKEL, 9.0f, 20.0f, 0.33f);
    env->units[0].deploy_timer = 0.0f;
    env->units[0].freeze_timer = 9.0f;
    float bad = cast_and_score(env, CARD_ARROWS, 9.0f, 20.0f);
    assert(good > 0.02f && bad < -0.03f);
    // Off by default: no reward at all.
    setup(env, 0.0f, 0.0f);
    reset_match(env);
    env->side_delay[0] = env->side_delay[1] = 0.0f;
    spawn_unit_val(env, 1, CARD_MUSK, 9.0f, 20.0f, 4.0f);
    env->units[0].deploy_timer = 0.0f;
    float p0 = 0.0f, p1 = 0.0f;
    execute_card_spawn(env, 0, CARD_FIREBALL, 9.0f, 20.0f, &p0, &p1);
    for (int i = 0; i < 80; i++) {
        step_physics(env, PHYS_DT, &p0, &p1);
    }
    assert(p0 == 0.0f && p1 == 0.0f);
    printf("spell value: Fireball through 3 troops + tower %+.3f, Arrows on one Skeleton %+.3f, "
        "zero-sum, off by default\n", good, bad);
}

// Random legal actions for both sides (same rng -> same game).
static void random_actions(unsigned int* rng) {
    for (int a = 0; a < 2; a++) {
        int legal[CARD_ACT_N], nl = 0;
        for (int c = 0; c < CARD_ACT_N; c++) {
            if (MASK[a][c]) {
                legal[nl++] = c;
            }
        }
        int c = legal[rand_r(rng) % (unsigned)nl], tile = 0;
        if (c >= 1 && c <= HAND_N) {
            int tiles[GRID_CELLS], nt = 0;
            for (int t = 0; t < GRID_CELLS; t++) {
                if (MASK[a][CARD_ACT_N + t] & (1u << (c - 1))) {
                    tiles[nt++] = t;
                }
            }
            tile = tiles[rand_r(rng) % (unsigned)nt];
        }
        ACT[a][0] = (float)c;
        ACT[a][1] = (float)tile;
    }
}

// Side 0's total reward over one game played with random actions from `seed`.
// Side 0's return over one random game, discounted by the shaping gamma (what PPO optimises).
static double play_game(Env* env, float trade_scale, unsigned int seed, float* trade_log) {
    setup(env, 0.0f, 0.0f);
    env->trade_value_scale = trade_scale;
    env->pbrs_gamma = 0.999f;
    env->rng = 1234;
    reset_match(env);
    sync_obs_and_masks(env);
    unsigned int rng = seed;
    double ret = 0.0, disc = 1.0;
    float n0 = env->log.n;
    for (int st = 0; st < 3000; st++) {
        random_actions(&rng);
        puf_step(env);
        ret += disc * REW[0];
        disc *= 0.999;
        if (TERM[0] > 0.5f) {
            break;
        }
    }
    assert(env->log.n > n0);
    *trade_log = env->log.trade_0;
    return ret;
}

static void test_trade_value(Env* env) {
    // Killing an enemy Giant (5 elixir) for nothing pays 5 x scale to side 0, the opposite
    // to side 1.
    setup(env, 0.0f, 0.0f);
    env->trade_value_scale = 0.01f;
    reset_match(env);
    env->sides[0].elixir = env->sides[1].elixir = MAX_ELIXIR;   // no regen difference
    for (int s = 0; s < 2; s++) {
        for (int t = 0; t < 3; t++) {
            env->sides[s].towers[t].active = 0;
        }
    }
    spawn_unit_val(env, 1, CARD_GIANT, 9.0f, 24.0f, 5.0f);
    env->units[0].deploy_timer = 0.0f;
    env->units[0].freeze_timer = 99.0f;
    env->last_trade = c26_trade_potential(env);
    assert(fabsf(env->last_trade + 5.0f) < 1e-3f);
    ACT[0][0] = ACT[1][0] = 0.0f;
    puf_step(env);
    float base0 = REW[0];
    float p0 = 0.0f, p1 = 0.0f;
    damage_unit(env, 0, 0, 1e9f, &p0, &p1);
    puf_step(env);
    float kill = REW[0] - base0;
    assert(fabsf(kill - 0.05f) < 2e-3f && fabsf(REW[0] + REW[1]) < 1e-4f);
    // Playing a troop moves elixir onto the board: no trade reward by itself.
    reset_match(env);
    for (int s = 0; s < 2; s++) {
        for (int t = 0; t < 3; t++) {
            env->sides[s].towers[t].active = 0;
        }
    }
    env->sides[0].elixir = env->sides[1].elixir = 9.0f;
    env->last_trade = c26_trade_potential(env);
    sync_obs_and_masks(env);
    int slot = -1;
    for (int h = 0; h < HAND_N; h++) {
        int c = env->sides[0].deck[h];
        if (MASK[0][1 + h] && c26_is_troop_card(c)) {
            slot = h;
            break;
        }
    }
    assert(slot >= 0);
    int tile = -1;
    for (int t = 0; t < GRID_CELLS && tile < 0; t++) {
        if (MASK[0][CARD_ACT_N + t] & (1u << slot)) {
            tile = t;
        }
    }
    ACT[0][0] = (float)(1 + slot);
    ACT[0][1] = (float)tile;
    ACT[1][0] = 0.0f;
    float play_sum = 0.0f;
    for (int st = 0; st < 12; st++) {
        float before = env->last_trade;
        puf_step(env);
        play_sum += env->last_trade - before;
        ACT[0][0] = 0.0f;
    }
    assert(fabsf(play_sum) < 0.5f);   // only elixir regen noise
    // Potential-based with the learner's gamma: the discounted return of a whole game is the
    // same with and without it (normal start, potential 0; terminal potential 0), so it
    // changes credit assignment, not which policy is best. An undiscounted difference would
    // pay (1 - gamma) x the lead every step for sitting on it.
    float t_on = 0.0f, t_off = 0.0f;
    double r_on = play_game(env, 0.01f, 77u, &t_on);
    double r_off = play_game(env, 0.0f, 77u, &t_off);
    assert(fabs(r_on - r_off) < 1e-3);
    assert(t_off == 0.0f);
    // Off by default.
    setup(env, 0.0f, 0.0f);
    assert(env->trade_value_scale == 0.0f && env->last_trade == 0.0f);
    printf("trade value: free Giant kill %+.3f (5 elixir x 0.01), troop play %+.2f elixir, "
        "zero-sum, whole game %+.5f vs %+.5f without it (potential-based), off by default\n",
        kill, play_sum, r_on, r_off);
}

static void test_forced_counterpush(Env* env) {
    setup(env, 0.0f, 0.0f);
    env->scen_force = C26_SCEN_COUNTER;
    for (int side = 0; side < 2; side++) {
        env->scen_side = side;
        int ok = 0, tower_checked = 0;
        for (int i = 0; i < 300; i++) {
            reset_match(env);
            if (env->scen_type != C26_SCEN_COUNTER) {
                continue;    // no troop to leave on the board: normal start
            }
            ok++;
            assert(env->sides[side].elixir >= 5.0f - 1e-4f
                && env->sides[1 - side].elixir <= 3.0f + 1e-4f);
            float def_x = -1.0f;
            for (int u = 0; u < env->units_hi; u++) {
                const Unit* un = &env->units[u];
                if (un->alive && un->owner == side) {
                    assert(un->hp < un->max_hp);
                    assert(side == 0 ? (un->y < RIVER_Y0) : (un->y > RIVER_Y1));
                    def_x = un->x;
                }
            }
            assert(def_x >= 0.0f);
            // Damaged tower must be on the SAME world side (x < 9 vs x > 9) as the defenders!
            int def_left = def_x < ARENA_W * 0.5f;
            const Tower* tl = &env->sides[side].towers[TOWER_LEFT];
            const Tower* tr = &env->sides[side].towers[TOWER_RIGHT];
            if (tl->hp < tl->max_hp - 1e-3f) {
                assert(def_left);
                tower_checked++;
            }
            if (tr->hp < tr->max_hp - 1e-3f) {
                assert(!def_left);
                tower_checked++;
            }
        }
        assert(ok > 270 && tower_checked > 100);
        printf("forced counterpush on side %d: %d/300 matches, %d same-lane tower damages verified\n",
            side, ok, tower_checked);
    }
    env->scen_side = -1;
}

static void test_pure_pbrs_and_overflow(Env* env) {
    // 1. combat_trade_scale = 0 removes non-PBRS double-count on non-tank kills.
    setup(env, 0.0f, 0.0f);
    env->trade_value_scale = 0.01f;
    env->pbrs_gamma = 0.999f;
    float kills[2];
    for (int mode = 0; mode < 2; mode++) {
        env->combat_trade_scale = (mode == 0) ? TRADE_REWARD_SCALE : 0.0f;
        reset_match(env);
        env->sides[0].elixir = env->sides[1].elixir = MAX_ELIXIR;
        for (int s = 0; s < 2; s++) {
            for (int t = 0; t < 3; t++) {
                env->sides[s].towers[t].active = 0;
            }
        }
        spawn_unit_val(env, 1, CARD_MUSK, 9.0f, 24.0f, 4.0f);
        env->units[0].deploy_timer = 0.0f;
        env->units[0].freeze_timer = 99.0f;
        env->last_trade = c26_trade_potential(env);
        ACT[0][0] = ACT[1][0] = 0.0f;
        puf_step(env);
        float base0 = REW[0];
        float p0 = 0.0f, p1 = 0.0f;
        damage_unit(env, 0, 0, 1e9f, &p0, &p1);
        puf_step(env);
        kills[mode] = REW[0] - base0;
    }
    // With combat_trade on: ~0.04 (PBRS) + 0.012 (combat_trade) = 0.052; off: ~0.040 pure PBRS!
    assert(fabsf(kills[0] - (0.04f + 0.003f * 4.0f)) < 2e-3f);
    assert(fabsf(kills[1] - 0.04f) < 2e-3f);

    // 2. overflow_grace_sec = 1.0 triggers overflow penalty right after 1.0s at 10 elixir.
    setup(env, 0.0f, 0.0f);
    env->overflow_grace_sec = 1.0f;
    env->combat_trade_scale = 0.0f;
    reset_match(env);
    env->sides[0].elixir = MAX_ELIXIR;
    env->sides[1].elixir = 5.0f;
    ACT[0][0] = ACT[1][0] = 0.0f;
    for (int st = 0; st < 4; st++) { // 0.25, 0.50, 0.75, 1.00s -> no overflow penalty yet
        puf_step(env);
        assert(fabsf(REW[0]) < 1e-5f);
    }
    puf_step(env); // 1.25s > 1.0s -> -OVERFLOW_PENALTY_STEP!
    assert(fabsf(REW[0] + OVERFLOW_PENALTY_STEP) < 1e-5f);
    printf("pure PBRS + overflow grace: Musk kill %.4f (legacy) vs %.4f (pure PBRS); "
        "overflow grace 1.0s triggers %+.4f at 1.25s\n", kills[0], kills[1], REW[0]);
}

// v4.6: our own cycle after the next card is in the observation tail once played; a card not
// played yet this match is unknown (zeros), as in the real game.
static void test_own_cycle_obs(Env* env) {
    setup(env, 0.0f, 0.0f);
    reset_match(env);
    env->sides[0].elixir = MAX_ELIXIR;
    sync_obs_and_masks(env);
    const obs_t* tail = OBS[0] + OBS_TAIL_OFF;
    for (int i = 0; i < OBS_TAIL; i++) {
        assert(tail[i] == 0);
    }
    int played = 0;
    unsigned int rng = 3;
    for (int st = 0; st < 400 && played < 3; st++) {
        int slot = -1;
        for (int h = 0; h < HAND_N && slot < 0; h++) {
            if (MASK[0][1 + h]) {
                slot = h;
            }
        }
        ACT[0][0] = ACT[1][0] = 0.0f;
        if (slot >= 0 && env->sides[0].elixir >= 6.0f) {
            int tiles[GRID_CELLS], nt = 0;
            for (int t = 0; t < GRID_CELLS; t++) {
                if (MASK[0][CARD_ACT_N + t] & (1u << slot)) {
                    tiles[nt++] = t;
                }
            }
            ACT[0][0] = (float)(1 + slot);
            ACT[0][1] = (float)tiles[rand_r(&rng) % (unsigned)nt];
            played++;
        }
        puf_step(env);
        if (TERM[0] > 0.5f) {
            return test_own_cycle_obs(env);
        }
    }
    assert(played == 3);
    // The last card played is at the back of the cycle (slot 2 of the tail), and every slot
    // matches its card's features or is zero for an unplayed card.
    obs_t ref[CARD_SEM_FEAT];
    int known = 0;
    for (int j = 0; j < 3; j++) {
        int cid = env->sides[0].deck[5 + j];
        memset(ref, 0, sizeof(ref));
        if (env->sides[0].played_mask[cid]) {
            write_card_sem_features(ref, env, 0, cid);
            known++;
        }
        assert(memcmp(ref, tail + j * CARD_SEM_FEAT, sizeof(ref)) == 0);
    }
    assert(env->sides[0].played_mask[env->sides[0].deck[7]] && known >= 1);
    assert(tail[OBS_CYCLE] == 0);    // not a drill
    printf("own cycle: %d of the 3 cards after next known after 3 plays, unplayed ones zero, "
        "matches the card features\n", known);
}

static void test_drills(Env* env) {
    setup(env, 0.0f, 0.0f);
    env->drill_frac = 1.0f;
    int n = 2000, low = 0, focus_def = 0, focus = 0;
    for (int i = 0; i < n; i++) {
        reset_match(env);
        // 12-20 s plus the threat's walk from its spawn to y 16 (at most 7 tiles at 0.5 t/s).
        assert(env->drill_end > env->match_time + 11.9f && env->drill_end < env->match_time + 34.1f);
        int d = env->drill_def, a = 1 - d;
        int att = 0;
        for (int u = 0; u < env->units_hi; u++) {
            att += env->units[u].alive && env->units[u].owner == a;
        }
        // The threat (the attacker's first unit) is deployed before the river, as in a game
        // (multi-unit cards fan out up to ~1 tile around the point).
        for (int u = 0; u < env->units_hi; u++) {
            if (env->units[u].alive && env->units[u].owner == a) {
                float ex, ey;
                world_to_ego(a, env->units[u].x, env->units[u].y, &ex, &ey);
                assert(ey < RIVER_Y0 + 1.0f && ey > 7.5f);
                break;
            }
        }
        assert(att >= 1 && c26_is_troop_card(env->drill_threat));
        assert(env->sides[d].elixir >= 0.0f && env->sides[d].elixir <= MAX_ELIXIR);
        low += env->sides[d].elixir < 3.0f;
        int fs = c26_focus_side(env);
        if (fs >= 0) {
            focus++;
            focus_def += fs == d;
        }
    }
    assert(fabsf((float)low / n - 0.3f) < 0.05f);
    assert(fabsf((float)focus_def / focus - 0.75f) < 0.05f);
    // The drill time left is in both sides' observation tails.
    reset_match(env);
    sync_obs_and_masks(env);
    assert(OBS[0][OBS_TAIL_OFF + OBS_CYCLE] > 0 && OBS[1][OBS_TAIL_OFF + OBS_CYCLE] > 0);
    // Random play: drills end within 20 s, zero-sum bounded terminals, scores update.
    unsigned int rng = 11;
    int done0 = env->drills_done, ends = 0;
    float t0 = env->match_time, tmax = 0.0f;
    for (int st = 0; st < 20000 && ends < 100; st++) {
        random_actions(&rng);
        puf_step(env);
        assert(isfinite(REW[0]) && fabsf(REW[0] + REW[1]) < 0.2f);
        if (TERM[0] > 0.5f) {
            ends++;
            assert(fabsf(REW[0]) < 1.0f);
            t0 = env->match_time;
        } else {
            tmax = fmaxf(tmax, env->match_time - t0);
        }
    }
    // A drill can also end as a normal match (a tower falls and it crosses the end of
    // regulation with unequal crowns): rare, and then it is not counted as a drill.
    assert(ends == 100 && env->drills_done - done0 >= 95 && env->drills_done - done0 <= 100
        && tmax < 34.5f);
    int moved = 0;
    for (int c = 0; c < NUM_CARDS; c++) {
        moved += env->drill_score[c] != 0.5f;
    }
    assert(moved > 10);
    // Scoring: a free kill of the threat scores high, losing half a tower scores low.
    env->drill_force = CARD_HOG;
    env->drill_side = 0;
    reset_match(env);
    float ok_kill = 0.0f, bad = 0.0f;
    float p0 = 0.0f, p1 = 0.0f;
    for (int u = 0; u < env->units_hi; u++) {
        if (env->units[u].alive && env->units[u].owner == 1 && env->units[u].card == CARD_HOG) {
            damage_unit(env, 0, u, 1e9f, &p0, &p1);
        }
    }
    ok_kill = c26_drill_score(env);
    reset_match(env);
    env->sides[0].towers[TOWER_LEFT].hp -= 0.5f * env->sides[0].towers[TOWER_LEFT].max_hp;
    bad = c26_drill_score(env);
    assert(ok_kill > 0.7f && bad < 0.15f);
    // Adaptive: a threat the focus deck defends badly is drawn far more often.
    env->drill_force = -1;
    env->drill_side = -1;
    for (int c = 0; c < NUM_CARDS; c++) {
        env->drill_score[c] = 0.95f;
    }
    env->drill_score[CARD_BARBS] = 0.0f;
    int barbs = 0;
    for (int i = 0; i < 3000; i++) {
        barbs += c26_pick_threat(env) == CARD_BARBS;
    }
    int troops = 0;
    for (int c = 0; c < NUM_CARDS; c++) {
        troops += c26_is_troop_card(c);
    }
    assert(barbs > 3 * 3000 / troops);
    printf("drills: %d troop threats, defender low elixir %.0f%%, focus deck defends %.0f%%, end "
        "in <= %.1f s, free Hog kill %.2f vs half a tower lost %.2f, a badly defended threat "
        "drawn %dx more often\n", troops, 100.0f * low / n, 100.0f * focus_def / focus, tmax,
        ok_kill, bad, barbs * troops / 3000);
}

// Second wave: a later threat (half the time in the other lane) so over-defending the first
// one costs; the spawn itself gives no reward; board equity counts drill_board of elixir.
static void test_drill_wave2(Env* env) {
    setup(env, 0.0f, 0.0f);
    env->drill_frac = 1.0f;
    env->drill_wave2 = 1.0f;
    env->drill_board = 0.8f;
    env->trade_value_scale = 0.005f;
    int other_lane = 0, waves = 0;
    float max_spawn_rew = 0.0f;
    for (int g = 0; g < 200; g++) {
        reset_match(env);
        sync_obs_and_masks(env);
        float t_wave = env->drill_wave2_t, start = env->match_time;
        assert(t_wave > start + 5.9f && t_wave < start + 24.1f);     // + the first threat's walk
        assert(env->drill_end > t_wave + 9.9f && env->drill_end < t_wave + 15.1f);
        int a = 1 - env->drill_def;
        float lane_x = -1.0f;
        for (int u = 0; u < env->units_hi; u++) {
            if (env->units[u].alive && env->units[u].owner == a) {
                lane_x = env->units[u].x;
                break;
            }
        }
        int done0 = env->drills_done;
        for (int st = 0; st < 2000 && env->drills_done == done0; st++) {
            ACT[0][0] = ACT[1][0] = 0.0f;   // nobody plays: only the waves move
            int before = env->drill_wave2_t > 0.0f;
            float lead0 = c26_drill_lead(env) - env->drill_eq0;
            float tsum0 = env->trade_sum0;
            uint8_t was[MAX_UNITS];
            for (int u = 0; u < MAX_UNITS; u++) {
                was[u] = env->units[u].alive;
            }
            puf_step(env);
            if (before && env->drill_wave2_t == 0.0f && env->drills_done == done0
                    && TERM[0] < 0.5f) {
                waves++;
                // The spawn moves neither the drill score baseline nor the trade reward
                // (what changes in that step is only combat).
                assert(fabsf((c26_drill_lead(env) - env->drill_eq0) - lead0) < 1.5f);
                max_spawn_rew = fmaxf(max_spawn_rew, fabsf(env->trade_sum0 - tsum0));
                float nx = -1.0f;
                for (int u = 0; u < env->units_hi; u++) {
                    if (env->units[u].alive && !was[u] && env->units[u].owner == a) {
                        nx = env->units[u].x;
                        break;
                    }
                }
                other_lane += (lane_x >= 0.0f && nx >= 0.0f
                    && (lane_x < ARENA_W * 0.5f) != (nx < ARENA_W * 0.5f));
            }
        }
    }
    assert(waves > 180 && other_lane > 50 && max_spawn_rew < 1.5f);
    // Board discount: the same defence scores lower when it leaves more troops behind.
    env->drill_wave2 = 0.0f;
    env->drill_force = CARD_KNIGHT;
    env->drill_side = 0;
    reset_match(env);
    env->sides[0].elixir = 10.0f;
    env->drill_eq0 = c26_drill_lead(env);
    float lean = c26_drill_score(env);
    float pp0 = 0.0f, pp1 = 0.0f;
    spawn_unit_val(env, 0, CARD_VALK, 9.0f, 6.0f, 4.0f);
    spawn_unit_val(env, 0, CARD_MUSK, 9.0f, 5.0f, 4.0f);
    env->sides[0].elixir -= 8.0f;
    (void)pp0; (void)pp1;
    float heavy = c26_drill_score(env);
    assert(heavy < lean - 0.05f);
    // Spend tracking: only the defender's plays during a drill.
    assert(env->drill_spent == 0.0f);
    env->drill_force = -1;
    env->drill_side = -1;
    printf("second wave: %d waves over 200 drills, %d in the other lane, trade change at spawn <= %.2f "
        "elixir; "
        "8 elixir of troops left behind: score %.2f -> %.2f\n", waves, other_lane, max_spawn_rew,
        lean, heavy);
}

int main(void) {
    static Env env;
    test_opp_mix(&env);
    test_scenarios(&env);
    test_spell_value(&env);
    test_trade_value(&env);
    test_forced_counterpush(&env);
    test_pure_pbrs_and_overflow(&env);
    test_own_cycle_obs(&env);
    test_drills(&env);
    test_drill_wave2(&env);
    printf("ALL SCENARIO / SPELL VALUE / TRADE TESTS PASSED\n");
    return 0;
}
