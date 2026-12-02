// Unit tests & throughput benchmark for multi-deck Clash Royale (40 cards, 9 meta decks).
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include "clash26.h"

static void pick_random_legal(const unsigned char* mask, unsigned int* rng, float* out_act) {
    int legal_c[CARD_ACT_N];
    int nc = 0;
    for (int c = 0; c < CARD_ACT_N; c++) {
        if (mask[c]) {
            legal_c[nc++] = c;
        }
    }
    assert(nc > 0);
    int card_act = legal_c[rand_r(rng) % (unsigned int)nc];
    int tile_act = 0;
    if (card_act > 0 && card_act <= HAND_N) {   // CARD_ACT_ABILITY takes no tile
        unsigned char bit = (unsigned char)(1u << (card_act - 1));
        int legal_t[GRID_CELLS];
        int nt = 0;
        for (int t = 0; t < GRID_CELLS; t++) {
            if (mask[CARD_ACT_N + t] & bit) {
                legal_t[nt++] = t;
            }
        }
        assert(nt > 0);
        tile_act = legal_t[rand_r(rng) % (unsigned int)nt];
    }
    out_act[0] = (float)card_act;
    out_act[1] = (float)tile_act;
}

// Procedural decks, randomized levels, focus side and deploy-delay jitter (fine-tune DR).
static void test_domain_randomization(void) {
    obs_t obs[2][OBS_SIZE];
    unsigned char mask[2][MASK_SIZE];
    float act[2][NUM_ATNS] = {{0, 0}, {0, 0}};
    float rew[2] = {0, 0}, term[2] = {0, 0};
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "deploy_delay_min", 0.85f);
    dict_set(&kw, "deploy_delay_max", 1.35f);
    dict_set(&kw, "p0_deck", -1);
    dict_set(&kw, "p1_deck", -1);
    dict_set(&kw, "p0_level", -3);
    dict_set(&kw, "p1_level", -3);
    dict_set(&kw, "hog26_bias", 1.0f);
    dict_set(&kw, "focus_deck", DECK_GIANTBEAT);
    dict_set(&kw, "focus_side", 1);
    dict_set(&kw, "focus_opp_level", -4);
    dict_set(&kw, "proc_deck_frac", 1.0f);
    Env env;
    memset(&env, 0, sizeof(env));
    env.rng = 7;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    int distinct = 0;
    int8_t prev[DECK_N] = {0};
    for (int m = 0; m < 400; m++) {
        puf_reset(&env);
        // focus_side = 1: side 1 always GIANTBEAT at the user's levels (Tw 4), side 0 procedural.
        assert(env.sides[1].deck_id == DECK_GIANTBEAT && env.sides[1].tower_level == 4);
        assert(env.sides[0].deck_id == DECK_PROC);
        assert(env.sides[0].tower_level >= 3 && env.sides[0].tower_level <= 6);
        const int8_t* d = env.sides[0].deck;
        int win = 0, spells = 0, aa = 0, tank = 0, cyc = 0;
        for (int i = 0; i < DECK_N; i++) {
            assert(d[i] >= 0 && d[i] < NUM_CARDS);
            for (int j = 0; j < i; j++) assert(d[i] != d[j]);
            uint32_t f = CARDS[d[i]].flags;
            int w = c26_is_wincon(d[i]);
            win += w;
            spells += (f & F_SPELL) && !w;
            aa += !(f & F_SPELL) && !w && (f & F_ATK_AIR);
            for (int k = 0; k < C26_N_TANKISH; k++) tank += (C26_TANKISH[k] == d[i]);
            cyc += !(f & F_SPELL) && !w && CARDS[d[i]].cost <= 2.0f;
        }
        assert(win >= 1 && win <= 2 && spells >= 1 && spells <= 2 && aa >= 1 && tank >= 1 && cyc >= 1);
        if (memcmp(prev, d, DECK_N) != 0) distinct++;
        memcpy(prev, d, DECK_N);
        for (int s = 0; s < 2; s++) {
            assert(env.side_delay[s] >= 0.85f - 1e-4f && env.side_delay[s] <= 1.35f + 1e-4f);
        }
    }
    assert(distinct > 300);
    // Full random matches with procedural decks run clean.
    unsigned int rng = 11;
    int games = 0;
    for (int step = 0; step < 6000; step++) {
        pick_random_legal(mask[0], &rng, act[0]);
        pick_random_legal(mask[1], &rng, act[1]);
        puf_step(&env);
        games += term[0] > 0.5f;
    }
    assert(games >= 3 && env.invalids == 0);
    printf("Domain randomization verified (procedural decks valid, %d/400 distinct, DR levels Tw 3..6, "
        "focus side pinned, deploy delay 0.85-1.35 s, %d random games)\n", distinct, games);
}

int main(void) {
    obs_t obs[2][OBS_SIZE];
    unsigned char mask[2][MASK_SIZE];
    float act[2][NUM_ATNS] = {{0, 0}, {0, 0}};
    float rew[2] = {0, 0}, term[2] = {0, 0};

    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", DECK_HOG26);
    dict_set(&kw, "p1_deck", DECK_LAVALOON);
    dict_set(&kw, "hog26_bias", 0.5f);

    Env env;
    memset(&env, 0, sizeof(env));
    env.rng = 42;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);

    // 1. Verify decks, starting elixir (6.0), OBS_SIZE=5327, MASK_SIZE=582 (6 + 576 1x1 tiles!)
    assert(env.sides[0].deck_id == DECK_HOG26);
    assert(env.sides[1].deck_id == DECK_LAVALOON);
    assert(fabsf(env.sides[0].elixir - 6.0f) < 1e-4f);
    assert(GRID_X == 18 && GRID_Y == 32 && GRID_CELLS == 576);
#ifdef CLASH26_V6
    assert(OBS_SIZE == 5411 && MASK_SIZE == 582 && NUM_ATNS == 2 && NUM_CARDS == 109);
#else
    assert(OBS_SIZE == 5327 && MASK_SIZE == 582 && NUM_ATNS == 2 && NUM_CARDS == 109);
#endif
    printf("init multi-deck 1x1-tile (HOG26 vs LAVALOON) verified (OBS_SIZE=%d, MASK=%d, GRID=%dx%d, CARDS=%d, DECKS=%d)\n",
        OBS_SIZE, MASK_SIZE, GRID_X, GRID_Y, NUM_CARDS, NUM_DECKS);

    // 2. Air vs Ground immunity: Ground-only Knight/Cannon/Log CANNOT hit Balloon; Musketeer CAN!
    reset_match(&env);
    spawn_unit(&env, 1, CARD_BALLOON, 9.0f, 12.0f);
    spawn_unit(&env, 0, CARD_KNIGHT, 9.0f, 11.5f);
    spawn_unit(&env, 0, CARD_CANNON, 9.0f, 10.0f);
    env.units[0].deploy_timer = 0.0f;
    env.units[1].deploy_timer = 0.0f;
    env.units[2].deploy_timer = 0.0f;
    spawn_log_wave(&env, 0, 9.0f, 10.0f);
    act[0][0] = 0.0f; act[0][1] = 0.0f;
    act[1][0] = 0.0f; act[1][1] = 0.0f;
    // Keep Blue towers far/disabled so only Knight/Cannon/Log interact
    env.sides[0].towers[0].active = 0;
    env.sides[0].towers[1].active = 0;
    for (int t = 0; t < 6; t++) {
        puf_step(&env);
    }
    assert(fabsf(env.units[0].hp - CARDS[CARD_BALLOON].hp) < 1e-3f); // Untouched by ground-only units & Log!
    // Now spawn Musketeer (anti-air!) and verify she damages Balloon
    spawn_unit(&env, 0, CARD_MUSK, 9.0f, 8.0f);
    env.units[3].deploy_timer = 0.0f;
    for (int t = 0; t < 8; t++) {
        puf_step(&env);
    }
    assert(env.units[0].hp < CARDS[CARD_BALLOON].hp - 200.0f);
    printf("Air vs Ground layer verified (Balloon immune to Knight/Cannon/Log, hit by Musketeer)\n");

    // 3. Inferno Tower 3-tier ramp + Zap 0.5s stun reset!
    reset_match(&env);
    spawn_unit(&env, 0, CARD_INFERNO, 9.0f, 12.0f);
    spawn_unit(&env, 1, CARD_GOLEM, 9.0f, 16.0f);
    env.units[0].deploy_timer = 0.0f;
    env.units[1].deploy_timer = 0.0f;
    env.sides[0].towers[0].active = 0;
    env.sides[0].towers[1].active = 0;
    for (int t = 0; t < 18; t++) {
        puf_step(&env); // 4.5s continuous beam -> ramp_time >= 4.0s (Tier 3!)
    }
    assert(env.units[0].ramp_time >= 3.5f);
    assert(env.units[1].hp < CARDS[CARD_GOLEM].hp - 1200.0f);
    float p0 = 0.0f, p1 = 0.0f;
    cast_zap(&env, 1, 9.0f, 12.0f, &p0, &p1);
    assert(env.units[0].ramp_time < 0.01f && env.units[0].freeze_timer >= 0.49f);
    printf("Inferno Tower 3-tier ramp + Zap stun reset verified\n");

    // 4. Golem death nova + split into 2 Golemites, Lava Hound split into 6 Air Pups, Dark Prince shield
    reset_match(&env);
    spawn_unit(&env, 0, CARD_GOLEM, 9.0f, 14.0f);
    spawn_unit(&env, 0, CARD_LAVA, 5.0f, 14.0f);
    spawn_unit(&env, 0, CARD_DPRINCE, 13.0f, 14.0f);
    // Dark Prince shield (241) absorbs 842 PEKKA hit completely without touching HP!
    damage_unit(&env, 1, 2, 842.0f, &p0, &p1);
    assert(env.units[2].shield == 0.0f && env.units[2].hp == CARDS[CARD_DPRINCE].hp);
    // Kill Golem -> spawns 2 Golemites
    damage_unit(&env, 1, 0, 9999.0f, &p0, &p1);
    // Kill Lava Hound -> spawns 6 Lava Pups
    damage_unit(&env, 1, 1, 9999.0f, &p0, &p1);
    int golemite_cnt = 0, pup_cnt = 0;
    for (int i = 0; i < MAX_UNITS; i++) {
        if (env.units[i].alive && env.units[i].card == TOK_GOLEMITE) {
            golemite_cnt++;
        }
        if (env.units[i].alive && env.units[i].card == TOK_LAVAPUP) {
            pup_cnt++;
        }
    }
    assert(golemite_cnt == 2 && pup_cnt == 6);
    printf("Dark Prince shield, Golem->2 Golemites & Lava Hound->6 Pups verified\n");

    // 5. Hidden Tesla untargetable when idle + Poison 8s DoT + Lightning top-3 + Goblin Barrel + Miner
    reset_match(&env);
    spawn_unit(&env, 0, CARD_TESLA, 9.0f, 12.0f);
    env.units[0].deploy_timer = 0.0f;
    act[0][0] = 0.0f; act[0][1] = 0.0f;
    act[1][0] = 0.0f; act[1][1] = 0.0f;
    puf_step(&env); // No enemies in range -> Tesla hides underground!
    assert(env.units[0].hidden == 1);
    float tesla_hp = env.units[0].hp;
    cast_lightning(&env, 1, 9.0f, 12.0f, &p0, &p1);
    assert(fabsf(env.units[0].hp - tesla_hp) < 1e-3f); // Hidden Tesla immune to Lightning!

    // Goblin Barrel lands on Red Princess Tower -> spawns 3 Goblins
    env.deploy_delay = 0.0f;
    execute_card_spawn(&env, 0, CARD_GBARREL, 3.5f, 25.5f, &p0, &p1);
    for (int t = 0; t < 16; t++) {
        puf_step(&env);
    }
    assert(env.sides[1].towers[TOWER_LEFT].hp < PRINCESS_HP);

    // Poison ticks damage over 8s onto Red Right Princess Tower
    float rhp0 = env.sides[1].towers[TOWER_RIGHT].hp;
    execute_card_spawn(&env, 0, CARD_POISON, 14.5f, 25.5f, &p0, &p1);
    for (int t = 0; t < 34; t++) {
        puf_step(&env);
    }
    assert(rhp0 - env.sides[1].towers[TOWER_RIGHT].hp > 140.0f);
    printf("Hidden Tesla immunity, Goblin Barrel, Lightning & Poison 8s DoT verified\n");

    // 6. Test Hog 2.6 vs ALL 9 Meta Decks played by META-PRO bot (0 invalids!)
    dict_set(&kw, "num_agents", 1);
    dict_set(&kw, "num_bots", 1);
    dict_set(&kw, "bot_policy", BOT_META_PRO);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", DECK_HOG26);
    for (int d = 0; d < NUM_DECKS; d++) {
        dict_set(&kw, "p1_deck", d);
        memset(&env, 0, sizeof(env));
        env.rng = 200 + (unsigned int)d;
        puf_init(&env, &kw);
        env.agents[0].observations = obs[0];
        env.agents[0].actions = act[0];
        env.agents[0].rewards = &rew[0];
        env.agents[0].terminals = &term[0];
        env.agents[0].action_mask = mask[0];
        puf_reset(&env);
        unsigned int prng = 500 + (unsigned int)d;
        while (env.log.n < 3.0f) {
            pick_random_legal(mask[0], &prng, act[0]);
            puf_step(&env);
        }
        assert(env.log.invalids == 0.0f);
        printf("  HOG26 vs %-8s (META-PRO bot): 3 games OK | avg_len=%4.0f crowns=(%.1f vs %.1f)\n",
            DECK_NAMES[d], env.log.episode_length / env.log.n,
            env.log.crowns_0 / env.log.n, env.log.crowns_1 / env.log.n);
    }

    // 6b. Test mixed curriculum bot_policy=-1 with GIANTBEAT (deck 9) as P0
    dict_set(&kw, "bot_policy", -1);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", -1);
    memset(&env, 0, sizeof(env));
    env.rng = 321;
    puf_init(&env, &kw);
    env.agents[0].observations = obs[0];
    env.agents[0].actions = act[0];
    env.agents[0].rewards = &rew[0];
    env.agents[0].terminals = &term[0];
    env.agents[0].action_mask = mask[0];
    puf_reset(&env);
    int bot_seen[NUM_BOT_POLICIES] = {0};
    for (int k = 0; k < 40; k++) {
        reset_match(&env);
        assert(env.sides[0].deck_id == DECK_GIANTBEAT);
        assert(env.active_bot_policy >= 0 && env.active_bot_policy < NUM_BOT_POLICIES);
        bot_seen[env.active_bot_policy]++;
    }
    assert(bot_seen[BOT_META_PRO] > 0 && bot_seen[BOT_DEFENSIVE] > 0);
    printf("GIANTBEAT (deck 9) + mixed bot_policy=-1 verified (seen=%d/%d/%d/%d)\n",
        bot_seen[0], bot_seen[1], bot_seen[2], bot_seen[3]);

    // 6c. Verify fast LUT compute_action_mask matches reference cell_legal_for_card bit-for-bit
    // across ALL 64 tower masks, all 10 decks, open pockets, buildings, and both owners!
    for (int m = 0; m < 64; m++) {
        int d = m % NUM_DECKS;
        init_side(&env, 0, d);
        init_side(&env, 1, (d + 3) % NUM_DECKS);
        env.sides[0].elixir = 10.0f;
        env.sides[1].elixir = 10.0f;
        env.sides[0].towers[TOWER_LEFT].alive = (m & 1) ? 1 : 0;
        env.sides[0].towers[TOWER_RIGHT].alive = (m & 2) ? 1 : 0;
        env.sides[0].towers[TOWER_KING].alive = (m & 4) ? 1 : 0;
        env.sides[1].towers[TOWER_LEFT].alive = (m & 8) ? 1 : 0;
        env.sides[1].towers[TOWER_RIGHT].alive = (m & 16) ? 1 : 0;
        env.sides[1].towers[TOWER_KING].alive = (m & 32) ? 1 : 0;
        spawn_unit(&env, 0, CARD_CANNON, 9.0f, 11.0f);
        spawn_unit(&env, 1, CARD_TESLA, 9.0f, 21.0f);
        for (int ow = 0; ow < 2; ow++) {
            unsigned char fast_m[MASK_SIZE];
            compute_action_mask(&env, ow, fast_m);
            assert(fast_m[0] == 1);
            for (int s = 0; s < HAND_N; s++) {
                int cid = env.sides[ow].deck[s];
                unsigned char bit = (unsigned char)(1u << s);
                int any_ref = 0;
                for (int c = 0; c < GRID_CELLS; c++) {
                    int ref = (env.sides[ow].elixir + 1e-4f >= CARDS[cid].cost)
                        && cell_legal_for_card(&env, ow, cid, c);
                    if (ref) any_ref = 1;
                    int got = (fast_m[CARD_ACT_N + c] & bit) ? 1 : 0;
                    assert(got == ref);
                    // Non-anywhere cards MUST NEVER be legal inside river rows gy=15, 16!
                    int gy = c / GRID_X;
                    if (!(CARDS[cid].flags & F_ANYWHERE) && (gy == 15 || gy == 16)) {
                        assert(got == 0);
                    }
                }
                assert((int)fast_m[1 + s] == any_ref);
            }
        }
        memset(env.units, 0, sizeof(env.units));
        env.units_hi = 0;
    }
    printf("LUT compute_action_mask bit-exact parity verified across all 64 tower masks x 10 decks (sizeof(Env)=%zuB)!\n",
        sizeof(Env));

    // 6d. Benchmark Phase A (1-agent GIANTBEAT vs mixed bot_policy=-1) single-core throughput
    dict_set(&kw, "num_agents", 1);
    dict_set(&kw, "num_bots", 1);
    dict_set(&kw, "bot_policy", -1);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", -1);
    memset(&env, 0, sizeof(env));
    env.rng = 888;
    puf_init(&env, &kw);
    env.agents[0].observations = obs[0];
    env.agents[0].actions = act[0];
    env.agents[0].rewards = &rew[0];
    env.agents[0].terminals = &term[0];
    env.agents[0].action_mask = mask[0];
    puf_reset(&env);
    unsigned int brng = 1234;
    int bsteps = 100000;
    clock_t bt0 = clock();
    for (int i = 0; i < bsteps; i++) {
        pick_random_legal(mask[0], &brng, act[0]);
        puf_step(&env);
    }
    double bsec = (double)(clock() - bt0) / CLOCKS_PER_SEC;
    printf("Phase A (1-agent vs mixed bot) throughput: %.2fK env/agent steps/sec on 1 core | games=%.0f\n",
        bsteps / bsec / 1e3, env.log.n);
    assert(env.log.invalids == 0.0f);

    // 6e. Verify custom low-level profile (p0_level=-1: G4/M4/S2/Arw4/Arc3/V5/Min1/FB4, Tw4)
    // vs overleveled random opponents (p1_level=-2: Tw 4..6, cards 4..7) across all 12 decks!
    dict_set(&kw, "num_agents", 1);
    dict_set(&kw, "num_bots", 1);
    dict_set(&kw, "bot_policy", -1);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", -1);
    dict_set(&kw, "p0_level", -1);
    dict_set(&kw, "p1_level", -2);
    memset(&env, 0, sizeof(env));
    env.rng = 777;
    puf_init(&env, &kw);
    env.agents[0].observations = obs[0];
    env.agents[0].actions = act[0];
    env.agents[0].rewards = &rew[0];
    env.agents[0].terminals = &term[0];
    env.agents[0].action_mask = mask[0];
    puf_reset(&env);
    assert(env.sides[0].tower_level == 4);
    assert(fabsf(env.sides[0].towers[TOWER_LEFT].hp - 1750.0f) < 1e-2f);
    assert(fabsf(env.sides[0].towers[TOWER_LEFT].dmg - 62.0f) < 1e-2f);
    assert(fabsf(env.sides[0].towers[TOWER_KING].hp - 2904.0f) < 1e-2f);
    assert(env.sides[1].tower_level >= 4 && env.sides[1].tower_level <= 7);
    spawn_unit(&env, 0, CARD_GIANT, 9.0f, 10.0f);
    spawn_unit(&env, 0, CARD_VALK, 9.0f, 12.0f);
    spawn_unit(&env, 0, CARD_MINIONS, 9.0f, 14.0f);
    spawn_unit(&env, 0, CARD_SKEL, 9.0f, 8.0f);
    assert(fabsf(env.units[0].hp - CARDS[CARD_GIANT].hp * CARD_LVL_SCALE[7]) < 1e-2f);
    assert(fabsf(env.units[1].hp - CARDS[CARD_VALK].hp * CARD_LVL_SCALE[5]) < 1e-2f);
    assert(fabsf(env.units[2].hp - CARDS[CARD_MINIONS].hp * CARD_LVL_SCALE[5]) < 1e-2f);
    assert(fabsf(env.units[3].hp - CARDS[CARD_SKEL].hp * CARD_LVL_SCALE[5]) < 1e-2f);
    assert(env.units[2].hp > 125.0f && env.units[1].hp > 1080.0f);
    puf_reset(&env);
    unsigned int lrng = 909;
    while (env.log.n < 12.0f) {
        pick_random_legal(mask[0], &lrng, act[0]);
        puf_step(&env);
    }
    assert(env.log.invalids == 0.0f);
    printf("Custom low-level profile (G4/M4/S2/Arw4/Arc3/V5/Min1/FB4 vs Lv4-8 all %d decks) verified!\n",
        NUM_DECKS);

    // 6f. Verify symmetrized asymmetric-level self-play (p0_level=-3, p1_level=-3)
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "p0_deck", -1);
    dict_set(&kw, "p1_deck", -1);
    dict_set(&kw, "focus_deck", DECK_GIANTBEAT);
    dict_set(&kw, "hog26_bias", 0.65f);
    dict_set(&kw, "p0_level", -3);
    dict_set(&kw, "p1_level", -3);
    memset(&env, 0, sizeof(env));
    env.rng = 12345;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);
    int ud0 = 0, ud1 = 0, both_hi = 0;
    for (int k = 0; k < 200; k++) {
        reset_match(&env);
        int is_ud0 = (env.sides[0].tower_level == 4
            && fabsf(env.sides[0].card_scale[CARD_GIANT] - CARD_LVL_SCALE[7]) < 1e-4f
            && fabsf(env.sides[0].card_scale[CARD_ARROWS] - CARD_LVL_SCALE[6]) < 1e-4f
            && fabsf(env.sides[0].card_scale[CARD_FIREBALL] - CARD_LVL_SCALE[4]) < 1e-4f);
        int is_ud1 = (env.sides[1].tower_level == 4
            && fabsf(env.sides[1].card_scale[CARD_GIANT] - CARD_LVL_SCALE[7]) < 1e-4f
            && fabsf(env.sides[1].card_scale[CARD_ARROWS] - CARD_LVL_SCALE[6]) < 1e-4f
            && fabsf(env.sides[1].card_scale[CARD_FIREBALL] - CARD_LVL_SCALE[4]) < 1e-4f);
        assert(!(is_ud0 && is_ud1));
        if (is_ud0) {
            assert(env.sides[0].deck_id == DECK_GIANTBEAT && env.sides[0].tower_level == 4);
            ud0++;
        } else if (is_ud1) {
            assert(env.sides[1].deck_id == DECK_GIANTBEAT && env.sides[1].tower_level == 4);
            ud1++;
        } else {
            assert(env.sides[0].deck_id != DECK_GIANTBEAT && env.sides[1].deck_id != DECK_GIANTBEAT);
            both_hi++;
        }
    }
    assert(ud0 > 35 && ud1 > 35 && both_hi > 30);
    printf("Symmetrized asymmetric self-play (p0/p1_level=-3) verified (ud0=%d ud1=%d both_hi=%d)!\n",
        ud0, ud1, both_hi);

    // 6g. Verify v2 mechanics: Barbarians/Skarmy/Bomber/Wizard/Witch, Resource-Equity PBRS,
    // SPELL_WHIFF_PENALTY, and threat-sorted entity observation slots!
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", DECK_ARENA_WITCH);
    dict_set(&kw, "p0_level", 11);
    dict_set(&kw, "p1_level", 11);
    memset(&env, 0, sizeof(env));
    env.rng = 54321;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);
    // Resource-equity conservation on Giant back-of-king spawn (zero fake dip during deploy_delay!)
    env.sides[0].elixir = 10.0f;
    env.sides[0].deck[0] = CARD_GIANT;
    env.sides[0].deck[1] = CARD_FIREBALL;
    float eq_before = side_resource_equity(&env, 0);
    float pen0_t = 0.0f, pen1_t = 0.0f;
    play_card(&env, 0, 0, 0 * GRID_X + 8, &pen0_t, &pen1_t); // row 0, col 8 (behind King at 1x1!)
    float eq_pending = side_resource_equity(&env, 0);
    assert(fabsf(eq_pending - eq_before) < 1e-3f);
    for (int k = 0; k < 5; k++) {
        act[0][0] = 0; act[0][1] = 0;
        act[1][0] = 0; act[1][1] = 0;
        puf_step(&env);
    }
    int found_giant = 0;
    for (int i = 0; i < env.units_hi; i++) {
        if (env.units[i].alive && env.units[i].card == CARD_GIANT) {
            assert(fabsf(env.units[i].eq_value - 5.0f) < 1e-3f);
            found_giant = 1;
        }
    }
    assert(found_giant);

    // Spell whiff penalty: Fireball on empty corner -> pen0 <= -SPELL_WHIFF_PENALTY!
    reset_match(&env);
    env.sides[0].elixir = 10.0f;
    env.sides[0].deck[0] = CARD_FIREBALL;
    pen0_t = 0.0f;
    pen1_t = 0.0f;
    execute_card_spawn(&env, 0, CARD_FIREBALL, 1.0f, 16.0f, &pen0_t, &pen1_t);
    for (int k = 0; k < 40; k++) {
        step_physics(&env, PHYS_DT, &pen0_t, &pen1_t);
    }
    assert(pen0_t <= -SPELL_WHIFF_PENALTY + 1e-4f);

    // Barbarians x5 + equal-level Fireball one-shots them with NO whiff penalty!
    reset_match(&env);
    pen0_t = 0.0f;
    pen1_t = 0.0f;
    execute_card_spawn(&env, 1, CARD_BARBS, 9.0f, 18.0f, &pen0_t, &pen1_t);
    int n_barbs = 0;
    for (int i = 0; i < env.units_hi; i++) {
        if (env.units[i].alive && env.units[i].card == CARD_BARBS) {
            assert(fabsf(env.units[i].eq_value - 1.0f) < 1e-3f);
            n_barbs++;
        }
    }
    assert(n_barbs == 5);
    execute_card_spawn(&env, 0, CARD_FIREBALL, 9.0f, 18.0f, &pen0_t, &pen1_t);
    for (int k = 0; k < 60; k++) {
        step_physics(&env, PHYS_DT, &pen0_t, &pen1_t);
    }
    assert(pen0_t > -1e-4f); // no whiff penalty!
    int alive_barbs = 0;
    for (int i = 0; i < env.units_hi; i++) {
        if (env.units[i].alive && env.units[i].card == CARD_BARBS) alive_barbs++;
    }
    assert(alive_barbs == 0);

    // Skarmy x15 + Witch mobile spawner (spawns 4 free Skeletons with eq_value=0!)
    reset_match(&env);
    execute_card_spawn(&env, 1, CARD_SKARMY, 5.0f, 20.0f, &pen0_t, &pen1_t);
    int n_ska = 0;
    for (int i = 0; i < env.units_hi; i++) {
        if (env.units[i].alive && env.units[i].card == CARD_SKARMY) n_ska++;
    }
    assert(n_ska == 15);
    execute_card_spawn(&env, 0, CARD_WITCH, 9.0f, 6.0f, &pen0_t, &pen1_t);
    for (int k = 0; k < 60; k++) { // 3.0s (> deploy 1.0s + first_spawn 1.0s)
        step_physics(&env, PHYS_DT, &pen0_t, &pen1_t);
    }
    int witch_alive = 0, free_skels = 0;
    for (int i = 0; i < env.units_hi; i++) {
        if (env.units[i].alive && env.units[i].owner == 0) {
            if (env.units[i].card == CARD_WITCH) witch_alive = 1;
            if (env.units[i].card == CARD_SKEL && env.units[i].eq_value == 0.0f) free_skels++;
        }
    }
    assert(witch_alive && free_skels >= 4);

    // Threat-sorted entity obs: far enemy spawned FIRST (y=24), near enemy spawned SECOND (y=6)
    // -> near enemy MUST appear in enemy entity slot 0!
    reset_match(&env);
    spawn_unit_val(&env, 1, CARD_WIZARD, 4.0f, 24.0f, 5.0f);
    spawn_unit_val(&env, 1, CARD_BOMBER, 14.0f, 6.0f, 2.0f);
    sync_obs_and_masks(&env);
    int ents_off = OBS_GLOBAL + OBS_TOWERS + OBS_HAND + OBS_NEXT + OBS_OPP_TRACK + OBS_GRID;
    int e0_off = ents_off + ENTITY_SLOTS * ENTITY_FEAT;
    int e1_off = e0_off + ENTITY_FEAT;
    assert(obs[0][e0_off + 1] < obs[0][e1_off + 1]); // closest threat first!
    assert(fabsf((float)obs[0][e0_off + 1] - (6.0f / ARENA_H)) < 1e-3f);

    // v3 Combat-trade shaping: Giant (F_TGT_BLDG) is EXEMPT from negative combat_trade,
    // while non-tank combat troops (Archers/Valkyrie/Barbarians) produce exact zero-sum trade!
    reset_match(&env);
    spawn_unit_val(&env, 0, CARD_GIANT, 9.0f, 10.0f, 5.0f);
    spawn_unit_val(&env, 1, CARD_BARBS, 9.0f, 18.0f, 1.0f);
    float dummy_p0 = 0.0f, dummy_p1 = 0.0f;
    damage_unit(&env, 1, 0, 500.0f, &dummy_p0, &dummy_p1); // Giant takes 500 dmg -> EXEMPT!
    assert(fabsf(env.sides[0].combat_trade) < 1e-6f && fabsf(env.sides[1].combat_trade) < 1e-6f);
    damage_unit(&env, 0, 1, CARDS[CARD_BARBS].hp, &dummy_p0, &dummy_p1); // Barbarian dies -> +1.0 / -1.0!
    assert(fabsf(env.sides[0].combat_trade - 1.0f) < 1e-4f);
    assert(fabsf(env.sides[1].combat_trade + 1.0f) < 1e-4f);
    printf("v3 mechanics verified (Barbs/Skarmy/Bomber/Wizard/Witch, Tank-exempt Combat-Trade, Whiff=0.015, Sorted obs)!\n");

    // 6h. Verify v4 exact 1x1-tile (18x32) pro defense geometry:
    //   (a) Exact 4-3 Cannon pull (gx=10, gy=11 -> x=10.5, y=11.5) pulls left-bridge Hog into BOTH Princess Towers!
    //   (b) Exact 1x1 cross-lane kite (gx=9, gy=12 -> x=9.5, y=12.5) pulls left-lane PEKKA across midline x=9.0!
    reset_match(&env);
    env.deploy_delay = 0.0f;
    assert(cell_legal_for_card(&env, 0, CARD_CANNON, 11 * GRID_X + 10));
    spawn_unit_val(&env, 1, CARD_HOG, 3.5f, 15.5f, 4.0f);
    env.units[0].deploy_timer = 0.0f;
    float cx43, cy43;
    cell_to_ego_xy(11 * GRID_X + 10, &cx43, &cy43);
    assert(fabsf(cx43 - 10.5f) < 1e-4f && fabsf(cy43 - 11.5f) < 1e-4f);
    spawn_unit_val(&env, 0, CARD_CANNON, cx43, cy43, 3.0f);
    env.units[1].deploy_timer = 0.0f;
    int both_towers_fired = 0;
    float hog_max_x = 0.0f;
    for (int k = 0; k < 20; k++) {
        act[0][0] = 0; act[0][1] = 0;
        act[1][0] = 0; act[1][1] = 0;
        puf_step(&env);
        if (env.units[0].alive && env.units[0].x > hog_max_x) {
            hog_max_x = env.units[0].x;
        }
        if (env.sides[0].towers[TOWER_LEFT].target_unit == 0
                && env.sides[0].towers[TOWER_RIGHT].target_unit == 0) {
            both_towers_fired = 1;
        }
    }
    assert(hog_max_x > 8.5f && both_towers_fired);
    assert(env.sides[0].towers[TOWER_LEFT].hp == PRINCESS_HP); // ZERO tower damage!

    // Cross-lane 1x1 kiting: left-lane PEKKA pulled across midline x=9.0 by Ice Golem at (gx=9, gy=12)!
    reset_match(&env);
    env.deploy_delay = 0.0f;
    spawn_unit_val(&env, 1, CARD_PEKKA, 4.5f, 13.5f, 7.0f);
    env.units[0].deploy_timer = 0.0f;
    float kx, ky;
    cell_to_ego_xy(12 * GRID_X + 9, &kx, &ky);
    assert(fabsf(kx - 9.5f) < 1e-4f && fabsf(ky - 12.5f) < 1e-4f);
    spawn_unit_val(&env, 0, CARD_IGOLEM, kx, ky, 2.0f);
    env.units[1].deploy_timer = 0.0f;
    float pekka_max_x = 0.0f;
    for (int k = 0; k < 40; k++) {
        act[0][0] = 0; act[0][1] = 0;
        act[1][0] = 0; act[1][1] = 0;
        puf_step(&env);
        if (env.units[0].alive && env.units[0].x > pekka_max_x) {
            pekka_max_x = env.units[0].x;
        }
    }
    assert(pekka_max_x > 9.0f); // PEKKA crossed midline into opposite lane!
    printf("v4 1x1-tile pro defense geometry verified (4-3 Cannon pull -> BOTH towers, 0 dmg; PEKKA kited to x=%.2f > 9.0)!\n",
        pekka_max_x);

    dict_set(&kw, "p0_level", 11);
    dict_set(&kw, "p1_level", 11);

    // 7. Symmetric General+focus_deck 2-agent self-play throughput benchmark (1 core, all 10 meta decks!)
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "p0_deck", -1);
    dict_set(&kw, "p1_deck", -1);
    dict_set(&kw, "focus_deck", DECK_GIANTBEAT);
    dict_set(&kw, "hog26_bias", 0.65f);
    memset(&env, 0, sizeof(env));
    env.rng = 999;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);
    unsigned int prng = 4242;
    int steps = 100000;
    int deck_seen[NUM_DECKS] = {0};
    clock_t t0 = clock();
    for (int i = 0; i < steps; i++) {
        deck_seen[env.sides[0].deck_id]++;
        deck_seen[env.sides[1].deck_id]++;
        pick_random_legal(mask[0], &prng, act[0]);
        pick_random_legal(mask[1], &prng, act[1]);
        puf_step(&env);
        assert(rew[0] + rew[1] <= 1e-4f);
    }
    double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
    for (int d = 0; d < NUM_DECKS; d++) {
        assert(deck_seen[d] > 0);
    }
    printf("2-agent multi-deck self-play throughput: %.2fK env steps/sec (%.2fK agent steps/sec on 1 core) | games=%.0f\n",
        steps / sec / 1e3, 2.0 * steps / sec / 1e3, env.log.n * 0.5);
    assert(env.log.n > 60.0f);
    assert(env.log.invalids == 0.0f);

    puf_close(&env);
    dict_clear(&kw);
    test_domain_randomization();
    printf("ALL MULTI-DECK CLASH ROYALE (40 CARDS / 9 ARCHETYPES) TESTS PASSED!\n");
    return 0;
}
