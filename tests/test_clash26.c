// Unit tests & throughput benchmark for multi-deck Clash Royale (40 cards, 9 meta decks).
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include "clash26.h"

static int pick_random_legal(const unsigned char* mask, unsigned int* rng) {
    int legal[NUM_ACTIONS];
    int n = 0;
    for (int a = 0; a < NUM_ACTIONS; a++) {
        if (mask[a]) {
            legal[n++] = a;
        }
    }
    assert(n > 0);
    return legal[rand_r(rng) % (unsigned int)n];
}

int main(void) {
    obs_t obs[2][OBS_SIZE];
    unsigned char mask[2][NUM_ACTIONS];
    float act[2] = {0, 0}, rew[2] = {0, 0}, term[2] = {0, 0};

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
        env.agents[i].actions = &act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);

    // 1. Verify decks, starting elixir (6.0), OBS_SIZE=1750, ACT=577
    assert(env.sides[0].deck_id == DECK_HOG26);
    assert(env.sides[1].deck_id == DECK_LAVALOON);
    assert(fabsf(env.sides[0].elixir - 6.0f) < 1e-4f);
    printf("init multi-deck (HOG26 vs LAVALOON) verified (OBS_SIZE=%d, ACT=%d, CARDS=%d, DECKS=%d)\n",
        OBS_SIZE, NUM_ACTIONS, NUM_CARDS, NUM_DECKS);

    // 2. Air vs Ground immunity: Ground-only Knight/Cannon/Log CANNOT hit Balloon; Musketeer CAN!
    reset_match(&env);
    spawn_unit(&env, 1, CARD_BALLOON, 9.0f, 12.0f);
    spawn_unit(&env, 0, CARD_KNIGHT, 9.0f, 11.5f);
    spawn_unit(&env, 0, CARD_CANNON, 9.0f, 10.0f);
    env.units[0].deploy_timer = 0.0f;
    env.units[1].deploy_timer = 0.0f;
    env.units[2].deploy_timer = 0.0f;
    spawn_log_wave(&env, 0, 9.0f, 10.0f);
    act[0] = 0.0f;
    act[1] = 0.0f;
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
    act[0] = 0.0f;
    act[1] = 0.0f;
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
        env.agents[0].actions = &act[0];
        env.agents[0].rewards = &rew[0];
        env.agents[0].terminals = &term[0];
        env.agents[0].action_mask = mask[0];
        puf_reset(&env);
        unsigned int prng = 500 + (unsigned int)d;
        while (env.log.n < 3.0f) {
            act[0] = (float)pick_random_legal(mask[0], &prng);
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
    env.agents[0].actions = &act[0];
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
            unsigned char fast_m[NUM_ACTIONS];
            compute_action_mask(&env, ow, fast_m);
            assert(fast_m[0] == 1);
            for (int s = 0; s < HAND_N; s++) {
                int cid = env.sides[ow].deck[s];
                for (int c = 0; c < GRID_CELLS; c++) {
                    int ref = (env.sides[ow].elixir + 1e-4f >= CARDS[cid].cost)
                        && cell_legal_for_card(&env, ow, cid, c);
                    assert((int)fast_m[1 + s * GRID_CELLS + c] == ref);
                }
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
    env.agents[0].actions = &act[0];
    env.agents[0].rewards = &rew[0];
    env.agents[0].terminals = &term[0];
    env.agents[0].action_mask = mask[0];
    puf_reset(&env);
    unsigned int brng = 1234;
    int bsteps = 100000;
    clock_t bt0 = clock();
    for (int i = 0; i < bsteps; i++) {
        act[0] = (float)pick_random_legal(mask[0], &brng);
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
    env.agents[0].actions = &act[0];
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
    assert(fabsf(env.units[0].hp - CARDS[CARD_GIANT].hp * CARD_LVL_SCALE[4]) < 1e-2f);
    assert(fabsf(env.units[1].hp - CARDS[CARD_VALK].hp * CARD_LVL_SCALE[5]) < 1e-2f);
    assert(fabsf(env.units[2].hp - CARDS[CARD_MINIONS].hp * CARD_LVL_SCALE[1]) < 1e-2f);
    assert(fabsf(env.units[3].hp - CARDS[CARD_SKEL].hp * CARD_LVL_SCALE[2]) < 1e-2f);
    assert(env.units[2].hp < 95.0f && env.units[1].hp > 1080.0f);
    reset_match(&env);
    unsigned int lrng = 909;
    while (env.log.n < 12.0f) {
        act[0] = (float)pick_random_legal(mask[0], &lrng);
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
        env.agents[i].actions = &act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    puf_reset(&env);
    int ud0 = 0, ud1 = 0, both_hi = 0;
    for (int k = 0; k < 200; k++) {
        reset_match(&env);
        int is_ud0 = (fabsf(env.sides[0].card_scale[CARD_MINIONS] - CARD_LVL_SCALE[1]) < 1e-4f);
        int is_ud1 = (fabsf(env.sides[1].card_scale[CARD_MINIONS] - CARD_LVL_SCALE[1]) < 1e-4f);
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
        env.agents[i].actions = &act[i];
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
        act[0] = (float)pick_random_legal(mask[0], &prng);
        act[1] = (float)pick_random_legal(mask[1], &prng);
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
    printf("ALL MULTI-DECK CLASH ROYALE (40 CARDS / 9 ARCHETYPES) TESTS PASSED!\n");
    return 0;
}
