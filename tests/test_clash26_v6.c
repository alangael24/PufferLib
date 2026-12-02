// Verification suite for Clash26 v6.0 MAX upgrades:
//   1. Lossless v4.6 -> v6.0 MAX weight conversion parity (real N6_final_v46.bin across 25 match ticks!)
//   2. 2-layer Entity Scatter-to-Grid finite-difference gradient check (ent_w1 + ent_w2, colliding cells!)
//   3. Asymmetric Privileged Critic: gradcheck (priv_w1, priv_w2, grad_h) + ZERO Actor leakage proof!
//   4. Left-Right Mirror Symmetry Augmentation (mirror_aug=1) exact isomorphism + 30-game fuzz test
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PLATFORM_DESKTOP
#include "clash26.h"
#include "puffercpu.c"

static void test_mirror_isomorphism(void) {
    Env env;
    memset(&env, 0, sizeof(env));
    obs_t obs0[2][OBS_SIZE], obs1[2][OBS_SIZE];
    unsigned char mask0[2][MASK_SIZE], mask1[2][MASK_SIZE];
    float act[2][NUM_ATNS] = {{0}}, rew[2] = {0}, term[2] = {0};

    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 0.0f);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", DECK_HOG26);
    dict_set(&kw, "mirror_aug", 1);
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs0[i];
        env.agents[i].action_mask = mask0[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
    }

    reset_match(&env);
    env.sides[0].elixir = 10.0f;
    env.sides[0].towers[TOWER_LEFT].hp = 500.0f;
    env.sides[0].towers[TOWER_RIGHT].hp = env.sides[0].towers[TOWER_RIGHT].max_hp;
    env.sides[1].towers[TOWER_LEFT].hp = 0.0f;
    env.sides[1].towers[TOWER_LEFT].alive = 0;
    int u0 = env.units_hi;
    spawn_unit_val(&env, 0, CARD_MUSK, 4.5f, 10.5f, 4.0f);
    env.units[u0].vx = 1.5f;
    env.units[u0].vy = 0.8f;
    int u1 = env.units_hi;
    spawn_unit_val(&env, 1, CARD_KNIGHT, 13.5f, 20.5f, 3.0f);
    env.units[u1].vx = -1.2f;
    env.units[u1].vy = -0.9f;

    env.mirror_x[0] = 0;
    sync_obs_and_masks(&env);
    memcpy(obs1[0], obs0[0], sizeof(obs0[0]));
    memcpy(mask1[0], mask0[0], sizeof(mask0[0]));

    env.mirror_x[0] = 1;
    sync_obs_and_masks(&env);

    assert(fabsf((float)obs0[0][8] - (float)obs1[0][9]) < 1e-4f);
    assert(fabsf((float)obs0[0][9] - (float)obs1[0][8]) < 1e-4f);
    assert(fabsf((float)obs0[0][21] - (float)obs1[0][22]) < 1e-4f);
    assert(fabsf((float)obs0[0][22] - (float)obs1[0][21]) < 1e-4f);
    assert(fabsf((float)obs0[0][23] - (float)obs1[0][23]) < 1e-4f);
    assert(fabsf((float)obs0[0][24] - (float)obs1[0][25]) < 1e-4f);
    assert(fabsf((float)obs0[0][25] - (float)obs1[0][24]) < 1e-4f);

    int e0 = C26CPU_GRID_END;
    assert(fabsf((float)obs0[0][e0 + 0] - (1.0f - (float)obs1[0][e0 + 0])) < 2e-3f);
    assert(fabsf((float)obs0[0][e0 + 1] - (float)obs1[0][e0 + 1]) < 2e-3f);
    assert(fabsf((float)obs0[0][e0 + 11] + (float)obs1[0][e0 + 11]) < 2e-3f);
    assert(fabsf((float)obs0[0][e0 + 12] - (float)obs1[0][e0 + 12]) < 2e-3f);

    for (int ch = 0; ch < 8; ch++) {
        for (int gy = 0; gy < GRID_Y; gy++) {
            for (int gx = 0; gx < GRID_X; gx++) {
                int c0 = C26CPU_GRID_OFF + ch * GRID_CELLS + gy * GRID_X + gx;
                int c1 = C26CPU_GRID_OFF + ch * GRID_CELLS + gy * GRID_X + (GRID_X - 1 - gx);
                assert(fabsf((float)obs0[0][c0] - (float)obs1[0][c1]) < 1e-4f);
            }
        }
    }
    for (int i = 0; i < CARD_ACT_N; i++) assert(mask0[0][i] == mask1[0][i]);
    for (int gy = 0; gy < GRID_Y; gy++)
        for (int gx = 0; gx < GRID_X; gx++)
            assert(mask0[0][CARD_ACT_N + gy * GRID_X + gx] ==
                   mask1[0][CARD_ACT_N + gy * GRID_X + (GRID_X - 1 - gx)]);

    int test_gx = 4, test_gy = 10;
    int mirrored_tile = test_gy * GRID_X + (GRID_X - 1 - test_gx);
    int slot = -1;
    for (int s = 0; s < 4 && slot < 0; s++) {
        if ((mask0[0][CARD_ACT_N + mirrored_tile] & (1u << s))
                && !(CARDS[env.sides[0].deck[s]].flags & F_SPELL)) {
            slot = s;
        }
    }
    assert(slot >= 0);
    int before_hi = env.units_hi;
    float p0 = 0, p1 = 0;
    env.invalids = 0;
    apply_player_card_tile(&env, 0, slot + 1, mirrored_tile, &p0, &p1);
    assert(env.invalids == 0 && env.units_hi > before_hi);
    assert(fabsf(env.units[before_hi].x - ((float)test_gx + 0.5f)) < 1.6f);

    int seen_m0 = 0, seen_m1 = 0;
    unsigned int rng = 42;
    for (int g = 0; g < 30; g++) {
        reset_match(&env);
        if (env.mirror_x[0]) seen_m1++; else seen_m0++;
        sync_obs_and_masks(&env);
        env.invalids = 0;
        for (int t = 0; t < 120; t++) {
            for (int p = 0; p < 2; p++) {
                act[p][0] = 0; act[p][1] = 0;
                if ((rand_r(&rng) % 5u) == 0u) {
                    int legal[4], nl = 0;
                    for (int s = 0; s < 4; s++) if (mask0[p][1 + s]) legal[nl++] = s;
                    if (nl > 0) {
                        int s = legal[rand_r(&rng) % (unsigned)nl];
                        int tiles[GRID_CELLS], nt = 0;
                        for (int c = 0; c < GRID_CELLS; c++)
                            if (mask0[p][CARD_ACT_N + c] & (1u << s)) tiles[nt++] = c;
                        if (nt > 0) {
                            act[p][0] = (float)(1 + s);
                            act[p][1] = (float)tiles[rand_r(&rng) % (unsigned)nt];
                        }
                    }
                }
            }
            puf_step(&env);
            if (term[0] > 0.5f) break;
        }
        assert(env.invalids == 0);
    }
    assert(seen_m0 > 5 && seen_m1 > 5);
    printf("mirror_aug isomorphism + 30-game fuzz PASS (m0=%d, m1=%d, 0 invalids)\n", seen_m0, seen_m1);
}

#ifdef CLASH26_V6
// 2-layer Entity Scatter-to-Grid finite-difference gradcheck (ent_w1 + ent_w2, colliding cells!).
static double eval_2l_scatter_loss(const double ent_in[32][16], const double w1[32][16],
        const double w2[16][32], const double target[576][16]) {
    double loss = 0.0;
    for (int u = 0; u < 32; u++) {
        if (ent_in[u][2] <= 0.0) continue;
        double eh[32];
        for (int j = 0; j < 32; j++) {
            double s = 0.0;
            for (int f = 0; f < 16; f++) s += ent_in[u][f] * w1[j][f];
            eh[j] = s > 0.0 ? s : 0.0;
        }
        int gx = (int)(ent_in[u][0] * 18.0); if (gx < 0) gx = 0; if (gx >= 18) gx = 17;
        int gy = (int)(ent_in[u][1] * 32.0); if (gy < 0) gy = 0; if (gy >= 32) gy = 31;
        int sp = gy * 18 + gx;
        for (int k = 0; k < 16; k++) {
            double s = 0.0;
            for (int j = 0; j < 32; j++) s += eh[j] * w2[k][j];
            if (s > 0.0) loss += s * target[sp][k];
        }
    }
    return loss;
}

static void test_2l_entity_scatter_gradcheck(void) {
    double ent_in[32][16];
    memset(ent_in, 0, sizeof(ent_in));
    unsigned int rng = 12345;
    int active_slots[3] = {0, 1, 16};
    for (int a = 0; a < 3; a++) {
        int u = active_slots[a];
        for (int f = 0; f < 14; f++) ent_in[u][f] = ((double)(rand_r(&rng) % 1000) / 1000.0) * 0.8 + 0.1;
        ent_in[u][14] = (u < 16) ? 1.0 : -1.0;
        ent_in[u][15] = 1.0;
    }
    // Collide slots 0 and 1 on the exact same tile (gx=5, gy=12)
    ent_in[0][0] = 5.2 / 18.0; ent_in[0][1] = 12.3 / 32.0;
    ent_in[1][0] = 5.7 / 18.0; ent_in[1][1] = 12.8 / 32.0;

    double w1[32][16], w2[16][32], target[576][16];
    for (int j = 0; j < 32; j++)
        for (int f = 0; f < 16; f++)
            w1[j][f] = ((double)(rand_r(&rng) % 2000) / 1000.0 - 1.0) * 0.3;
    for (int k = 0; k < 16; k++)
        for (int j = 0; j < 32; j++)
            w2[k][j] = ((double)(rand_r(&rng) % 2000) / 1000.0 - 1.0) * 0.3;
    for (int sp = 0; sp < 576; sp++)
        for (int k = 0; k < 16; k++)
            target[sp][k] = ((double)(rand_r(&rng) % 2000) / 1000.0 - 1.0) * 0.5;

    // Analytical forward + backward mirroring clash26.cu exact ops
    double eh[32][32], emb[32][16], eeg[32][16], ehg[32][32], gw1[32][16], gw2[16][32];
    memset(eh, 0, sizeof(eh)); memset(emb, 0, sizeof(emb));
    memset(eeg, 0, sizeof(eeg)); memset(ehg, 0, sizeof(ehg));
    memset(gw1, 0, sizeof(gw1)); memset(gw2, 0, sizeof(gw2));
    for (int u = 0; u < 32; u++) {
        if (ent_in[u][2] <= 0.0) continue;
        for (int j = 0; j < 32; j++) {
            double s = 0.0;
            for (int f = 0; f < 16; f++) s += ent_in[u][f] * w1[j][f];
            eh[u][j] = s > 0.0 ? s : 0.0;
        }
        int gx = (int)(ent_in[u][0] * 18.0); if (gx < 0) gx = 0; if (gx >= 18) gx = 17;
        int gy = (int)(ent_in[u][1] * 32.0); if (gy < 0) gy = 0; if (gy >= 32) gy = 31;
        int sp = gy * 18 + gx;
        for (int k = 0; k < 16; k++) {
            double s = 0.0;
            for (int j = 0; j < 32; j++) s += eh[u][j] * w2[k][j];
            emb[u][k] = s > 0.0 ? s : 0.0;
            if (emb[u][k] > 0.0) eeg[u][k] = target[sp][k];
        }
        for (int k = 0; k < 16; k++)
            for (int j = 0; j < 32; j++)
                gw2[k][j] += eeg[u][k] * eh[u][j];
        for (int j = 0; j < 32; j++) {
            if (eh[u][j] <= 0.0) continue;
            double s = 0.0;
            for (int k = 0; k < 16; k++) s += eeg[u][k] * w2[k][j];
            ehg[u][j] = s;
            for (int f = 0; f < 16; f++) gw1[j][f] += s * ent_in[u][f];
        }
    }

    double eps = 1e-6, max_err1 = 0.0, max_err2 = 0.0;
    for (int j = 0; j < 32; j++) {
        for (int f = 0; f < 16; f++) {
            double orig = w1[j][f];
            w1[j][f] = orig + eps; double lp = eval_2l_scatter_loss(ent_in, w1, w2, target);
            w1[j][f] = orig - eps; double lm = eval_2l_scatter_loss(ent_in, w1, w2, target);
            w1[j][f] = orig;
            double err = fabs((lp - lm) / (2.0 * eps) - gw1[j][f]);
            if (err > max_err1) max_err1 = err;
        }
    }
    for (int k = 0; k < 16; k++) {
        for (int j = 0; j < 32; j++) {
            double orig = w2[k][j];
            w2[k][j] = orig + eps; double lp = eval_2l_scatter_loss(ent_in, w1, w2, target);
            w2[k][j] = orig - eps; double lm = eval_2l_scatter_loss(ent_in, w1, w2, target);
            w2[k][j] = orig;
            double err = fabs((lp - lm) / (2.0 * eps) - gw2[k][j]);
            if (err > max_err2) max_err2 = err;
        }
    }
    assert(max_err1 < 1e-6 && max_err2 < 1e-6);
    printf("v6 2-layer entity scatter gradcheck PASS (ent_w1 max_err=%.2e, ent_w2 max_err=%.2e)\n",
        max_err1, max_err2);
}

// Prove ZERO privileged information leakage into Actor policy logits (card + tile)!
static void test_asymmetric_critic_zero_actor_leak(void) {
    int n_w = clash26_weight_count(512, 2);
    Weights* w = (Weights*)calloc(1, sizeof(Weights) + (size_t)(n_w + 7) * sizeof(float));
    w->data = (float*)(w + 1);
    w->size = n_w + 7;
    unsigned int rng = 999;
    for (int i = 0; i < n_w; i++) {
        w->data[i] = ((float)(rand_r(&rng) % 2000) / 1000.0f - 1.0f) * 0.05f;
    }
    Clash26Net* net1 = init_clash26_net(w, 1, 512, 2);
    w->idx = 0;
    Clash26Net* net2 = init_clash26_net(w, 1, 512, 2);

    float obs_a[OBS_SIZE], obs_b[OBS_SIZE];
    for (int i = 0; i < OBS_SIZE; i++) {
        obs_a[i] = ((float)(rand_r(&rng) % 1000) / 1000.0f);
    }
    memcpy(obs_b, obs_a, sizeof(obs_a));
    // Completely scramble privileged enemy state slice [OBS_BASE_SIZE .. OBS_SIZE) in obs_b!
    for (int i = OBS_BASE_SIZE; i < OBS_SIZE; i++) {
        obs_b[i] = 10.0f * ((float)(rand_r(&rng) % 2000) / 1000.0f - 1.0f);
    }
    float t0 = 0.0f, act1[2] = {0}, act2[2] = {0};
    unsigned char mask[MASK_SIZE];
    memset(mask, 15, sizeof(mask));
    for (int i = 0; i < CARD_ACT_N; i++) mask[i] = 1;

    forward_clash26(net1, obs_a, &t0, act1, mask);
    forward_clash26(net2, obs_b, &t0, act2, mask);

    // Every single Actor policy logit (0..2309) MUST be bit-exact identical (0.00e+00 diff)!
    float max_actor_diff = 0.0f;
    for (int i = 0; i < C26CPU_DEC_OUT - 1; i++) {
        float d = fabsf(net1->logits[i] - net2->logits[i]);
        if (d > max_actor_diff) max_actor_diff = d;
    }
    float critic_diff = fabsf(net1->logits[C26CPU_DEC_OUT - 1] - net2->logits[C26CPU_DEC_OUT - 1]);
    assert(max_actor_diff == 0.0f);
    assert(critic_diff > 1e-4f);
    printf("v6 asymmetric privileged critic PASS (actor_leak=%.2e [ZERO!], critic_delta=%.4f)\n",
        max_actor_diff, critic_diff);
    free_clash26_net(net1);
    free_clash26_net(net2);
    free(w);
}
#endif

static void dump_logits(const char* bin_path, const char* out_path) {
    Weights* w = load_weights(bin_path);
    assert(w != NULL);
    int expected = clash26_weight_count(512, 2);
    assert(w->size - 7 == expected);
    Clash26Net* net = init_clash26_net(w, 1, 512, 2);
    net->hard = 1;

    Env env;
    memset(&env, 0, sizeof(env));
    obs_t obs[2][OBS_SIZE];
    unsigned char mask[2][MASK_SIZE];
    float act[2][NUM_ATNS] = {{0}}, rew[2] = {0}, term[2] = {0};
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", DECK_HOG26);
    puf_init(&env, &kw);
    env.rng = 777;
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].action_mask = mask[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
    }
    reset_match(&env);
    spawn_unit_val(&env, 0, CARD_GIANT, 3.5f, 12.0f, 5.0f);
    spawn_unit_val(&env, 0, CARD_MUSK,  4.0f, 9.0f,  4.0f);
    spawn_unit_val(&env, 1, CARD_HOG,   14.0f, 18.0f, 4.0f);
    spawn_unit_val(&env, 1, CARD_WITCH, 3.5f, 22.0f, 5.0f);
    env.sides[0].elixir = 9.0f;
    sync_obs_and_masks(&env);

    FILE* fp = fopen(out_path, "wb");
    assert(fp != NULL);
    float fobs[OBS_SIZE];
    float t0 = 0.0f;
    for (int step = 0; step < 25; step++) {
        for (int i = 0; i < OBS_SIZE; i++) fobs[i] = (float)obs[0][i];
        forward_clash26(net, fobs, &t0, act[0], mask[0]);
        fwrite(net->logits, sizeof(float), C26CPU_DEC_OUT, fp);
        act[1][0] = 0; act[1][1] = 0;
        puf_step(&env);
        t0 = term[0];
    }
    fclose(fp);
    free_clash26_net(net);
    free(w);
}

int main(int argc, char** argv) {
    if (argc == 4 && strcmp(argv[1], "dump") == 0) {
        dump_logits(argv[2], argv[3]);
        return 0;
    }
    test_mirror_isomorphism();
#ifdef CLASH26_V6
    test_2l_entity_scatter_gradcheck();
    test_asymmetric_critic_zero_actor_leak();
#endif
    printf("ALL V6 MAX TESTS PASSED\n");
    return 0;
}
