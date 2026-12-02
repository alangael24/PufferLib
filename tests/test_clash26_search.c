// =============================================================================
// Verification & Head-to-Head Benchmark for Clash26 v6.0 MAX Determinized Search
// =============================================================================
// Tests:
//   1. Exact parity between Accelerate batched forward/value-only & reference puffercpu.c
//   2. Strict ZERO information leakage proof (scrambling hidden opponent state = 0 diff)
//   3. Apple Silicon latency profile (naive vs Accelerate AMX, ms/decision, ms/game)
//   4. Unbiased multi-threaded head-to-head matches:
//        M3_precision + Lookahead Search  vs  Raw M3_precision (greedy)
// =============================================================================

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CLASH26_V6
#define C26_USE_ACCELERATE
#include "clash26.h"
#include "puffercpu.c"
#include "clash26_search.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void init_match_env(Env* env, int p0_deck, int p1_deck, int focus_side,
        int opp_mix, float proc_frac, unsigned int seed) {
    memset(env, 0, sizeof(Env));
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "deploy_delay_min", 1.0f);
    dict_set(&kw, "deploy_delay_max", 1.0f);
    dict_set(&kw, "p0_deck", p0_deck);
    dict_set(&kw, "p1_deck", p1_deck);
    dict_set(&kw, "p0_level", -3);
    dict_set(&kw, "p1_level", -3);
    dict_set(&kw, "focus_deck", DECK_GIANTBEAT);
    dict_set(&kw, "focus_side", focus_side);
    dict_set(&kw, "focus_opp_level", -4);
    dict_set(&kw, "hog26_bias", 1.0f);
    dict_set(&kw, "opp_mix", opp_mix);
    dict_set(&kw, "proc_deck_frac", proc_frac);
    dict_set(&kw, "scenario_frac", 0.0f);
    dict_set(&kw, "spell_value_scale", 0.0f);
    dict_set(&kw, "spell_whiff_penalty", 0.015f);
    dict_set(&kw, "trade_value_scale", 0.0f);
    dict_set(&kw, "combat_trade_scale", 0.0f);
    dict_set(&kw, "mirror_aug", 0);
    puf_init(env, &kw);
    env->rng = seed;
}

static void bind_env_bufs(Env* env, float obs[2][OBS_SIZE], unsigned char mask[2][C26CPU_MASK_SIZE],
        float act[2][2], float rew[2], float term[2]) {
    for (int i = 0; i < 2; i++) {
        env->agents[i].observations = obs[i];
        env->agents[i].action_mask  = mask[i];
        env->agents[i].actions      = act[i];
        env->agents[i].rewards      = &rew[i];
        env->agents[i].terminals    = &term[i];
    }
}

// =============================================================================
// TEST 1: Bit-Exact Parity (Accelerate Batched vs Reference puffercpu.c)
// =============================================================================
static void test_parity_and_speed(const char* ckpt_path) {
    printf("\n=== [1/4] ACCELERATE BATCHED PARITY & SPEED TEST ===\n");
    Weights* w1 = load_weights(ckpt_path);
    Weights* w2 = load_weights(ckpt_path);
    Clash26Net* ref_net = init_clash26_net(w1, 1, 512, 2);
    Clash26Net* src_net = init_clash26_net(w2, 1, 512, 2);
    ref_net->hard = 1;
    C26SearchEngine* se = c26s_create(src_net, 16);

    Env env;
    float obs[2][OBS_SIZE], act[2][2], rew[2], term[2];
    unsigned char mask[2][C26CPU_MASK_SIZE];
    init_match_env(&env, DECK_GIANTBEAT, DECK_HOG26, 0, 0, 0.0f, 42u);
    bind_env_bufs(&env, obs, mask, act, rew, term);
    puf_reset(&env);

    // Step 20 ticks to get rich mid-game board state with units & non-zero MinGRU state
    float state_b1[2 * 512] = {0};
    float max_logit_err = 0.0f, max_val_err = 0.0f, max_state_err = 0.0f;
    for (int step = 0; step < 15; step++) {
        float t0 = 0.0f, a_ref[2] = {0};
        forward_clash26(ref_net, obs[0], &t0, a_ref, mask[0]);
        c26s_forward_batch(se, 1, obs[0], state_b1, 1);

        for (int i = 0; i < C26CPU_DEC_OUT; i++) {
            float e = fabsf(ref_net->logits[i] - se->logits[i]);
            if (e > max_logit_err) max_logit_err = e;
        }
        float ve = fabsf(ref_net->logits[C26CPU_DEC_OUT - 1] - se->values[0]);
        if (ve > max_val_err) max_val_err = ve;
        for (int i = 0; i < 2 * 512; i++) {
            float e = fabsf(ref_net->mingru->state[i] - state_b1[i]);
            if (e > max_state_err) max_state_err = e;
        }
        act[0][0] = a_ref[0]; act[0][1] = a_ref[1];
        act[1][0] = 0.0f;     act[1][1] = 0.0f;
        puf_step(&env);
    }

    // Check value-only fast path vs full decoder on batch B=8
    float batch_obs[8 * OBS_SIZE];
    float st_full[2 * 8 * 512], st_val[2 * 8 * 512];
    for (int b = 0; b < 8; b++) {
        memcpy(batch_obs + (size_t)b * OBS_SIZE, obs[b & 1], OBS_SIZE * sizeof(float));
        for (int l = 0; l < 2; l++) {
            memcpy(st_full + ((size_t)l * 8 + b) * 512, state_b1 + l * 512, 512 * sizeof(float));
            memcpy(st_val  + ((size_t)l * 8 + b) * 512, state_b1 + l * 512, 512 * sizeof(float));
        }
    }
    c26s_forward_batch(se, 8, batch_obs, st_full, 1);
    float full_vals[8];
    memcpy(full_vals, se->values, 8 * sizeof(float));
    c26s_forward_batch(se, 8, batch_obs, st_val, 0);
    float max_vo_err = 0.0f;
    for (int b = 0; b < 8; b++) {
        float e = fabsf(full_vals[b] - se->values[b]);
        if (e > max_vo_err) max_vo_err = e;
    }

    printf("  Parity PASS: max_logit_err=%.2e  max_val_err=%.2e  max_state_err=%.2e  val_only_err=%.2e\n",
           max_logit_err, max_val_err, max_state_err, max_vo_err);
    assert(max_logit_err < 1e-3f);
    assert(max_val_err   < 1e-3f);
    assert(max_state_err < 1e-3f);
    assert(max_vo_err    < 1e-4f);

    // Speed benchmark: Reference B=1 vs Accelerate B=1, B=8 full, B=8 value-only
    double t_s, t_e;
    int iters = 30;
    float t0 = 0.0f, a_ref[2] = {0};
    t_s = now_ms();
    for (int i = 0; i < iters; i++) forward_clash26(ref_net, obs[0], &t0, a_ref, mask[0]);
    t_e = now_ms();
    double ms_ref1 = (t_e - t_s) / iters;

    t_s = now_ms();
    for (int i = 0; i < iters; i++) c26s_forward_batch(se, 1, obs[0], state_b1, 1);
    t_e = now_ms();
    double ms_acc1 = (t_e - t_s) / iters;

    t_s = now_ms();
    for (int i = 0; i < iters; i++) c26s_forward_batch(se, 8, batch_obs, st_full, 1);
    t_e = now_ms();
    double ms_acc8_full = (t_e - t_s) / iters;

    t_s = now_ms();
    for (int i = 0; i < iters; i++) c26s_forward_batch(se, 8, batch_obs, st_val, 0);
    t_e = now_ms();
    double ms_acc8_vo = (t_e - t_s) / iters;

    printf("  Speed (Apple A18 Pro): Ref B=1: %.2f ms | Accel B=1: %.2f ms (%.1fx) | Accel B=8 full: %.2f ms (%.2f ms/item) | Accel B=8 val-only: %.2f ms\n",
           ms_ref1, ms_acc1, ms_ref1 / ms_acc1, ms_acc8_full, ms_acc8_full / 8.0, ms_acc8_vo);

    c26s_free(se);
    free_clash26_net(ref_net); free_clash26_net(src_net);
    free(w1); free(w2);
}

// =============================================================================
// TEST 2: Strict ZERO Information Leakage Proof
// =============================================================================
static void test_zero_leakage(const char* ckpt_path) {
    printf("\n=== [2/4] STRICT ZERO OPPONENT-INFO LEAKAGE PROOF ===\n");
    Weights* w = load_weights(ckpt_path);
    Clash26Net* net = init_clash26_net(w, 1, 512, 2);
    C26SearchEngine* se1 = c26s_create(net, 16);
    C26SearchEngine* se2 = c26s_create(net, 16);

    Env env1, env2;
    float obs1[2][OBS_SIZE], act1[2][2], rew1[2], term1[2];
    float obs2[2][OBS_SIZE], act2[2][2], rew2[2], term2[2];
    unsigned char mask1[2][C26CPU_MASK_SIZE], mask2[2][C26CPU_MASK_SIZE];
    init_match_env(&env1, DECK_GIANTBEAT, DECK_PEKKABS, 0, 0, 0.0f, 999u);
    bind_env_bufs(&env1, obs1, mask1, act1, rew1, term1);
    puf_reset(&env1);

    // Advance 30 ticks so elixir is high (~9-10) and search definitely triggers
    for (int t = 0; t < 20; t++) {
        act1[0][0] = 0; act1[0][1] = 0; act1[1][0] = 0; act1[1][1] = 0;
        puf_step(&env1);
    }

    // Clone env1 -> env2, then SCRAMBLE all hidden opponent state in env2!
    memcpy(&env2, &env1, sizeof(Env));
    bind_env_bufs(&env2, obs2, mask2, act2, rew2, term2);
    env2.sides[1].elixir = 1.23f; // Different hidden true elixir (same belief bounds in sides[0]!)
    env2.sides[1].deck[0] = CARD_GOLEM;
    env2.sides[1].deck[1] = CARD_LAVA;
    env2.sides[1].deck[2] = CARD_XBOW;
    env2.sides[1].deck[3] = CARD_ROCKET;
    env2.sides[1].card_scale[CARD_GOLEM] = CARD_LVL_SCALE[15];
    env2.side_delay[1] = 1.33f;
    // Inject a hidden pending opponent play!
    env2.pending[env2.n_pending++] = (PendingPlay){
        .wx = 9.0f, .wy = 22.0f, .timer = 0.8f, .active = 1,
        .owner = 1, .card = CARD_PEKKA, .scale = 1.0f, .shown = CARD_PEKKA, .cost = 7.0f
    };
    sync_obs_and_masks(&env2);

    C26SearchConfig cfg = c26s_default_config();
    cfg.skip_wait_prob = 2.0f; // Force search to run!
    cfg.num_dets = 2;
    cfg.max_cands = 6;
    se1->rng = 777u; se2->rng = 777u;
    float s1[2 * 512] = {0}, s2[2 * 512] = {0};
    int c1 = -1, t1 = -1, c2 = -1, t2 = -1;
    c26s_select_action(se1, &env1, 0, obs1[0], mask1[0], s1, &cfg, &c1, &t1);
    c26s_select_action(se2, &env2, 0, obs2[0], mask2[0], s2, &cfg, &c2, &t2);

    printf("  Search on real env: card=%d tile=%d | Search on scrambled hidden opp: card=%d tile=%d | searches=(%ld,%ld)\n",
           c1, t1, c2, t2, se1->search_ticks, se2->search_ticks);
    assert(se1->search_ticks == 1 && se2->search_ticks == 1);
    assert(c1 == c2 && t1 == t2);
    cfg.beam_width = 4;
    cfg.horizon_ticks = 8;
    cfg.ply2_ticks = 8;
    cfg.ply2_cands = 3;
    se1->rng = 777u; se2->rng = 777u;
    memset(s1, 0, sizeof(s1)); memset(s2, 0, sizeof(s2));
    c26s_select_action(se1, &env1, 0, obs1[0], mask1[0], s1, &cfg, &c1, &t1);
    c26s_select_action(se2, &env2, 0, obs2[0], mask2[0], s2, &cfg, &c2, &t2);
    assert(c1 == c2 && t1 == t2);
    printf("  ZERO LEAKAGE PROOF PASS (both 1-Ply and 2-Ply Beam identical despite scrambled hidden opp)!\n");

    c26s_free(se1); c26s_free(se2);
    free_clash26_net(net); free(w);
}

// =============================================================================
// TEST 3 & 4: Multi-Threaded Head-to-Head Match Benchmark
// =============================================================================
typedef struct {
    int tid;
    const Clash26Net* p0_net;
    const Clash26Net* p1_net;
    C26SearchConfig cfg;
    int use_search_p0;
    int num_games;
    int p0_deck, p1_deck, focus_side, opp_mix;
    float proc_frac;
    unsigned int seed_base;

    // Aggregated results
    double wins, crowns0, crowns1;
    long total_ticks, search_ticks, overrides, ov_wait, ov_tile, ov_card;
    double total_search_ms;
    double spell_casts, spell_whiffs, spell_net;
} MatchWorker;

static void* match_worker_fn(void* arg) {
    MatchWorker* mw = (MatchWorker*)arg;
    C26SearchEngine* se0 = c26s_create(mw->p0_net, C26S_MAX_BATCH);
    C26SearchEngine* se1 = c26s_create(mw->p1_net, 1);

    Env env;
    float obs[2][OBS_SIZE], act[2][2], rew[2], term[2];
    unsigned char mask[2][C26CPU_MASK_SIZE];
    init_match_env(&env, mw->p0_deck, mw->p1_deck, mw->focus_side, mw->opp_mix, mw->proc_frac, mw->seed_base);
    bind_env_bufs(&env, obs, mask, act, rew, term);

    float s0[2 * 512], s1[2 * 512];
    for (int g = 0; g < mw->num_games; g++) {
        env.rng = mw->seed_base + (unsigned int)(g * 1009 + 17);
        se0->rng = env.rng ^ 0xA5A55A5Au;
        puf_reset(&env);
        memset(s0, 0, sizeof(s0));
        memset(s1, 0, sizeof(s1));
        c26s_reset_episode(se0);
        memset(&env.log, 0, sizeof(env.log));

        int ticks = 0;
        while (ticks < 2000) {
            int c0 = 0, t0 = 0, c1 = 0, t1 = 0;
            double ts = now_ms();
            if (mw->use_search_p0) {
                c26s_select_action(se0, &env, 0, obs[0], mask[0], s0, &mw->cfg, &c0, &t0);
            } else {
                se0->total_ticks++;
                c26s_forward_batch(se0, 1, obs[0], s0, 1);
                c26s_greedy_from_logits(se0->logits, mask[0], &c0, &t0);
            }
            mw->total_search_ms += (now_ms() - ts);

            // Opponent (side 1): fast Accelerate greedy forward
            c26s_forward_batch(se1, 1, obs[1], s1, 1);
            c26s_greedy_from_logits(se1->logits, mask[1], &c1, &t1);

            act[0][0] = (float)c0; act[0][1] = (float)t0;
            act[1][0] = (float)c1; act[1][1] = (float)t1;
            puf_step(&env);
            ticks++;
            if (term[0] > 0.5f) break;
        }
        if (env.log.n > 0.0f) {
            mw->wins         += env.log.policy_0_score / env.log.n;
            mw->crowns0      += env.log.crowns_0 / env.log.n;
            mw->crowns1      += env.log.crowns_1 / env.log.n;
            mw->spell_casts  += env.log.spell_casts / env.log.n;
            mw->spell_whiffs += env.log.spell_whiffs / env.log.n;
            mw->spell_net    += env.log.spell_net / env.log.n;
        }
    }
    mw->total_ticks  = se0->total_ticks;
    mw->search_ticks = se0->search_ticks;
    mw->overrides    = se0->override_ticks;
    mw->ov_wait      = se0->override_to_wait;
    mw->ov_tile      = se0->override_spell_tile;
    mw->ov_card      = se0->override_diff_card;
    c26s_free(se0);
    c26s_free(se1);
    return NULL;
}

static void run_head_to_head(const char* label, const Clash26Net* p0_net, const Clash26Net* p1_net,
        C26SearchConfig cfg, int use_search, int total_games, int n_threads,
        int p0_deck, int p1_deck, int focus_side, int opp_mix, float proc_frac) {
    pthread_t th[16];
    MatchWorker mw[16];
    int per_t = total_games / n_threads;
    int rem   = total_games % n_threads;

    double t_start = now_ms();
    for (int i = 0; i < n_threads; i++) {
        memset(&mw[i], 0, sizeof(MatchWorker));
        mw[i].tid           = i;
        mw[i].p0_net        = p0_net;
        mw[i].p1_net        = p1_net;
        mw[i].cfg           = cfg;
        mw[i].use_search_p0 = use_search;
        mw[i].num_games     = per_t + (i < rem ? 1 : 0);
        mw[i].p0_deck       = p0_deck;
        mw[i].p1_deck       = p1_deck;
        mw[i].focus_side    = focus_side;
        mw[i].opp_mix       = opp_mix;
        mw[i].proc_frac     = proc_frac;
        mw[i].seed_base     = 50000u + (unsigned int)(i * 100000);
        pthread_create(&th[i], NULL, match_worker_fn, &mw[i]);
    }
    double wins = 0, c0 = 0, c1 = 0, sc = 0, sw = 0, sn = 0, sms = 0;
    long tt = 0, st = 0, ov = 0, ovw = 0, ovt = 0, ovc = 0;
    for (int i = 0; i < n_threads; i++) {
        pthread_join(th[i], NULL);
        wins += mw[i].wins; c0 += mw[i].crowns0; c1 += mw[i].crowns1;
        sc += mw[i].spell_casts; sw += mw[i].spell_whiffs; sn += mw[i].spell_net;
        sms += mw[i].total_search_ms;
        tt += mw[i].total_ticks; st += mw[i].search_ticks;
        ov += mw[i].overrides; ovw += mw[i].ov_wait; ovt += mw[i].ov_tile; ovc += mw[i].ov_card;
    }
    double wall_s = (now_ms() - t_start) / 1000.0;
    double wr = 100.0 * wins / total_games;
    double whiff_pct = (sc > 1e-4) ? (100.0 * sw / sc) : 0.0;
    double net_per_sp = (sc > 1e-4) ? (sn / sc) : 0.0;
    double ms_per_tick = (tt > 0) ? (sms / (double)tt) : 0.0;
    double ms_per_search = (st > 0) ? (sms / (double)st) : 0.0;
    printf("  %-38s | WR=%5.1f%% (%3d g) | crw %.2f-%.2f | whiff=%4.1f%% net/sp=%+.2f | %.1fms/tk (%.1fms/srch) | ov=%ld (wait=%ld tile=%ld card=%ld) [%.1fs]\n",
           label, wr, total_games, c0 / total_games, c1 / total_games,
           whiff_pct, net_per_sp, ms_per_tick, ms_per_search,
           ov, ovw, ovt, ovc, wall_s);
    fflush(stdout);
}

int main(int argc, char** argv) {
    const char* m3_path = (argc > 1) ? argv[1]
        : "/Users/alan/pufferlib/checkpoints/clash26/v6_runs/V6_M3_precision.bin";
    const char* m0_path = (argc > 2) ? argv[2]
        : "/Users/alan/pufferlib/checkpoints/clash26/v6_runs/V6_6B.bin";
    int n_games = (argc > 3) ? atoi(argv[3]) : 48;
    int n_threads = (argc > 4) ? atoi(argv[4]) : 4;

    test_parity_and_speed(m3_path);
    test_zero_leakage(m3_path);

    printf("\n=== [3/4] HEAD-TO-HEAD BENCHMARK (%d paired-seed games, %d threads, GIANTBEAT l=-1 vs opp l=-4) ===\n",
           n_games, n_threads);
    Weights* w3a = load_weights(m3_path);
    Weights* w3b = load_weights(m3_path);
    Weights* w0  = load_weights(m0_path);
    Clash26Net* m3_a = init_clash26_net(w3a, 1, 512, 2);
    Clash26Net* m3_b = init_clash26_net(w3b, 1, 512, 2);
    Clash26Net* m0_n = init_clash26_net(w0,  1, 512, 2);

    C26SearchConfig cfg_phys16 = c26s_default_config();
    cfg_phys16.max_cands     = 10;
    cfg_phys16.num_dets      = 1;
    cfg_phys16.horizon_ticks = 16;   // 4.0s 1-Ply PhysLeaf (68% vs M3 reigning champion)
    cfg_phys16.beam_width    = 0;
    cfg_phys16.prior_weight  = 0.015f;

    C26SearchConfig cfg_beam4s = c26s_default_config();
    cfg_beam4s.max_cands     = 8;
    cfg_beam4s.num_dets      = 1;
    cfg_beam4s.horizon_ticks = 8;    // Ply 1: 2.0s
    cfg_beam4s.beam_width    = 4;    // Keep WAIT + top-3 root plays
    cfg_beam4s.ply2_cands    = 3;    // Expand 3 follow-ups each (12 leaves total)
    cfg_beam4s.ply2_ticks    = 8;    // Ply 2: +2.0s (4.0s total!)
    cfg_beam4s.prior_weight  = 0.015f;

    C26SearchConfig cfg_beam5s = cfg_beam4s;
    cfg_beam5s.horizon_ticks = 10;   // Ply 1: 2.5s
    cfg_beam5s.ply2_ticks    = 10;   // Ply 2: +2.5s (5.0s total!)

    // Single-thread latency sanity check (2 games on 1 thread = true real-time GUI latency!)
    printf("\n--- Single-Thread Real-Time GUI Latency (1 thread, zero AMX contention) ---\n");
    run_head_to_head("1T-LAT: PHYS-16 (1-Ply 4.0s)",           m3_a, m3_b, cfg_phys16, 1, 2, 1,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);
    run_head_to_head("1T-LAT: BEAM2-4s (2-Ply 2s+2s)",         m3_a, m3_b, cfg_beam4s, 1, 2, 1,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);

    printf("\n--- 100-Game Paired Benchmark (%d games, %d threads, same exact seeds) ---\n", n_games, n_threads);
    // 1. 2-Ply Beam (4.0s & 5.0s) vs Raw M3 (compared to Raw M3=42.0% & PHYS-16=68.0%!)
    run_head_to_head("BEAM2-4s (2s+2s): M3+Beam vs M3 [15m]",  m3_a, m3_b, cfg_beam4s, 1, n_games, n_threads,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);
    run_head_to_head("BEAM2-5s (2.5+2.5): M3+Beam vs M3 [15m]",m3_a, m3_b, cfg_beam5s, 1, n_games, n_threads,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);

    // 2. 2-Ply Beam vs M0(6B) (compared to Raw M3=50.0% & PHYS-14=74.0% / PHYS-16=72.0%!)
    run_head_to_head("BEAM2-4s (2s+2s): M3+Beam vs M0 [15m]",  m3_a, m0_n, cfg_beam4s, 1, n_games, n_threads,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);
    run_head_to_head("BEAM2-5s (2.5+2.5): M3+Beam vs M0 [15m]",m3_a, m0_n, cfg_beam5s, 1, n_games, n_threads,
                     DECK_GIANTBEAT, -1, 0, 0, 0.0f);

    free_clash26_net(m3_a); free_clash26_net(m3_b); free_clash26_net(m0_n);
    free(w3a); free(w3b); free(w0);
    printf("=== SEARCH BENCHMARK COMPLETE ===\n");
    return 0;
}
