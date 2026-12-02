#ifndef CLASH26_SEARCH_H
#define CLASH26_SEARCH_H

// =============================================================================
// Clash26 v6.0 MAX — Information-Set / Determinized Lookahead Search (Phase 1A)
// =============================================================================
// Uses the existing trained v6.0 MAX checkpoint (e.g., V6_M3_precision.bin) AS-IS
// with ZERO retraining:
//   1. Fast batched Apple Accelerate (AMX cblas_sgemm) forward & value-only eval
//      sharing the exact read-only weights of Clash26Net (bit-exact parity ~1e-5).
//   2. Strict imperfect-information determinization (ZERO peeking at opponent's
//      hidden hand, hidden elixir, or hidden pending plays — verified by unit test!).
//   3. Smart candidate generation:
//        - Always includes WAIT (0 elixir) to eliminate over-defense by construction.
//        - Top policy (card, tile) plays with spatial diversity.
//        - Lead-aimed spatial refinement candidates for travel spells (Fireball/Arrows).
//   4. Multi-step interactive lookahead over exact C simulator physics + Bellman
//      discounted reward sum + v6.0 MAX Privileged Value Head on determinized leaves.
// =============================================================================

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(C26_USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

// Expects clash26.h and puffercpu.c (compiled with -DCLASH26_V6) to be included first.

#define C26S_MAX_CANDS 16
#define C26S_MAX_DETS  4
#define C26S_MAX_BATCH (C26S_MAX_CANDS * C26S_MAX_DETS)

typedef struct {
    int max_cands;          // Max root candidates evaluated (default 10, <= C26S_MAX_CANDS)
    int num_dets;           // Determinizations per candidate (default 1, <= C26S_MAX_DETS)
    int horizon_ticks;      // Ply-1 lookahead ticks at 4Hz (default 16 = 4.0s; or 8 when beam_width > 0)
    int beam_width;         // 0 = 1-Ply PhysLeaf; >0 = 2-Ply Beam Search keeping top M root beams (e.g. 4)
    int ply2_cands;         // Follow-up candidates expanded per surviving beam in Ply 2 (default 3)
    int ply2_ticks;         // Ply-2 lookahead ticks after follow-up action (default 8 = +2.0s)
    int policy_stride;      // Continuation policy cadence in 1-ply mode (default 0 = pure physics + Value Head)
    int opp_react;          // 1 = determinized opponent plays greedy continuation (default 0 = cleaner Value Head)
    int spell_refine;       // 1 = add physics-predicted spell lead-aiming candidates (default 1)
    float gamma;            // Discount factor matching training (default 0.999f)
    float prior_weight;     // Policy log-prob tie-breaker weight (default 0.015f)
    float skip_wait_prob;   // Fast-path WAIT if P(WAIT) > skip_wait_prob (default 0.96f)
    float sim_spell_scale;  // Spell value scale inside lookahead rollout (default 0.018f)
    float sim_whiff_pen;    // Spell whiff penalty inside lookahead rollout (default 0.08f)
    float sim_trade_scale;  // Trade value scale inside lookahead rollout (default 0.005f)
    float cand_slot_thresh; // Min slot probability to expand a card slot (default 0.03f)
    unsigned int seed;      // RNG seed for determinization
} C26SearchConfig;

static inline C26SearchConfig c26s_default_config(void) {
    C26SearchConfig cfg;
    cfg.max_cands        = 10;
    cfg.num_dets         = 1;
    cfg.horizon_ticks    = 16;   // 4.0 seconds (1-Ply PHYS-16 champion default)
    cfg.beam_width       = 0;    // Set >0 (e.g. 4) for 2-Ply Beam Search
    cfg.ply2_cands       = 3;    // WAIT + top-2 follow-ups per surviving beam
    cfg.ply2_ticks       = 8;    // +2.0s after Ply-2 follow-up
    cfg.policy_stride    = 0;    // Pure physics + Value Head (faster & stronger than noisy opp_react)
    cfg.opp_react        = 0;
    cfg.spell_refine     = 1;
    cfg.gamma            = 0.999f;
    cfg.prior_weight     = 0.015f;
    cfg.skip_wait_prob   = 0.96f;
    cfg.sim_spell_scale  = 0.018f;
    cfg.sim_whiff_pen    = 0.08f;
    cfg.sim_trade_scale  = 0.005f;
    cfg.cand_slot_thresh = 0.03f;
    cfg.seed             = 12345u;
    return cfg;
}

typedef struct {
    int card_act;     // 0 = WAIT, 1..4 = hand slot 0..3, 5 = ability
    int tile_act;     // 0..575 (exact 18x32 ego tile)
    float log_prob;   // Root log P(card_act, tile_act | s_0)
    float q_value;    // Estimated Bellman Q-value from lookahead
} C26Cand;

// Reusable batched scratch workspace sharing read-only weights from a Clash26Net.
typedef struct {
    const Clash26Net* net;  // Borrowed read-only weights (v6.0 MAX)
    int max_batch;
    int hidden;
    int num_layers;

    // Batched encoder / decoder scratch (all sized for max_batch)
    float* stem;            // [B, SP1, STEM_IC]
    float* f0;              // [B, SP1, C1]
    float* f1;              // [B, SP1, C1]
    float* f2_dw;           // [B, SP2, C1]
    float* f2;              // [B, SP2, CH]
    float* f3_dw;           // [B, SP3, CH]
    float* f3;              // [B, SP3, CH]
    float* concat;          // [B, CONCAT]
    float* enc_out;         // [B, H]
    float* gru_comb;        // [B, 3*H]
    float* gru_out;         // [B, H]
    float* gru_state;       // [num_layers, B, H] (for my_side branches)
    float* opp_gru_state;   // [num_layers, B, H] (for opp_side branches)
    float* seed;            // [B, SEED_OUT]
    float* u2;              // [B, SP2, CH]
    float* u2_dw;           // [B, SP2, CH]
    float* h2;              // [B, SP2, CH]
    float* h2_16;           // [B, SP2, C1]
    float* h1_pre;          // [B, SP1, C1]
    float* h1;              // [B, SP1, C1]
    float* logits;          // [B, DEC_OUT]
    float* values;          // [B]

    // Batched simulation buffers for lookahead
    Env* sim_envs;          // [B]
    Env* beam_envs;         // [B] saved surviving beam Envs for zero-malloc 2-ply expansion
    float* beam_gru;        // [num_layers * B * H] saved surviving MinGRU states for 2-ply
    float* obs_buf;         // [B * OBS_SIZE]
    unsigned char* mask_buf;// [B * MASK_SIZE]
    float* opp_obs_buf;     // [B * OBS_SIZE]
    unsigned char* opp_mask_buf; // [B * MASK_SIZE]
    float* dummy_act;       // [2 * B * 2]
    float* dummy_rew;       // [2 * B]
    float* dummy_term;      // [2 * B]
    float* opp_obs_tmp;     // [OBS_SIZE]
    unsigned char* opp_mask_tmp; // [MASK_SIZE]

    // Persistent opponent-model MinGRU state tracked strictly from public observations
    float* opp_root_state;  // [num_layers * H]

    // Diagnostics / telemetry counters
    long total_ticks;
    long search_ticks;
    long override_ticks;        // How often search overrode greedy top-1
    long override_to_wait;      // Overrode a card play -> WAIT (anti-over-defense!)
    long override_spell_tile;   // Shifted a spell's target tile
    long override_diff_card;    // Switched to a different card or play from WAIT
    unsigned int rng;
} C26SearchEngine;

static C26SearchEngine* c26s_create(const Clash26Net* net, int max_batch) {
    if (max_batch < 1) max_batch = 1;
    if (max_batch > C26S_MAX_BATCH) max_batch = C26S_MAX_BATCH;
    C26SearchEngine* se = (C26SearchEngine*)calloc(1, sizeof(C26SearchEngine));
    se->net        = net;
    se->max_batch  = max_batch;
    se->hidden     = net->hidden;
    se->num_layers = net->mingru->num_layers;
    int B = max_batch;
    int H = se->hidden;
    int L = se->num_layers;

    se->stem         = (float*)calloc((size_t)B * C26CPU_SP1 * C26CPU_STEM_IC, sizeof(float));
    se->f0           = (float*)calloc((size_t)B * C26CPU_SP1 * C26CPU_C1,      sizeof(float));
    se->f1           = (float*)calloc((size_t)B * C26CPU_SP1 * C26CPU_C1,      sizeof(float));
    se->f2_dw        = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_C1,      sizeof(float));
    se->f2           = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_CH,      sizeof(float));
    se->f3_dw        = (float*)calloc((size_t)B * C26CPU_SP3 * C26CPU_CH,      sizeof(float));
    se->f3           = (float*)calloc((size_t)B * C26CPU_SP3 * C26CPU_CH,      sizeof(float));
    se->concat       = (float*)calloc((size_t)B * C26CPU_CONCAT,               sizeof(float));
    se->enc_out      = (float*)calloc((size_t)B * H,                           sizeof(float));
    se->gru_comb     = (float*)calloc((size_t)B * 3 * H,                       sizeof(float));
    se->gru_out      = (float*)calloc((size_t)B * H,                           sizeof(float));
    se->gru_state    = (float*)calloc((size_t)L * B * H,                       sizeof(float));
    se->opp_gru_state= (float*)calloc((size_t)L * B * H,                       sizeof(float));
    se->seed         = (float*)calloc((size_t)B * C26CPU_SEED_OUT,             sizeof(float));
    se->u2           = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_CH,      sizeof(float));
    se->u2_dw        = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_CH,      sizeof(float));
    se->h2           = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_CH,      sizeof(float));
    se->h2_16        = (float*)calloc((size_t)B * C26CPU_SP2 * C26CPU_C1,      sizeof(float));
    se->h1_pre       = (float*)calloc((size_t)B * C26CPU_SP1 * C26CPU_C1,      sizeof(float));
    se->h1           = (float*)calloc((size_t)B * C26CPU_SP1 * C26CPU_C1,      sizeof(float));
    se->logits       = (float*)calloc((size_t)B * C26CPU_DEC_OUT,              sizeof(float));
    se->values       = (float*)calloc((size_t)B,                               sizeof(float));

    se->sim_envs     = (Env*)calloc((size_t)B, sizeof(Env));
    se->beam_envs    = (Env*)calloc((size_t)B, sizeof(Env));
    se->beam_gru     = (float*)calloc((size_t)L * B * H, sizeof(float));
    se->obs_buf      = (float*)calloc((size_t)B * OBS_SIZE, sizeof(float));
    se->mask_buf     = (unsigned char*)calloc((size_t)B * C26CPU_MASK_SIZE, sizeof(unsigned char));
    se->opp_obs_buf  = (float*)calloc((size_t)B * OBS_SIZE, sizeof(float));
    se->opp_mask_buf = (unsigned char*)calloc((size_t)B * C26CPU_MASK_SIZE, sizeof(unsigned char));
    se->dummy_act    = (float*)calloc((size_t)2 * B * 2, sizeof(float));
    se->dummy_rew    = (float*)calloc((size_t)2 * B, sizeof(float));
    se->dummy_term   = (float*)calloc((size_t)2 * B, sizeof(float));
    se->opp_obs_tmp  = (float*)calloc((size_t)OBS_SIZE, sizeof(float));
    se->opp_mask_tmp = (unsigned char*)calloc((size_t)C26CPU_MASK_SIZE, sizeof(unsigned char));
    se->opp_root_state = (float*)calloc((size_t)L * H, sizeof(float));
    se->rng          = 12345u;
    return se;
}

static void c26s_free(C26SearchEngine* se) {
    if (!se) return;
    free(se->stem); free(se->f0); free(se->f1); free(se->f2_dw); free(se->f2);
    free(se->f3_dw); free(se->f3); free(se->concat); free(se->enc_out);
    free(se->gru_comb); free(se->gru_out); free(se->gru_state); free(se->opp_gru_state);
    free(se->seed); free(se->u2); free(se->u2_dw); free(se->h2); free(se->h2_16);
    free(se->h1_pre); free(se->h1); free(se->logits); free(se->values);
    free(se->sim_envs); free(se->beam_envs); free(se->beam_gru); free(se->obs_buf); free(se->mask_buf);
    free(se->opp_obs_buf); free(se->opp_mask_buf);
    free(se->dummy_act); free(se->dummy_rew); free(se->dummy_term);
    free(se->opp_obs_tmp); free(se->opp_mask_tmp); free(se->opp_root_state);
    free(se);
}

static void c26s_reset_episode(C26SearchEngine* se) {
    memset(se->opp_root_state, 0, (size_t)se->num_layers * se->hidden * sizeof(float));
}

// =============================================================================
// PART 1: Fast Batched GEMM + Encoder + MinGRU + Decoder / Value-Only Eval
// =============================================================================

// Compute C[M, N] = A[M, K] * B[N, K]^T  (row-major)
static inline void c26s_gemm_nt(const float* A, const float* B, float* C, int M, int N, int K) {
#if defined(__APPLE__) && defined(C26_USE_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, K, B, K, 0.0f, C, N);
#else
    for (int m = 0; m < M; m++) {
        const float* ar = A + (size_t)m * K;
        float* cr = C + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float* br = B + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += ar[k] * br[k];
            cr[n] = s;
        }
    }
#endif
}

// Batched Encoder + MinGRU step for B observations.
// Updates gru_state [num_layers, B, H] in-place and writes gru_out [B, H].
// If need_decoder == 0 (value-only leaf eval), skips spatial decoder completely!
static void c26s_forward_batch(C26SearchEngine* se, int B, const float* obs_batch,
        float* gru_state, int need_decoder) {
    const Clash26Net* net = se->net;
    const int H = se->hidden;
    const int L = se->num_layers;
    const int obs_size = C26CPU_GRID_END + C26CPU_ENT_DIM + C26CPU_PRIV_DIM;

    // 1. Build spatial stem + v6 2-layer Entity Scatter for all B items
    for (int b = 0; b < B; b++) {
        const float* ob = obs_batch + (size_t)b * obs_size;
        float* stem = se->stem + (size_t)b * C26CPU_SP1 * C26CPU_STEM_IC;
        for (int r = 0; r < C26CPU_H1; r++) {
            for (int c = 0; c < C26CPU_W1; c++) {
                int sp = r * C26CPU_W1 + c;
                float* sr = stem + sp * C26CPU_STEM_IC;
                for (int ch = 0; ch < C26CPU_GRID_CH; ch++) {
                    sr[ch] = ob[C26CPU_GRID_OFF + ch * C26CPU_SP1 + sp];
                }
                sr[8] = (float)r * (1.0f / 31.0f);
                sr[9] = (float)c * (1.0f / 17.0f);
                if (r == 15 || r == 16) {
                    sr[10] = (c == 3 || c == 14) ? 1.0f : -1.0f;
                } else if ((((r >= 5 && r <= 7) || (r >= 24 && r <= 26))
                            && ((c >= 2 && c <= 4) || (c >= 13 && c <= 15)))
                        || (((r >= 1 && r <= 4) || (r >= 27 && r <= 30))
                            && (c >= 7 && c <= 10))) {
                    sr[10] = 0.5f;
                } else {
                    sr[10] = 0.0f;
                }
                sr[11] = 1.0f - fabsf((float)c - 8.5f) * (1.0f / 8.5f);
#ifdef CLASH26_V6
                for (int k = 0; k < C26CPU_ENT_SC_CH; k++) sr[12 + k] = 0.0f;
#endif
            }
        }
#ifdef CLASH26_V6
        for (int u = 0; u < C26CPU_ENT_N; u++) {
            const float* eo = ob + C26CPU_GRID_END + u * C26CPU_ENT_FEAT;
            if (eo[2] <= 0.0f) continue;
            float ei[C26CPU_ENT_IN];
            for (int f = 0; f < C26CPU_ENT_FEAT; f++) ei[f] = eo[f];
            ei[C26CPU_ENT_FEAT] = (u < (C26CPU_ENT_N / 2)) ? 1.0f : -1.0f;
            ei[C26CPU_ENT_FEAT + 1] = 1.0f;
            float eh[C26CPU_ENT_HID];
            for (int j = 0; j < C26CPU_ENT_HID; j++) {
                const float* wr = net->ent_w1 + j * C26CPU_ENT_IN;
                float s = 0.0f;
                for (int f = 0; f < C26CPU_ENT_IN; f++) s += ei[f] * wr[f];
                eh[j] = s > 0.0f ? s : 0.0f;
            }
            int gx = (int)(eo[0] * (float)C26CPU_W1);
            int gy = (int)(eo[1] * (float)C26CPU_H1);
            if (gx < 0) gx = 0;
            if (gx >= C26CPU_W1) gx = C26CPU_W1 - 1;
            if (gy < 0) gy = 0;
            if (gy >= C26CPU_H1) gy = C26CPU_H1 - 1;
            float* dst = stem + (gy * C26CPU_W1 + gx) * C26CPU_STEM_IC + 12;
            for (int k = 0; k < C26CPU_ENT_SC_CH; k++) {
                const float* wr = net->ent_w2 + k * C26CPU_ENT_HID;
                float sum = 0.0f;
                for (int j = 0; j < C26CPU_ENT_HID; j++) sum += eh[j] * wr[j];
                if (sum > 0.0f) dst[k] += sum;
            }
        }
#endif
    }

    // 2. Batched Conv Encoder (PW1x1 via Accelerate GEMM across all B*SP!)
    c26s_gemm_nt(se->stem, net->c1_pw_w, se->f0, B * C26CPU_SP1, C26CPU_C1, C26CPU_STEM_IC);
    {
        int n = B * C26CPU_SP1 * C26CPU_C1;
        for (int i = 0; i < n; i++) if (se->f0[i] < 0.0f) se->f0[i] = 0.0f;
    }
    for (int b = 0; b < B; b++) {
        c26cpu_dw3x3(se->f0 + (size_t)b * C26CPU_SP1 * C26CPU_C1, net->c1_dw_w,
                     se->f1 + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                     C26CPU_H1, C26CPU_W1, C26CPU_H1, C26CPU_W1, C26CPU_C1, 1, 1, 1);
        c26cpu_dw3x3(se->f1 + (size_t)b * C26CPU_SP1 * C26CPU_C1, net->c2_dw_w,
                     se->f2_dw + (size_t)b * C26CPU_SP2 * C26CPU_C1,
                     C26CPU_H1, C26CPU_W1, C26CPU_H2, C26CPU_W2, C26CPU_C1, 2, 0, 0);
    }
    c26s_gemm_nt(se->f2_dw, net->c2_pw_w, se->f2, B * C26CPU_SP2, C26CPU_CH, C26CPU_C1);
    {
        int n = B * C26CPU_SP2 * C26CPU_CH;
        for (int i = 0; i < n; i++) if (se->f2[i] < 0.0f) se->f2[i] = 0.0f;
    }
    for (int b = 0; b < B; b++) {
        c26cpu_dw3x3(se->f2 + (size_t)b * C26CPU_SP2 * C26CPU_CH, net->c3_dw_w,
                     se->f3_dw + (size_t)b * C26CPU_SP3 * C26CPU_CH,
                     C26CPU_H2, C26CPU_W2, C26CPU_H3, C26CPU_W3, C26CPU_CH, 2, 0, 0);
    }
    c26s_gemm_nt(se->f3_dw, net->c3_pw_w, se->f3, B * C26CPU_SP3, C26CPU_CH, C26CPU_CH);
    {
        int n = B * C26CPU_SP3 * C26CPU_CH;
        for (int i = 0; i < n; i++) if (se->f3[i] < 0.0f) se->f3[i] = 0.0f;
    }

    // 3. Concat + Bottleneck Projection (BIG GEMM: [B, 3020] x [512, 3020]^T)
    for (int b = 0; b < B; b++) {
        const float* ob = obs_batch + (size_t)b * obs_size;
        float* cat = se->concat + (size_t)b * C26CPU_CONCAT;
        memcpy(cat, se->f3 + (size_t)b * C26CPU_CONV_FLAT, C26CPU_CONV_FLAT * sizeof(float));
        memcpy(cat + C26CPU_CONV_FLAT, ob, C26CPU_GRID_OFF * sizeof(float));
        memcpy(cat + C26CPU_CONV_FLAT + C26CPU_GRID_OFF, ob + C26CPU_GRID_END, C26CPU_ENT_DIM * sizeof(float));
    }
    c26s_gemm_nt(se->concat, net->proj_w, se->enc_out, B, H, C26CPU_CONCAT);
    for (int i = 0; i < B * H; i++) if (se->enc_out[i] < 0.0f) se->enc_out[i] = 0.0f;

    // 4. Batched 2-Layer MinGRU (using Accelerate GEMM!)
    const float* x = se->enc_out;
    for (int l = 0; l < L; l++) {
        c26s_gemm_nt(x, net->mingru->proj[l]->weights, se->gru_comb, B, 3 * H, H);
        float* state_l = gru_state + (size_t)l * B * H;
        for (int b = 0; b < B; b++) {
            const float* cb = se->gru_comb + (size_t)b * 3 * H;
            float* sb = state_l + (size_t)b * H;
            const float* xb = x + (size_t)b * H;
            float* ob = se->gru_out + (size_t)b * H;
            for (int h = 0; h < H; h++) {
                float hidden_v   = cb[h];
                float gate_s     = _sigmoid(cb[H + h]);
                float hw_s       = _sigmoid(cb[2 * H + h]);
                float h_tilde    = (hidden_v >= 0.0f) ? (hidden_v + 0.5f) : _sigmoid(hidden_v);
                float mingru_out = sb[h] + gate_s * (h_tilde - sb[h]);
                ob[h] = hw_s * mingru_out + (1.0f - hw_s) * xb[h];
                sb[h] = mingru_out;
            }
        }
        x = se->gru_out;
    }

    // 5A. VALUE-ONLY FAST PATH (skips entire spatial decoder & 2374 rows of seed_w!)
    if (!need_decoder) {
        const float* v_row = net->seed_w + (size_t)(C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + C26CPU_CARD_N) * H;
        for (int b = 0; b < B; b++) {
            const float* hb = se->gru_out + (size_t)b * H;
            float val = 0.0f;
            for (int i = 0; i < H; i++) val += hb[i] * v_row[i];
#ifdef CLASH26_V6
            const float* priv = obs_batch + (size_t)b * obs_size + C26CPU_PRIV_OFF;
            int pcols = H + C26CPU_PRIV_DIM;
            float v_delta = 0.0f;
            for (int j = 0; j < C26CPU_PRIV_HID; j++) {
                const float* wr = net->priv_w1 + j * pcols;
                float s = 0.0f;
                for (int i = 0; i < H; i++) s += hb[i] * wr[i];
                for (int i = 0; i < C26CPU_PRIV_DIM; i++) s += priv[i] * wr[H + i];
                if (s > 0.0f) v_delta += s * net->priv_w2[j];
            }
            val += v_delta;
#endif
            se->values[b] = val;
        }
        return;
    }

    // 5B. FULL DECODER (policy logits + value head)
    c26s_gemm_nt(se->gru_out, net->seed_w, se->seed, B, C26CPU_SEED_OUT, H);
    for (int b = 0; b < B; b++) {
        c26cpu_upsample2x_skip_relu(se->seed + (size_t)b * C26CPU_SEED_OUT,
                                    se->f2 + (size_t)b * C26CPU_SP2 * C26CPU_CH,
                                    se->u2 + (size_t)b * C26CPU_SP2 * C26CPU_CH,
                                    C26CPU_H2, C26CPU_W2, C26CPU_W3, C26CPU_CH);
        c26cpu_dw3x3(se->u2 + (size_t)b * C26CPU_SP2 * C26CPU_CH, net->dec2_dw_w,
                     se->u2_dw + (size_t)b * C26CPU_SP2 * C26CPU_CH,
                     C26CPU_H2, C26CPU_W2, C26CPU_H2, C26CPU_W2, C26CPU_CH, 1, 0, 0);
    }
    c26s_gemm_nt(se->u2_dw, net->dec2_pw_w, se->h2, B * C26CPU_SP2, C26CPU_CH, C26CPU_CH);
    {
        int n = B * C26CPU_SP2 * C26CPU_CH;
        for (int i = 0; i < n; i++) {
            float v = se->h2[i] + se->u2[i];
            se->h2[i] = v > 0.0f ? v : 0.0f;
        }
    }
    c26s_gemm_nt(se->h2, net->dec_proj_w, se->h2_16, B * C26CPU_SP2, C26CPU_C1, C26CPU_CH);
    for (int b = 0; b < B; b++) {
#ifdef CLASH26_V6
        c26cpu_upsample2x_skip_relu(se->h2_16 + (size_t)b * C26CPU_SP2 * C26CPU_C1,
                                    se->f1 + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                                    se->h1_pre + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                                    C26CPU_H1, C26CPU_W1, C26CPU_W2, C26CPU_C1);
        c26cpu_dw3x3(se->h1_pre + (size_t)b * C26CPU_SP1 * C26CPU_C1, net->dec1_dw_w,
                     se->h1 + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                     C26CPU_H1, C26CPU_W1, C26CPU_H1, C26CPU_W1, C26CPU_C1, 1, 1, 1);
#else
        c26cpu_upsample2x_skip_relu(se->h2_16 + (size_t)b * C26CPU_SP2 * C26CPU_C1,
                                    se->f1 + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                                    se->h1 + (size_t)b * C26CPU_SP1 * C26CPU_C1,
                                    C26CPU_H1, C26CPU_W1, C26CPU_W2, C26CPU_C1);
#endif
        const float* sb = se->seed + (size_t)b * C26CPU_SEED_OUT;
        const float* hb = se->gru_out + (size_t)b * H;
        float* lo = se->logits + (size_t)b * C26CPU_DEC_OUT;
        for (int i = 0; i < C26CPU_CARD_N; i++) {
            lo[i] = sb[C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + i];
        }
        float val = sb[C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + C26CPU_CARD_N];
#ifdef CLASH26_V6
        const float* priv = obs_batch + (size_t)b * obs_size + C26CPU_PRIV_OFF;
        int pcols = H + C26CPU_PRIV_DIM;
        float v_delta = 0.0f;
        for (int j = 0; j < C26CPU_PRIV_HID; j++) {
            const float* wr = net->priv_w1 + j * pcols;
            float s = 0.0f;
            for (int i = 0; i < H; i++) s += hb[i] * wr[i];
            for (int i = 0; i < C26CPU_PRIV_DIM; i++) s += priv[i] * wr[H + i];
            if (s > 0.0f) v_delta += s * net->priv_w2[j];
        }
        val += v_delta;
#endif
        lo[C26CPU_DEC_OUT - 1] = val;
        se->values[b] = val;

        const float* h1b = se->h1 + (size_t)b * C26CPU_SP1 * C26CPU_C1;
        for (int s = 0; s < C26CPU_DEC_SLOTS; s++) {
            const float* kb = sb + C26CPU_CONV_FLAT + s * C26CPU_C1;
            float* dst = lo + C26CPU_CARD_N + s * C26CPU_SP1;
            for (int sp = 0; sp < C26CPU_SP1; sp++) {
                const float* hr = h1b + sp * C26CPU_C1;
                float dot = 0.0f;
                for (int k = 0; k < C26CPU_C1; k++) dot += kb[k] * hr[k];
                dst[sp] = dot * C26CPU_KEY_SCALE;
            }
        }
    }
}

// Greedy argmax action from logits + mask
static inline void c26s_greedy_from_logits(const float* lo, const unsigned char* mb,
        int* out_card, int* out_tile) {
    int card_act = 0;
    float best = -1e30f;
    for (int i = 0; i < C26CPU_CARD_N; i++) {
        if (mb && !mb[i]) continue;
        if (lo[i] > best) { best = lo[i]; card_act = i; }
    }
    int tile_act = 0;
    if (card_act > 0 && card_act <= C26CPU_DEC_SLOTS) {
        int s = card_act - 1;
        unsigned char bit = (unsigned char)(1u << s);
        const float* tl = lo + C26CPU_CARD_N + s * C26CPU_SP1;
        const unsigned char* tm = mb ? (mb + C26CPU_CARD_N) : NULL;
        float best_t = -1e30f;
        for (int t = 0; t < C26CPU_SP1; t++) {
            if (tm && !(tm[t] & bit)) continue;
            if (tl[t] > best_t) { best_t = tl[t]; tile_act = t; }
        }
    }
    *out_card = card_act;
    *out_tile = tile_act;
}

// =============================================================================
// PART 2: Strict Imperfect-Information Determinizer (ZERO CHEATING!)
// =============================================================================
// Constructs a self-contained simulation Env from ONLY the information legally
// observable by `my_side` in `real_env`. Changing the real opponent's hidden
// deck/hand, hidden elixir (while keeping public belief bounds identical), or
// hidden pending plays produces BIT-EXACT identical determinized Env!
static void c26s_determinize(const Env* real_env, int my_side, Env* sim,
        const C26SearchConfig* cfg, int det_idx, unsigned int* rng) {
    int opp = 1 - my_side;
    memcpy(sim, real_env, sizeof(Env));
    sim->client = NULL;
    sim->mirror_x[0] = 0;
    sim->mirror_x[1] = 0;
    sim->mirror_aug = 0;
    sim->rng = rand_r(rng);

    // Align rollout reward shaping with precision objective
    sim->spell_value_scale   = cfg->sim_spell_scale;
    sim->spell_whiff_penalty = cfg->sim_whiff_pen;
    sim->trade_value_scale   = cfg->sim_trade_scale;
    sim->combat_trade_scale  = 0.0f;
    sim->pbrs_gamma          = cfg->gamma;

    // 1. Strip opponent's hidden pending plays (unobservable during deploy delay!)
    int keep_p = 0;
    for (int i = 0; i < sim->n_pending; i++) {
        if (sim->pending[i].owner == my_side) {
            sim->pending[keep_p++] = sim->pending[i];
        }
    }
    sim->n_pending = keep_p;

    // 2. Sanitize opponent hidden elixir strictly from my_side's public belief interval
    const Side* me = &real_env->sides[my_side];
    Side* os = &sim->sides[opp];
    float elo = me->belief_elixir_lo;
    float ehi = me->belief_elixir_hi;
    if (ehi < elo) ehi = elo;
    float frac = (det_idx == 0) ? 0.5f : ((float)(rand_r(rng) % 1000u) / 1000.0f);
    os->elixir = c26_clamp(elo + frac * (ehi - elo), 0.0f, MAX_ELIXIR);
    os->overflow_timer = 0.0f;
    os->combat_trade = 0.0f;
    sim->sides[my_side].combat_trade = 0.0f;

    // 3. Rebuild opponent deck & hand STRICTLY from publicly revealed opp_revealed cards
    //    (+ opp_cycle_dist ordering!) plus standard meta filler for unrevealed slots.
    int known[DECK_N];
    int n_known = 0;
    for (int c = 0; c < NUM_CARDS && n_known < DECK_N; c++) {
        if (me->opp_revealed[c]) {
            known[n_known++] = c;
        }
    }
    static const int FILLER[8] = {
        CARD_KNIGHT, CARD_ARCHERS, CARD_MUSK, CARD_SKEL,
        CARD_FIREBALL, CARD_ARROWS, CARD_VALK, CARD_GIANT
    };
    for (int f = 0; f < 8 && n_known < DECK_N; f++) {
        int cid = FILLER[f];
        int dup = 0;
        for (int k = 0; k < n_known; k++) if (known[k] == cid) { dup = 1; break; }
        if (!dup) known[n_known++] = cid;
    }
    // Shuffle then bias cards with opp_cycle_dist >= 4 (back in hand!) into slots 0..3
    for (int i = DECK_N - 1; i > 0; i--) {
        int j = (int)(rand_r(rng) % (unsigned int)(i + 1));
        int tmp = known[i]; known[i] = known[j]; known[j] = tmp;
    }
    for (int i = 0; i < DECK_N; i++) {
        for (int j = i + 1; j < DECK_N; j++) {
            int di = me->opp_revealed[known[i]] ? (int)me->opp_cycle_dist[known[i]] : 3;
            int dj = me->opp_revealed[known[j]] ? (int)me->opp_cycle_dist[known[j]] : 3;
            if (dj > di) { int tmp = known[i]; known[i] = known[j]; known[j] = tmp; }
        }
    }
    for (int i = 0; i < DECK_N; i++) os->deck[i] = (int8_t)known[i];
    os->deck_id = DECK_PROC;
    os->last_card = -1;
    os->last_scale = CARD_LVL_SCALE[4];
    memset(os->played_mask, 0, sizeof(os->played_mask));
    for (int c = 0; c < NUM_CARDS; c++) {
        if (me->opp_revealed[c]) os->played_mask[c] = 1;
    }

    // 4. Sanitize opponent hidden card scales strictly from visible tower/live unit levels
    //    (cannot peek at unplayed opponent card levels!).
    float est_scale = CARD_LVL_SCALE[4];
    if (os->towers[TOWER_LEFT].max_hp > 1.0f) {
        // Estimate average opponent level from publicly visible Princess Tower max HP
        float ratio = os->towers[TOWER_LEFT].max_hp / PRINCESS_HP;
        est_scale = c26_clamp(ratio, CARD_LVL_SCALE[1], CARD_LVL_SCALE[15]);
    }
    for (int c = 0; c < NUM_UNIT_TYPES; c++) os->card_scale[c] = est_scale;
    // If a live enemy unit is on board, its max_hp is public -> exact scale for that card!
    for (int i = 0; i < sim->units_hi; i++) {
        const Unit* u = &sim->units[i];
        if (u->alive && u->owner == opp && u->card >= 0 && u->card < NUM_CARDS
                && CARDS[u->card].hp > 1.0f) {
            os->card_scale[u->card] = u->max_hp / CARDS[u->card].hp;
        }
    }

    // 5. Sanitize opponent's side_delay (unknown jitter -> nominal deploy_delay)
    sim->side_delay[opp] = sim->deploy_delay;
    sim->side_delay[my_side] = sim->deploy_delay;

    // 6. Recompute PBRS baseline potentials on the determinized state so r_t starts clean
    sim->last_potential[0] = state_potential(sim, 0);
    sim->last_potential[1] = state_potential(sim, 1);
    sim->last_trade = c26_trade_potential(sim);
}

// =============================================================================
// PART 3: Smart Candidate Generator (Anti-Over-Defense + Spell Lead-Aiming)
// =============================================================================

static inline int c26s_cand_exists(const C26Cand* cands, int n, int card_act, int tile_act) {
    for (int i = 0; i < n; i++) {
        if (cands[i].card_act == card_act && cands[i].tile_act == tile_act) return 1;
    }
    return 0;
}

static int c26s_propose_candidates(const Env* env, int my_side, const float* lo,
        const unsigned char* mb, const C26SearchConfig* cfg,
        C26Cand* cands, float* out_wait_prob, int* out_greedy_card, int* out_greedy_tile) {
    // 1. Compute exact masked softmax over card head (0..5)
    float max_c = -1e30f;
    for (int i = 0; i < C26CPU_CARD_N; i++) {
        if (mb && !mb[i]) continue;
        if (lo[i] > max_c) max_c = lo[i];
    }
    float sum_c = 0.0f;
    float p_card[C26CPU_CARD_N] = {0};
    float lp_card[C26CPU_CARD_N];
    for (int i = 0; i < C26CPU_CARD_N; i++) {
        if (mb && !mb[i]) { p_card[i] = 0.0f; lp_card[i] = -30.0f; continue; }
        p_card[i] = expf(lo[i] - max_c);
        sum_c += p_card[i];
    }
    float log_sum_c = max_c + logf(sum_c > 1e-30f ? sum_c : 1e-30f);
    for (int i = 0; i < C26CPU_CARD_N; i++) {
        if (mb && !mb[i]) continue;
        p_card[i] /= (sum_c > 1e-30f ? sum_c : 1e-30f);
        lp_card[i] = lo[i] - log_sum_c;
    }
    *out_wait_prob = p_card[0];
    c26s_greedy_from_logits(lo, mb, out_greedy_card, out_greedy_tile);

    int max_k = cfg->max_cands;
    if (max_k > C26S_MAX_CANDS) max_k = C26S_MAX_CANDS;
    int n = 0;

    // Candidate 0: ALWAYS include WAIT (0 elixir) -> kills over-defense by construction!
    cands[n++] = (C26Cand){ .card_act = 0, .tile_act = 0, .log_prob = lp_card[0], .q_value = 0.0f };

    // Candidate 1: ALWAYS include greedy top-1 action if it's a card play / ability
    if (*out_greedy_card > 0 && n < max_k) {
        float lp = lp_card[*out_greedy_card];
        if (*out_greedy_card <= C26CPU_DEC_SLOTS) {
            int s = *out_greedy_card - 1;
            unsigned char bit = (unsigned char)(1u << s);
            const float* tl = lo + C26CPU_CARD_N + s * C26CPU_SP1;
            const unsigned char* tm = mb ? (mb + C26CPU_CARD_N) : NULL;
            float max_t = -1e30f;
            for (int t = 0; t < C26CPU_SP1; t++) if ((!tm || (tm[t] & bit)) && tl[t] > max_t) max_t = tl[t];
            float sum_t = 0.0f;
            for (int t = 0; t < C26CPU_SP1; t++) if (!tm || (tm[t] & bit)) sum_t += expf(tl[t] - max_t);
            lp += tl[*out_greedy_tile] - (max_t + logf(sum_t > 1e-30f ? sum_t : 1e-30f));
        }
        cands[n++] = (C26Cand){ .card_act = *out_greedy_card, .tile_act = *out_greedy_tile, .log_prob = lp, .q_value = 0.0f };
    }

    // Rank legal slots 1..4 by card probability
    int order[4] = {1, 2, 3, 4};
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (p_card[order[j]] > p_card[order[i]]) {
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }

    // Expand top legal hand slots + spatially distinct secondary tiles + spell lead-aim shifts
    const Side* me = &env->sides[my_side];
    for (int oi = 0; oi < 4 && n < max_k; oi++) {
        int card_act = order[oi];
        if (mb && !mb[card_act]) continue;
        // Always inspect top-2 legal slots, or any slot above cand_slot_thresh
        if (oi >= 2 && p_card[card_act] < cfg->cand_slot_thresh) continue;

        int s = card_act - 1;
        unsigned char bit = (unsigned char)(1u << s);
        const float* tl = lo + C26CPU_CARD_N + s * C26CPU_SP1;
        const unsigned char* tm = mb ? (mb + C26CPU_CARD_N) : NULL;

        float max_t = -1e30f;
        int best_t = -1;
        for (int t = 0; t < C26CPU_SP1; t++) {
            if (tm && !(tm[t] & bit)) continue;
            if (tl[t] > max_t) { max_t = tl[t]; best_t = t; }
        }
        if (best_t < 0) continue;
        float sum_t = 0.0f;
        for (int t = 0; t < C26CPU_SP1; t++) if (!tm || (tm[t] & bit)) sum_t += expf(tl[t] - max_t);
        float log_sum_t = max_t + logf(sum_t > 1e-30f ? sum_t : 1e-30f);

        if (!c26s_cand_exists(cands, n, card_act, best_t) && n < max_k) {
            cands[n++] = (C26Cand){ card_act, best_t, lp_card[card_act] + tl[best_t] - log_sum_t, 0.0f };
        }

        // Second spatially distinct tile (>= 2 tiles Manhattan away from best_t)
        int br = best_t / GRID_X, bc = best_t % GRID_X;
        int best2_t = -1;
        float max2_t = -1e30f;
        for (int t = 0; t < C26CPU_SP1; t++) {
            if (tm && !(tm[t] & bit)) continue;
            int r = t / GRID_X, c = t % GRID_X;
            if (abs(r - br) + abs(c - bc) < 2) continue;
            if (tl[t] > max2_t) { max2_t = tl[t]; best2_t = t; }
        }
        if (best2_t >= 0 && (max_t - max2_t) < 2.8f && n < max_k
                && !c26s_cand_exists(cands, n, card_act, best2_t)) {
            cands[n++] = (C26Cand){ card_act, best2_t, lp_card[card_act] + tl[best2_t] - log_sum_t, 0.0f };
        }

        // Dedicated Spell Lead-Aiming Refinement (Fireball / Arrows / Rocket):
        // 1) Add exact physics-predicted intercept tile for the highest-value live enemy unit
        //    using strictly PUBLIC (x, y, vx, vy) + spell flight time!
        // 2) Add shifted lead tiles (row - 3, row - 1, row + 2) around policy's top spell tile.
        int cid = me->deck[s];
        if (cfg->spell_refine && (cid == CARD_FIREBALL || cid == CARD_ARROWS || cid == CARD_ROCKET)) {
            int opp = 1 - my_side;
            float pspeed = CARDS[cid].proj_speed > 1.0f ? CARDS[cid].proj_speed : 12.0f;
            const Tower* my_k = &me->towers[TOWER_KING];
            float best_val = 0.0f;
            int pred_tile = -1;
            for (int ui = 0; ui < env->units_hi; ui++) {
                const Unit* u = &env->units[ui];
                if (!u->alive || u->hidden || u->owner != opp) continue;
                // Score units near the policy's chosen lane/region (within 6 tiles of best_t)
                float ex0 = (my_side == 0) ? u->x : (ARENA_W - u->x);
                float ey0 = (my_side == 0) ? u->y : (ARENA_H - u->y);
                int ugx = (int)c26_clamp(ex0, 0.0f, ARENA_W - 0.01f);
                int ugy = (int)c26_clamp(ey0, 0.0f, ARENA_H - 0.01f);
                if (abs(ugx - bc) + abs(ugy - br) > 7) continue;
                float uval = u->eq_value * (u->hp / (u->max_hp > 1.0f ? u->max_hp : 1.0f));
                if (uval > best_val) {
                    best_val = uval;
                    float dist = hypotf(u->x - my_k->x, u->y - my_k->y);
                    float t_hit = env->deploy_delay + dist / pspeed;
                    if (t_hit > 3.2f) t_hit = 3.2f;
                    float px = c26_clamp(u->x + u->vx * t_hit, 0.5f, ARENA_W - 0.5f);
                    float py = c26_clamp(u->y + u->vy * t_hit, 0.5f, ARENA_H - 0.5f);
                    pred_tile = world_to_ego_cell(my_side, px, py);
                }
            }
            if (pred_tile >= 0 && pred_tile < C26CPU_SP1 && (!tm || (tm[pred_tile] & bit))
                    && n < max_k && !c26s_cand_exists(cands, n, card_act, pred_tile)) {
                cands[n++] = (C26Cand){ card_act, pred_tile, lp_card[card_act] + tl[pred_tile] - log_sum_t, 0.0f };
            }
            static const int drs[2] = {-2, +2};
            for (int di = 0; di < 2 && n < max_k; di++) {
                int nr = br + drs[di];
                if (nr < 1 || nr >= GRID_Y - 1) continue;
                int nt = nr * GRID_X + bc;
                if (tm && !(tm[nt] & bit)) continue;
                if (!c26s_cand_exists(cands, n, card_act, nt)) {
                    cands[n++] = (C26Cand){ card_act, nt, lp_card[card_act] + tl[nt] - log_sum_t, 0.0f };
                }
            }
        }
    }
    return n;
}

// Helper: attach scratch pointers to a cloned Env so puf_step() works safely without touching real_env
static inline void c26s_bind_sim_env(C26SearchEngine* se, int b, int my_side) {
    Env* sim = &se->sim_envs[b];
    int opp = 1 - my_side;
    sim->agents[my_side].observations = se->obs_buf + (size_t)b * OBS_SIZE;
    sim->agents[my_side].action_mask  = se->mask_buf + (size_t)b * C26CPU_MASK_SIZE;
    sim->agents[my_side].actions      = se->dummy_act + (size_t)(2 * b) * 2;
    sim->agents[my_side].rewards      = &se->dummy_rew[2 * b];
    sim->agents[my_side].terminals    = &se->dummy_term[2 * b];

    sim->agents[opp].observations = se->opp_obs_buf + (size_t)b * OBS_SIZE;
    sim->agents[opp].action_mask  = se->opp_mask_buf + (size_t)b * C26CPU_MASK_SIZE;
    sim->agents[opp].actions      = se->dummy_act + (size_t)(2 * b + 1) * 2;
    sim->agents[opp].rewards      = &se->dummy_rew[2 * b + 1];
    sim->agents[opp].terminals    = &se->dummy_term[2 * b + 1];
}

// =============================================================================
// PART 4: Main Search Decision Entrypoint
// =============================================================================
// Inputs:
//   real_env    : live environment (only PUBLIC info for my_side is read!)
//   my_side     : 0 or 1
//   root_obs    : my_side's current observation [OBS_SIZE] (note: only public prefix is used by actor!)
//   root_mask   : my_side's current action mask [C26CPU_MASK_SIZE]
//   my_gru_state: [num_layers * hidden] live MinGRU state BEFORE this tick -> UPDATED IN-PLACE for this tick!
// Outputs:
//   out_card, out_tile : chosen action (card_act 0..5, tile_act 0..575)
static void c26s_select_action(C26SearchEngine* se, const Env* real_env, int my_side,
        const float* root_obs, const unsigned char* root_mask,
        float* my_gru_state, const C26SearchConfig* cfg,
        int* out_card, int* out_tile) {
    const int H = se->hidden;
    const int L = se->num_layers;
    int opp = 1 - my_side;
    se->total_ticks++;

    // 1. Root forward pass for my_side (B=1), advancing my_gru_state in-place
    for (int l = 0; l < L; l++) {
        memcpy(se->gru_state + (size_t)l * H, my_gru_state + (size_t)l * H, (size_t)H * sizeof(float));
    }
    c26s_forward_batch(se, 1, root_obs, se->gru_state, 1);
    for (int l = 0; l < L; l++) {
        memcpy(my_gru_state + (size_t)l * H, se->gru_state + (size_t)l * H, (size_t)H * sizeof(float));
    }

    // 2. Propose candidates from root logits
    C26Cand cands[C26S_MAX_CANDS];
    float wait_prob = 1.0f;
    int greedy_card = 0, greedy_tile = 0;
    int K = c26s_propose_candidates(real_env, my_side, se->logits, root_mask, cfg,
                                    cands, &wait_prob, &greedy_card, &greedy_tile);

    // 3. Fast-path gating: if only WAIT is legal (K <= 1) or model is overwhelmingly sure of WAIT,
    //    return immediately with zero lookahead overhead!
    if (K <= 1 || (greedy_card == 0 && wait_prob > cfg->skip_wait_prob)) {
        *out_card = greedy_card;
        *out_tile = greedy_tile;
        return;
    }

    // 4. Prepare B = D * K determinized simulation branches
    se->search_ticks++;
    int D = cfg->num_dets;
    if (D < 1) D = 1;
    if (D > C26S_MAX_DETS) D = C26S_MAX_DETS;
    if (D * K > se->max_batch) {
        K = se->max_batch / D;
        if (K < 2) { *out_card = greedy_card; *out_tile = greedy_tile; return; }
    }
    int B = D * K;

    // Build D determinized root states (each shared across its K candidates)
    for (int d = 0; d < D; d++) {
        int b0 = d * K;
        c26s_determinize(real_env, my_side, &se->sim_envs[b0], cfg, d, &se->rng);
        for (int k = 1; k < K; k++) {
            memcpy(&se->sim_envs[b0 + k], &se->sim_envs[b0], sizeof(Env));
            se->sim_envs[b0 + k].rng = se->sim_envs[b0].rng; // Common random numbers across K!
        }
    }
    for (int b = 0; b < B; b++) {
        c26s_bind_sim_env(se, b, my_side);
        sync_obs_and_masks(&se->sim_envs[b]);
        for (int l = 0; l < L; l++) {
            memcpy(se->gru_state + ((size_t)l * B + b) * H,
                   my_gru_state + (size_t)l * H, (size_t)H * sizeof(float));
            memcpy(se->opp_gru_state + ((size_t)l * B + b) * H,
                   se->opp_root_state + (size_t)l * H, (size_t)H * sizeof(float));
        }
    }

    // Optional: get determinized opponent's tick-0 greedy action (one forward per determinization!)
    int opp_c0[C26S_MAX_DETS] = {0}, opp_t0[C26S_MAX_DETS] = {0};
    if (cfg->opp_react) {
        // Pack the D distinct determinized opponent obs
        for (int d = 0; d < D; d++) {
            memcpy(se->obs_buf + (size_t)d * OBS_SIZE,
                   se->opp_obs_buf + (size_t)(d * K) * OBS_SIZE, (size_t)OBS_SIZE * sizeof(float));
            for (int l = 0; l < L; l++) {
                memcpy(se->opp_gru_state + ((size_t)l * D + d) * H,
                       se->opp_root_state + (size_t)l * H, (size_t)H * sizeof(float));
            }
        }
        c26s_forward_batch(se, D, se->obs_buf, se->opp_gru_state, 1);
        for (int d = 0; d < D; d++) {
            c26s_greedy_from_logits(se->logits + (size_t)d * C26CPU_DEC_OUT,
                                    se->opp_mask_buf + (size_t)(d * K) * C26CPU_MASK_SIZE,
                                    &opp_c0[d], &opp_t0[d]);
        }
        // Broadcast updated opp_gru_state for each determinization to its K branches (no aliasing!)
        float* saved = (float*)malloc((size_t)L * D * H * sizeof(float));
        memcpy(saved, se->opp_gru_state, (size_t)L * D * H * sizeof(float));
        for (int d = 0; d < D; d++) {
            for (int k = 0; k < K; k++) {
                int b = d * K + k;
                for (int l = 0; l < L; l++) {
                    memcpy(se->opp_gru_state + ((size_t)l * B + b) * H,
                           saved + ((size_t)l * D + d) * H, (size_t)H * sizeof(float));
                }
            }
        }
        free(saved);
        // Restore my_side obs_buf (re-sync cleanly)
        for (int b = 0; b < B; b++) sync_obs_and_masks(&se->sim_envs[b]);
    }

    // 5. Roll out all B branches for H_sim ticks accumulating exact discounted Bellman return
    float G[C26S_MAX_BATCH];
    int done[C26S_MAX_BATCH];
    for (int b = 0; b < B; b++) { G[b] = 0.0f; done[b] = 0; }

    float gamma_t = 1.0f;
    int H_sim = cfg->horizon_ticks;
    if (H_sim < 1) H_sim = 1;

    for (int t = 0; t < H_sim; t++) {
        // Choose actions for tick t
        if (t == 0) {
            for (int d = 0; d < D; d++) {
                for (int k = 0; k < K; k++) {
                    int b = d * K + k;
                    se->sim_envs[b].agents[my_side].actions[0] = (float)cands[k].card_act;
                    se->sim_envs[b].agents[my_side].actions[1] = (float)cands[k].tile_act;
                    se->sim_envs[b].agents[opp].actions[0]     = (float)opp_c0[d];
                    se->sim_envs[b].agents[opp].actions[1]     = (float)opp_t0[d];
                }
            }
        } else if (cfg->policy_stride > 0 && (t % cfg->policy_stride) == 0) {
            // Batched greedy continuation for my_side across all B branches
            c26s_forward_batch(se, B, se->obs_buf, se->gru_state, 1);
            for (int b = 0; b < B; b++) {
                if (done[b]) continue;
                int ca = 0, ta = 0;
                c26s_greedy_from_logits(se->logits + (size_t)b * C26CPU_DEC_OUT,
                                        se->mask_buf + (size_t)b * C26CPU_MASK_SIZE, &ca, &ta);
                se->sim_envs[b].agents[my_side].actions[0] = (float)ca;
                se->sim_envs[b].agents[my_side].actions[1] = (float)ta;
            }
            if (cfg->opp_react) {
                c26s_forward_batch(se, B, se->opp_obs_buf, se->opp_gru_state, 1);
                for (int b = 0; b < B; b++) {
                    if (done[b]) continue;
                    int ca = 0, ta = 0;
                    c26s_greedy_from_logits(se->logits + (size_t)b * C26CPU_DEC_OUT,
                                            se->opp_mask_buf + (size_t)b * C26CPU_MASK_SIZE, &ca, &ta);
                    se->sim_envs[b].agents[opp].actions[0] = (float)ca;
                    se->sim_envs[b].agents[opp].actions[1] = (float)ta;
                }
            } else {
                for (int b = 0; b < B; b++) {
                    se->sim_envs[b].agents[opp].actions[0] = 0.0f;
                    se->sim_envs[b].agents[opp].actions[1] = 0.0f;
                }
            }
        } else {
            // Intermediate physics ticks: both sides WAIT
            for (int b = 0; b < B; b++) {
                se->sim_envs[b].agents[my_side].actions[0] = 0.0f;
                se->sim_envs[b].agents[my_side].actions[1] = 0.0f;
                se->sim_envs[b].agents[opp].actions[0]     = 0.0f;
                se->sim_envs[b].agents[opp].actions[1]     = 0.0f;
            }
        }

        // Advance physics 1 tick (0.25s) on all live branches
        for (int b = 0; b < B; b++) {
            if (done[b]) continue;
            puf_step(&se->sim_envs[b]);
            G[b] += gamma_t * se->sim_envs[b].agents[my_side].rewards[0];
            if (se->sim_envs[b].agents[my_side].terminals[0] > 0.5f) {
                done[b] = 1;
            }
        }
        gamma_t *= cfg->gamma;
    }

    int best_k = 0;
    float best_score = -1e30f;

    if (cfg->beam_width > 0 && cfg->ply2_ticks > 0) {
        // === 2-PLY BEAM SEARCH ===
        // 6A. Full batched forward on all B Ply-1 intermediate states (gets V(s_mid) + follow-up logits!)
        c26s_forward_batch(se, B, se->obs_buf, se->gru_state, 1);

        // Rank root candidates by Ply-1 Bellman score; ALWAYS preserve k=0 (WAIT) in beam!
        float s1[C26S_MAX_CANDS];
        int surv[C26S_MAX_CANDS];
        for (int k = 0; k < K; k++) {
            float q_sum = 0.0f;
            for (int d = 0; d < D; d++) {
                int b = d * K + k;
                q_sum += G[b] + gamma_t * (done[b] ? 0.0f : se->values[b]);
            }
            s1[k] = (q_sum / (float)D) + cfg->prior_weight * cands[k].log_prob;
            surv[k] = k;
        }
        // Sort surv[1..K-1] descending by s1, keeping surv[0] = 0 (WAIT)
        for (int i = 1; i < K; i++) {
            for (int j = i + 1; j < K; j++) {
                if (s1[surv[j]] > s1[surv[i]]) {
                    int tmp = surv[i]; surv[i] = surv[j]; surv[j] = tmp;
                }
            }
        }
        int B2 = cfg->ply2_cands > 0 ? cfg->ply2_cands : 3;
        if (B2 > 6) B2 = 6;
        int M = cfg->beam_width < K ? cfg->beam_width : K;
        while (M > 1 && D * M * B2 > se->max_batch) M--;

        // Propose follow-up actions for each surviving (d, m) and snapshot Env/GRU cleanly (no aliasing!)
        C26Cand f_cands[C26S_MAX_BATCH];
        int f_parent_d[C26S_MAX_BATCH], f_parent_m[C26S_MAX_BATCH];
        float f_G[C26S_MAX_BATCH];
        int f_done[C26S_MAX_BATCH];
        int n_child = 0;

        C26SearchConfig cfg_p2 = *cfg;
        cfg_p2.max_cands = B2;

        int n_surv_dm = D * M;
        for (int d = 0; d < D; d++) {
            for (int m = 0; m < M; m++) {
                int orig_k = surv[m];
                int orig_b = d * K + orig_k;
                int sm_idx = d * M + m;
                memcpy(&se->beam_envs[sm_idx], &se->sim_envs[orig_b], sizeof(Env));
                for (int l = 0; l < L; l++) {
                    memcpy(se->beam_gru + ((size_t)l * n_surv_dm + sm_idx) * H,
                           se->gru_state + ((size_t)l * B + orig_b) * H, (size_t)H * sizeof(float));
                }
                if (done[orig_b]) {
                    // Already terminal in Ply 1: single dummy child preserves G[orig_b]
                    f_cands[n_child] = (C26Cand){0, 0, 0.0f, 0.0f};
                    f_parent_d[n_child] = d;
                    f_parent_m[n_child] = m;
                    f_G[n_child] = G[orig_b];
                    f_done[n_child] = 1;
                    n_child++;
                } else {
                    C26Cand local_c[C26S_MAX_CANDS];
                    float wp2 = 1.0f;
                    int gc2 = 0, gt2 = 0;
                    int nf = c26s_propose_candidates(&se->sim_envs[orig_b], my_side,
                                                     se->logits + (size_t)orig_b * C26CPU_DEC_OUT,
                                                     se->mask_buf + (size_t)orig_b * C26CPU_MASK_SIZE,
                                                     &cfg_p2, local_c, &wp2, &gc2, &gt2);
                    if (nf > B2) nf = B2;
                    for (int j = 0; j < nf && n_child < se->max_batch; j++) {
                        f_cands[n_child]    = local_c[j];
                        f_parent_d[n_child] = d;
                        f_parent_m[n_child] = m;
                        f_G[n_child]        = G[orig_b];
                        f_done[n_child]     = 0;
                        n_child++;
                    }
                }
            }
        }

        // Populate Ply-2 child branches from saved snapshots
        for (int c = 0; c < n_child; c++) {
            int sm_idx = f_parent_d[c] * M + f_parent_m[c];
            memcpy(&se->sim_envs[c], &se->beam_envs[sm_idx], sizeof(Env));
            c26s_bind_sim_env(se, c, my_side);
            for (int l = 0; l < L; l++) {
                memcpy(se->gru_state + ((size_t)l * n_child + c) * H,
                       se->beam_gru + ((size_t)l * n_surv_dm + sm_idx) * H, (size_t)H * sizeof(float));
            }
        }

        // Roll out Ply-2 exact physics for cfg->ply2_ticks
        float g2 = gamma_t;
        for (int t = 0; t < cfg->ply2_ticks; t++) {
            for (int c = 0; c < n_child; c++) {
                if (f_done[c]) continue;
                if (t == 0) {
                    se->sim_envs[c].agents[my_side].actions[0] = (float)f_cands[c].card_act;
                    se->sim_envs[c].agents[my_side].actions[1] = (float)f_cands[c].tile_act;
                } else {
                    se->sim_envs[c].agents[my_side].actions[0] = 0.0f;
                    se->sim_envs[c].agents[my_side].actions[1] = 0.0f;
                }
                se->sim_envs[c].agents[opp].actions[0] = 0.0f;
                se->sim_envs[c].agents[opp].actions[1] = 0.0f;
                puf_step(&se->sim_envs[c]);
                f_G[c] += g2 * se->sim_envs[c].agents[my_side].rewards[0];
                if (se->sim_envs[c].agents[my_side].terminals[0] > 0.5f) {
                    f_done[c] = 1;
                }
            }
            g2 *= cfg->gamma;
        }

        // One batched VALUE-ONLY eval across all n_child Ply-2 leaves!
        c26s_forward_batch(se, n_child, se->obs_buf, se->gru_state, 0);

        // Backpropagate MAX over follow-ups for each (d, m), then average across d
        float max_dm[C26S_MAX_DETS * C26S_MAX_CANDS];
        for (int i = 0; i < D * M; i++) max_dm[i] = -1e30f;
        for (int c = 0; c < n_child; c++) {
            int dm = f_parent_d[c] * M + f_parent_m[c];
            float q_leaf = f_G[c] + g2 * (f_done[c] ? 0.0f : se->values[c]);
            if (q_leaf > max_dm[dm]) max_dm[dm] = q_leaf;
        }
        for (int m = 0; m < M; m++) {
            int orig_k = surv[m];
            float q_sum = 0.0f;
            for (int d = 0; d < D; d++) q_sum += max_dm[d * M + m];
            float q_mean = q_sum / (float)D;
            cands[orig_k].q_value = q_mean;
            float score = q_mean + cfg->prior_weight * cands[orig_k].log_prob;
            if (score > best_score) {
                best_score = score;
                best_k = orig_k;
            }
        }
    } else {
        // === 1-PLY PHYSLEAF (default fast champion) ===
        // 6. Batched VALUE-ONLY evaluation on all B leaf states (skips spatial decoder!)
        c26s_forward_batch(se, B, se->obs_buf, se->gru_state, 0);

        // 7. Aggregate Q-values over determinizations + prior tie-breaker and pick argmax!
        for (int k = 0; k < K; k++) {
            float q_sum = 0.0f;
            for (int d = 0; d < D; d++) {
                int b = d * K + k;
                float leaf_v = done[b] ? 0.0f : se->values[b];
                q_sum += G[b] + gamma_t * leaf_v;
            }
            float q_mean = q_sum / (float)D;
            cands[k].q_value = q_mean;
            float score = q_mean + cfg->prior_weight * cands[k].log_prob;
            if (score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
    }

    *out_card = cands[best_k].card_act;
    *out_tile = cands[best_k].tile_act;

    // Track diagnostics
    if (*out_card != greedy_card || *out_tile != greedy_tile) {
        se->override_ticks++;
        if (greedy_card > 0 && *out_card == 0) {
            se->override_to_wait++;
        } else if (*out_card == greedy_card && *out_card > 0) {
            se->override_spell_tile++;
        } else {
            se->override_diff_card++;
        }
    }
}

#endif // CLASH26_SEARCH_H
