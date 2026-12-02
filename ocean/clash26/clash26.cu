// Clash26 v4.2 / v6.0 MAX: 18x32 (1 tile) 3-scale NHWC depthwise-separable U-Net
// + autoregressive card-query pointer decoder (Phase-2 Mega-Fused Blackwell/Ampere CUDA kernels).
// Included by src/ocean.cu when building with -DPUFFER_CLASH26.
//
// Action space: ACT_SIZES = {6, 576} (NUM_ATNS = 2, MASK_SIZE = 582; card 5 = champion ability):
//   Head 0: card_act in {0=WAIT, 1..4=hand slot 0..3, 5=champion ability}
//   Head 1: tile_act in {0..575} (1x1 tile on the 18x32 board, conditioned on card_act in 1..4)
//   action_mask[6 + t]: 4-bit bitmask, bit s = hand slot s legal at tile t.

#define C26_H1        32
#define C26_W1        18
#define C26_SP1       (C26_H1 * C26_W1) // 576 1x1 tiles
#define C26_H2        16
#define C26_W2        9
#define C26_SP2       (C26_H2 * C26_W2) // 144
#define C26_H3        8
#define C26_W3        5
#define C26_SP3       (C26_H3 * C26_W3) // 40

#define C26_GRID_CH   8
#define C26_GRID_OFF  222 // v4.4: 21 global + 12 towers + 80 hand/next + 109 opponent tracker
#define C26_GRID_END  (C26_GRID_OFF + C26_GRID_CH * C26_SP1) // 4830
#define C26_ENT_DIM   497 // 448 entities + v4.6 tail (own cycle 48, drill time 1)
#define C26_VEC_DIM   (C26_GRID_OFF + C26_ENT_DIM)           // 719

#ifdef CLASH26_V6
#define C26_ENT_N       32 // 16 allies + 16 enemies
#define C26_ENT_FEAT    14 // features per entity in obs[C26_GRID_END..]
#define C26_ENT_IN      16 // [14 entity features, is_ally (+1/-1), 1.0 bias]
#define C26_ENT_HID     32 // 2-layer Entity MLP hidden dim (nonlinear card interactions!)
#define C26_ENT_SC_CH   16 // scattered entity-semantic channels written into 32x18 stem
#define C26_STEM_IC     (12 + C26_ENT_SC_CH) // 28: 8 grid + 4 geom + 16 entity scatter
#define C26_C1          32 // 2x wider fine U-Net & pointer keys (exact 32-thread warp!)
#define C26_CH          64 // 2x wider mid/coarse U-Net (16x9 and 8x5 -> 2560 macro flat!)
#define C26_KEY_SCALE   0.176776695f // 1 / sqrt(32)
#define C26_PRIV_OFF    (C26_GRID_END + C26_ENT_DIM) // 5327
#define C26_PRIV_DIM    84 // true opponent elixir/overflow/pending (4) + 5 hand/next cards (80)
#define C26_PRIV_HID    128 // Asymmetric Privileged Critic MLP hidden size
#else
#define C26_STEM_IC     12 // 8 grid + y + x + river/bridge/tower geometry + midline cue
#define C26_C1          16 // channels at 32x18
#define C26_CH          32 // channels at 16x9 and 8x5
#define C26_KEY_SCALE   0.25f // 1 / sqrt(16)
#endif
#define C26_CONV_FLAT   (C26_SP3 * C26_CH) // 1280 (v4.6) or 2560 (v6 MAX)
#define C26_CONCAT      (C26_CONV_FLAT + C26_VEC_DIM) // 1999 or 3279

#define C26_DEC_SLOTS   4
#define C26_CARD_N      (2 + C26_DEC_SLOTS)                        // 6: WAIT, 4 slots, ability
#define C26_MASK_SIZE   (C26_CARD_N + C26_SP1)                     // 582
#define C26_DEC_OUT     (C26_CARD_N + C26_DEC_SLOTS * C26_SP1 + 1) // 2311
#define C26_DEC_KEYS    (C26_DEC_SLOTS * C26_C1)                   // 64 (v4.6) or 128 (v6)
#define C26_SEED_OUT    (C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N + 1) // 1351 or 2695

#define C26_DW_CHUNKS      256 // 1-pass 9-tap deterministic DW3x3 wgrad chunks (fills all 188 Blackwell SMs!)
#define C26_DW_PART_STRIDE (C26_DW_CHUNKS * C26_CH * 9)

static inline int c26_grid(int64_t n) {
    int64_t g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return (int)(g > 65535 ? 65535 : (g < 1 ? 1 : g));
}

// --- Core NHWC Kernels (SMEM-Tiled, 128-bit Vectorized, Zero-Copy Fusions!) ---

// Coalesced NCHW->NHWC stem builder: 1 block per (b, 32-tile chunk), 18 chunks = 576 tiles.
__global__ void c26_obs_to_stem_nhwc(
        const precision_t* __restrict__ obs, precision_t* __restrict__ stem,
        int B, int obs_size) {
    __shared__ precision_t s_grid[32][9]; // +1 pad: zero bank conflicts
    __shared__ float s_geom[32][4];
    int b = blockIdx.x;
    int sp_base = blockIdx.y * 32;
    int tid = threadIdx.x;
    int w = tid >> 5;      // 0..7 (grid channel)
    int lane = tid & 31;   // 0..31 (tile offset)

    s_grid[lane][w] = obs[(int64_t)b * obs_size + C26_GRID_OFF + w * C26_SP1 + (sp_base + lane)];
    if (tid < 32) {
        int sp = sp_base + tid;
        int r = sp / C26_W1;
        int c = sp - r * C26_W1;
        s_geom[tid][0] = (float)r * (1.0f / 31.0f);
        s_geom[tid][1] = (float)c * (1.0f / 17.0f);
        float g;
        if (r == 15 || r == 16) {
            g = (c == 3 || c == 14) ? 1.0f : -1.0f;
        } else if ((((r >= 5 && r <= 7) || (r >= 24 && r <= 26))
                    && ((c >= 2 && c <= 4) || (c >= 13 && c <= 15)))
                || (((r >= 1 && r <= 4) || (r >= 27 && r <= 30))
                    && (c >= 7 && c <= 10))) {
            g = 0.5f;
        } else {
            g = 0.0f;
        }
        s_geom[tid][2] = g;
        s_geom[tid][3] = 1.0f - fabsf((float)c - 8.5f) * (1.0f / 8.5f);
    }
    __syncthreads();

    precision_t* dst = stem + ((int64_t)b * C26_SP1 + sp_base) * C26_STEM_IC;
    const precision_t zero = from_float(0.0f);
    constexpr int TOTAL = 32 * C26_STEM_IC;
    for (int i = tid; i < TOTAL; i += 256) {
        int t = i / C26_STEM_IC;
        int ch = i - t * C26_STEM_IC;
        precision_t v;
        if (ch < C26_GRID_CH) {
            v = s_grid[t][ch];
        } else if (ch < 12) {
            v = from_float(s_geom[t][ch - 8]);
        } else {
            v = zero;
        }
        dst[i] = v;
    }
}

#ifdef CLASH26_V6
// Fused privileged critic slice copy + per-entity input builder.
__global__ void c26_build_ent_and_priv(
        const precision_t* __restrict__ obs,
        precision_t* __restrict__ ent_in,
        precision_t* __restrict__ priv_obs,
        int B, int obs_size) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const precision_t* ob = obs + (int64_t)b * obs_size;
    if (tid < C26_PRIV_DIM) {
        priv_obs[(int64_t)b * C26_PRIV_DIM + tid] = ob[C26_PRIV_OFF + tid];
    }
    precision_t* eb = ent_in + (int64_t)b * C26_ENT_N * C26_ENT_IN;
    #pragma unroll
    for (int i = tid; i < C26_ENT_N * C26_ENT_IN; i += 256) {
        int u = i >> 4;
        int f = i & 15;
        const precision_t* eo = ob + C26_GRID_END + u * C26_ENT_FEAT;
        float hp = to_float(eo[2]);
        float v = 0.0f;
        if (hp > 0.0f) {
            if (f < C26_ENT_FEAT) {
                v = to_float(eo[f]);
            } else if (f == C26_ENT_FEAT) {
                v = (u < (C26_ENT_N / 2)) ? 1.0f : -1.0f;
            } else {
                v = 1.0f;
            }
        }
        eb[i] = from_float(v);
    }
}

// Deterministic zero-atomic scatter-add of entity embeddings (B*32, 16) into stem_in[..., 12..27].
__global__ void c26_entity_scatter_fwd(
        const precision_t* __restrict__ ent_in,
        const precision_t* __restrict__ ent_emb,
        precision_t* __restrict__ stem, int B) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int b = (int)(idx >> 4);
    if (b >= B) return;
    int k = (int)(idx & 15);
    const precision_t* eib = ent_in + (int64_t)b * C26_ENT_N * C26_ENT_IN;
    const precision_t* emb = ent_emb + (int64_t)b * C26_ENT_N * C26_ENT_SC_CH;
    precision_t* sb = stem + (int64_t)b * C26_SP1 * C26_STEM_IC + 12 + k;
    for (int u = 0; u < C26_ENT_N; u++) {
        const precision_t* ei = eib + u * C26_ENT_IN;
        if (to_float(ei[2]) <= 0.0f) continue;
        int gx = (int)(to_float(ei[0]) * (float)C26_W1);
        int gy = (int)(to_float(ei[1]) * (float)C26_H1);
        if (gx < 0) gx = 0;
        if (gx >= C26_W1) gx = C26_W1 - 1;
        if (gy < 0) gy = 0;
        if (gy >= C26_H1) gy = C26_H1 - 1;
        int sp = gy * C26_W1 + gx;
        float val = to_float(emb[u * C26_ENT_SC_CH + k]);
        precision_t* dst = sb + (int64_t)sp * C26_STEM_IC;
        *dst = from_float(to_float(*dst) + val);
    }
}

// Fused sparse entity scatter backward directly from f0_grad (B*576, 32) and c1_pw_w (32, 28):
// eliminates stem_in_grad (530 MB VRAM) and the 95%-wasted (9.4M x 32 x 28) GEMM!
__global__ void c26_entity_scatter_bwd_fused(
        const precision_t* __restrict__ ent_in,
        const precision_t* __restrict__ ent_emb,
        const precision_t* __restrict__ f0_grad,
        const precision_t* __restrict__ c1_pw_w,
        precision_t* __restrict__ grad_ent_emb, int B) {
    __shared__ float sw[C26_C1][C26_ENT_SC_CH];
    __shared__ float sfg[16][C26_C1];
    int tid = threadIdx.x;
    for (int i = tid; i < C26_C1 * C26_ENT_SC_CH; i += 256) {
        int oc = i >> 4;
        int k = i & 15;
        sw[oc][k] = to_float(c1_pw_w[oc * C26_STEM_IC + 12 + k]);
    }
    __syncthreads();

    int local_row = tid >> 4;
    int k = tid & 15;
    int64_t row = (int64_t)blockIdx.x * 16 + local_row;
    int64_t total_rows = (int64_t)B * C26_ENT_N;
    if (row >= total_rows) return;

    int b = (int)(row >> 5);
    const precision_t* ei = ent_in + row * C26_ENT_IN;
    int64_t out_idx = row * C26_ENT_SC_CH + k;
    if (to_float(ei[2]) <= 0.0f) {
        grad_ent_emb[out_idx] = from_float(0.0f);
        return;
    }
    int gx = (int)(to_float(ei[0]) * (float)C26_W1);
    int gy = (int)(to_float(ei[1]) * (float)C26_H1);
    if (gx < 0) gx = 0;
    if (gx >= C26_W1) gx = C26_W1 - 1;
    if (gy < 0) gy = 0;
    if (gy >= C26_H1) gy = C26_H1 - 1;
    int sp = gy * C26_W1 + gx;
    const precision_t* fg = f0_grad + ((int64_t)b * C26_SP1 + sp) * C26_C1;
    sfg[local_row][k] = to_float(fg[k]);
    sfg[local_row][k + 16] = to_float(fg[k + 16]);
    __syncwarp((tid & 16) ? 0xffff0000u : 0x0000ffffu);

    if (to_float(ent_emb[out_idx]) <= 0.0f) {
        grad_ent_emb[out_idx] = from_float(0.0f);
        return;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int oc = 0; oc < C26_C1; oc++) {
        acc += sfg[local_row][oc] * sw[oc][k];
    }
    grad_ent_emb[out_idx] = from_float(acc);
}

// Concatenate [h (B, H), priv_obs (B, 84)] -> priv_in (B, H + 84).
__global__ void c26_build_priv_in(
        const precision_t* __restrict__ h,
        const precision_t* __restrict__ priv_obs,
        precision_t* __restrict__ priv_in, int B, int H) {
    int cols = H + C26_PRIV_DIM;
    int b = blockIdx.x;
    const precision_t* hb = h + (int64_t)b * H;
    const precision_t* pb = priv_obs + (int64_t)b * C26_PRIV_DIM;
    precision_t* dst = priv_in + (int64_t)b * cols;
    for (int c = threadIdx.x; c < cols; c += 256) {
        dst[c] = (c < H) ? hb[c] : pb[c - H];
    }
}

__global__ void c26_priv_val_add(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ priv_val, int B) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += blockDim.x * gridDim.x) {
        precision_t* dst = &out[(int64_t)b * C26_DEC_OUT + (C26_DEC_OUT - 1)];
        *dst = from_float(to_float(*dst) + to_float(priv_val[b]));
    }
}

__global__ void c26_cast_grad_value(
        const float* __restrict__ grad_value,
        precision_t* __restrict__ priv_vgrad, int B) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += blockDim.x * gridDim.x) {
        priv_vgrad[b] = from_float(grad_value[b]);
    }
}

__global__ void c26_add_priv_grad_h(
        precision_t* __restrict__ grad_h,
        const precision_t* __restrict__ priv_in_grad, int B, int H) {
    int cols = H + C26_PRIV_DIM;
    int b = blockIdx.x;
    precision_t* gh = grad_h + (int64_t)b * H;
    const precision_t* pg = priv_in_grad + (int64_t)b * cols;
    for (int c = threadIdx.x; c < H; c += 256) {
        gh[c] = from_float(to_float(gh[c]) + to_float(pg[c]));
    }
}
#endif

// --- Shared-Memory Tiled NHWC Depthwise 3x3 Convs (Fused RELU_SRC, SELF_RESID, MASK_RELU!) ---

template<int IH, int IW, int OH, int OW, int C, int STRIDE, int ADD_RESID, int DO_RELU, int RELU_SRC = 0>
__global__ void c26_dw3x3_fwd_smem(
        const precision_t* __restrict__ src,
        const precision_t* __restrict__ w,
        precision_t* __restrict__ dst) {
    static_assert((IW * C) % 8 == 0, "IW*C must be multiple of 8 for uint4 load");
    static_assert((C & (C - 1)) == 0 && C <= 256, "C must be power of 2 <= 256");
    constexpr int TILE_OH = 8;
    constexpr int MAX_IN_H = (STRIDE == 1) ? (TILE_OH + 2) : ((TILE_OH - 1) * 2 + 3);
    __shared__ __align__(16) precision_t smem[MAX_IN_H * IW * C];

    int b = blockIdx.x;
    int ty = blockIdx.y;
    int tid = threadIdx.x;
    int oh0 = ty * TILE_OH;
    int oh_cnt = (oh0 + TILE_OH <= OH) ? TILE_OH : (OH - oh0);
    int ih_start = (oh0 * STRIDE > 0) ? (oh0 * STRIDE - 1) : 0;
    int ih_end = (oh0 + oh_cnt - 1) * STRIDE + 1;
    if (ih_end >= IH) ih_end = IH - 1;
    int n_in_rows = ih_end - ih_start + 1;

    const precision_t* sb = src + ((int64_t)b * IH + ih_start) * IW * C;
    int load_elems = n_in_rows * IW * C;
#ifndef PRECISION_FLOAT
    int load_v = load_elems >> 3;
    const uint4* sv = (const uint4*)sb;
    uint4* dv = (uint4*)smem;
    const __nv_bfloat16 z = from_float(0.0f);
    for (int i = tid; i < load_v; i += 256) {
        uint4 v = sv[i];
        if constexpr (RELU_SRC) {
            __nv_bfloat16* p = (__nv_bfloat16*)&v;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (to_float(p[j]) < 0.0f) p[j] = z;
            }
        }
        dv[i] = v;
    }
#else
    for (int i = tid; i < load_elems; i += 256) {
        float x = sb[i];
        if constexpr (RELU_SRC) { if (x < 0.0f) x = 0.0f; }
        smem[i] = x;
    }
#endif
    __syncthreads();

    int c = tid & (C - 1);
    int sp_off = tid / C;
    constexpr int SP_STEP = 256 / C;
    const precision_t* wc = w + c * 9;
    float wk0 = to_float(wc[0]), wk1 = to_float(wc[1]), wk2 = to_float(wc[2]);
    float wk3 = to_float(wc[3]), wk4 = to_float(wc[4]), wk5 = to_float(wc[5]);
    float wk6 = to_float(wc[6]), wk7 = to_float(wc[7]), wk8 = to_float(wc[8]);

    precision_t* db = dst + ((int64_t)b * OH + oh0) * OW * C + c;
    int out_sp = oh_cnt * OW;
    for (int lsp = sp_off; lsp < out_sp; lsp += SP_STEP) {
        int loh = lsp / OW;
        int ow = lsp - loh * OW;
        int oh = oh0 + loh;
        float sum = 0.0f;
        int ih0_r = oh * STRIDE - 1;
        int iw0_c = ow * STRIDE - 1;
        if (ih0_r >= 0 && ih0_r < IH) {
            const precision_t* sr = smem + (ih0_r - ih_start) * (IW * C) + c;
            if (iw0_c >= 0)      sum += to_float(sr[iw0_c * C]) * wk0;
            if (iw0_c + 1 < IW)  sum += to_float(sr[(iw0_c + 1) * C]) * wk1;
            if (iw0_c + 2 < IW)  sum += to_float(sr[(iw0_c + 2) * C]) * wk2;
        }
        int ih1_r = ih0_r + 1;
        if (ih1_r >= 0 && ih1_r < IH) {
            const precision_t* sr = smem + (ih1_r - ih_start) * (IW * C) + c;
            if (iw0_c >= 0)      sum += to_float(sr[iw0_c * C]) * wk3;
            if (iw0_c + 1 < IW)  sum += to_float(sr[(iw0_c + 1) * C]) * wk4;
            if (iw0_c + 2 < IW)  sum += to_float(sr[(iw0_c + 2) * C]) * wk5;
        }
        int ih2_r = ih0_r + 2;
        if (ih2_r >= 0 && ih2_r < IH) {
            const precision_t* sr = smem + (ih2_r - ih_start) * (IW * C) + c;
            if (iw0_c >= 0)      sum += to_float(sr[iw0_c * C]) * wk6;
            if (iw0_c + 1 < IW)  sum += to_float(sr[(iw0_c + 1) * C]) * wk7;
            if (iw0_c + 2 < IW)  sum += to_float(sr[(iw0_c + 2) * C]) * wk8;
        }
        if constexpr (ADD_RESID) {
            sum += to_float(smem[((oh - ih_start) * IW + ow) * C + c]);
        }
        if constexpr (DO_RELU) {
            if (sum < 0.0f) sum = 0.0f;
        }
        db[lsp * C] = from_float(sum);
    }
}

template<int IH, int IW, int OH, int OW, int C, int STRIDE, int ADD_RESID, int DO_RELU, int RELU_SRC = 0>
static inline void c26_launch_dw3x3_fwd(
        const precision_t* src, const precision_t* w, precision_t* dst,
        int B, cudaStream_t stream) {
    constexpr int N_TILES = (OH + 7) / 8;
    c26_dw3x3_fwd_smem<IH, IW, OH, OW, C, STRIDE, ADD_RESID, DO_RELU, RELU_SRC>
        <<<dim3(B, N_TILES), 256, 0, stream>>>(src, w, dst);
}

// Exact transpose of DW3x3 for grad_in, SMEM-tiled + fused SELF_RESID (zero HBM re-read!)
// + fused MASK_RELU (eliminates 5 separate relu_bwd_inplace HBM round-trips!).
template<int IH, int IW, int OH, int OW, int C, int STRIDE, int SELF_RESID = 0, int MASK_RELU = 0>
__global__ void c26_dw3x3_bwd_in_smem(
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ w,
        const precision_t* __restrict__ resid_grad,
        const precision_t* __restrict__ relu_out,
        precision_t* __restrict__ grad_in) {
    static_assert((OW * C) % 8 == 0, "OW*C must be multiple of 8 for uint4 load");
    static_assert((C & (C - 1)) == 0 && C <= 256, "C must be power of 2 <= 256");
    static_assert(!SELF_RESID || (STRIDE == 1 && IH == OH && IW == OW), "SELF_RESID requires s=1 same shape");
    constexpr int TILE_IH = 8;
    constexpr int MAX_OUT_H = (STRIDE == 1) ? (TILE_IH + 2) : (TILE_IH / 2 + 2);
    __shared__ __align__(16) precision_t smem[MAX_OUT_H * OW * C];

    int b = blockIdx.x;
    int ty = blockIdx.y;
    int tid = threadIdx.x;
    int ih0 = ty * TILE_IH;
    int ih_cnt = (ih0 + TILE_IH <= IH) ? TILE_IH : (IH - ih0);
    int oh_start = (STRIDE == 1) ? (ih0 > 0 ? ih0 - 1 : 0) : (ih0 > 0 ? ((ih0 - 1) >> 1) : 0);
    int oh_end = (STRIDE == 1) ? (ih0 + ih_cnt) : ((ih0 + ih_cnt) >> 1);
    if (oh_end >= OH) oh_end = OH - 1;
    int n_out_rows = oh_end - oh_start + 1;

    const precision_t* gb = grad_out + ((int64_t)b * OH + oh_start) * OW * C;
    int load_elems = n_out_rows * OW * C;
#ifndef PRECISION_FLOAT
    int load_v = load_elems >> 3;
    const uint4* gv = (const uint4*)gb;
    uint4* dv = (uint4*)smem;
    for (int i = tid; i < load_v; i += 256) {
        dv[i] = gv[i];
    }
#else
    for (int i = tid; i < load_elems; i += 256) {
        smem[i] = gb[i];
    }
#endif
    __syncthreads();

    int c = tid & (C - 1);
    int sp_off = tid / C;
    constexpr int SP_STEP = 256 / C;
    const precision_t* wc = w + c * 9;
    float wk[9];
    #pragma unroll
    for (int kk = 0; kk < 9; kk++) wk[kk] = to_float(wc[kk]);

    int64_t base_in = ((int64_t)b * IH + ih0) * IW * C + c;
    int in_sp = ih_cnt * IW;
    for (int lsp = sp_off; lsp < in_sp; lsp += SP_STEP) {
        int lih = lsp / IW;
        int iw = lsp - lih * IW;
        int ih = ih0 + lih;
        int64_t out_idx = base_in + (int64_t)lsp * C;
        if constexpr (MASK_RELU) {
            if (to_float(relu_out[out_idx]) <= 0.0f) {
                grad_in[out_idx] = from_float(0.0f);
                continue;
            }
        }
        float sum;
        if constexpr (SELF_RESID) {
            sum = to_float(smem[((ih - oh_start) * OW + iw) * C + c]);
        } else {
            sum = resid_grad ? to_float(resid_grad[out_idx]) : 0.0f;
        }
        #pragma unroll
        for (int kh = 0; kh < 3; kh++) {
            int th = ih + 1 - kh;
            if (STRIDE == 2 && (th & 1)) continue;
            int oh = (STRIDE == 2) ? (th >> 1) : th;
            if (oh < 0 || oh >= OH) continue;
            const precision_t* sr = smem + (oh - oh_start) * (OW * C) + c;
            #pragma unroll
            for (int kw = 0; kw < 3; kw++) {
                int tw = iw + 1 - kw;
                if (STRIDE == 2 && (tw & 1)) continue;
                int ow = (STRIDE == 2) ? (tw >> 1) : tw;
                if (ow < 0 || ow >= OW) continue;
                sum += to_float(sr[ow * C]) * wk[kh * 3 + kw];
            }
        }
        grad_in[out_idx] = from_float(sum);
    }
}

template<int IH, int IW, int OH, int OW, int C, int STRIDE, int SELF_RESID = 0, int MASK_RELU = 0>
static inline void c26_launch_dw3x3_bwd_in(
        const precision_t* grad_out, const precision_t* w,
        const precision_t* resid_grad, const precision_t* relu_out,
        precision_t* grad_in, int B, cudaStream_t stream) {
    constexpr int N_TILES = (IH + 7) / 8;
    c26_dw3x3_bwd_in_smem<IH, IW, OH, OW, C, STRIDE, SELF_RESID, MASK_RELU>
        <<<dim3(B, N_TILES), 256, 0, stream>>>(grad_out, w, resid_grad, relu_out, grad_in);
}

// 1-pass 9-tap deterministic SMEM wgrad for DW3x3 (+ fused RELU_SRC for raw pre-ReLU f0/f2!).
template<int IH, int IW, int OH, int OW, int C, int STRIDE, int RELU_SRC = 0>
__global__ void c26_dw3x3_bwd_w_fused9(
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ src,
        float* __restrict__ partials, // (C26_DW_CHUNKS, C, 9)
        int B) {
    static_assert((IW * C) % 8 == 0, "IW*C must be multiple of 8");
    static_assert((C & (C - 1)) == 0 && C <= 256, "C must be power of 2 <= 256");
    constexpr int TILE_OH = 8;
    constexpr int MAX_IN_H = (STRIDE == 1) ? (TILE_OH + 2) : ((TILE_OH - 1) * 2 + 3);
    __shared__ __align__(16) precision_t smem[MAX_IN_H * IW * C];
    __shared__ float sred[256];

    int chunk = blockIdx.x;
    int tid = threadIdx.x;
    int b_start = (int)(((int64_t)B * chunk) / C26_DW_CHUNKS);
    int b_end   = (int)(((int64_t)B * (chunk + 1)) / C26_DW_CHUNKS);
    int c = tid & (C - 1);
    int r_off = tid / C;
    constexpr int ROWS_PER_BLK = 256 / C;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f;
    float acc6 = 0.0f, acc7 = 0.0f, acc8 = 0.0f;

    for (int b = b_start; b < b_end; b++) {
        for (int oh0 = 0; oh0 < OH; oh0 += TILE_OH) {
            int oh_cnt = (oh0 + TILE_OH <= OH) ? TILE_OH : (OH - oh0);
            int ih_start = (oh0 * STRIDE > 0) ? (oh0 * STRIDE - 1) : 0;
            int ih_end = (oh0 + oh_cnt - 1) * STRIDE + 1;
            if (ih_end >= IH) ih_end = IH - 1;
            int n_in_rows = ih_end - ih_start + 1;

            const precision_t* sb = src + ((int64_t)b * IH + ih_start) * IW * C;
            int load_elems = n_in_rows * IW * C;
#ifndef PRECISION_FLOAT
            int load_v = load_elems >> 3;
            const uint4* sv = (const uint4*)sb;
            uint4* dv = (uint4*)smem;
            const __nv_bfloat16 z_bf16 = from_float(0.0f);
            for (int i = tid; i < load_v; i += 256) {
                uint4 v = sv[i];
                if constexpr (RELU_SRC) {
                    __nv_bfloat16* p = (__nv_bfloat16*)&v;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (to_float(p[j]) < 0.0f) p[j] = z_bf16;
                    }
                }
                dv[i] = v;
            }
#else
            for (int i = tid; i < load_elems; i += 256) {
                float x = sb[i];
                if constexpr (RELU_SRC) { if (x < 0.0f) x = 0.0f; }
                smem[i] = x;
            }
#endif
            __syncthreads();

            const precision_t* gb = grad_out + ((int64_t)b * OH + oh0) * OW * C + c;
            int out_sp = oh_cnt * OW;
            for (int lsp = r_off; lsp < out_sp; lsp += ROWS_PER_BLK) {
                float g = to_float(gb[lsp * C]);
                int loh = lsp / OW;
                int ow = lsp - loh * OW;
                int oh = oh0 + loh;
                int ih0_r = oh * STRIDE - 1;
                int iw0_c = ow * STRIDE - 1;
                if (ih0_r >= 0 && ih0_r < IH) {
                    const precision_t* sr = smem + (ih0_r - ih_start) * (IW * C) + c;
                    if (iw0_c >= 0)      acc0 += g * to_float(sr[iw0_c * C]);
                    if (iw0_c + 1 < IW)  acc1 += g * to_float(sr[(iw0_c + 1) * C]);
                    if (iw0_c + 2 < IW)  acc2 += g * to_float(sr[(iw0_c + 2) * C]);
                }
                int ih1_r = ih0_r + 1;
                if (ih1_r >= 0 && ih1_r < IH) {
                    const precision_t* sr = smem + (ih1_r - ih_start) * (IW * C) + c;
                    if (iw0_c >= 0)      acc3 += g * to_float(sr[iw0_c * C]);
                    if (iw0_c + 1 < IW)  acc4 += g * to_float(sr[(iw0_c + 1) * C]);
                    if (iw0_c + 2 < IW)  acc5 += g * to_float(sr[(iw0_c + 2) * C]);
                }
                int ih2_r = ih0_r + 2;
                if (ih2_r >= 0 && ih2_r < IH) {
                    const precision_t* sr = smem + (ih2_r - ih_start) * (IW * C) + c;
                    if (iw0_c >= 0)      acc6 += g * to_float(sr[iw0_c * C]);
                    if (iw0_c + 1 < IW)  acc7 += g * to_float(sr[(iw0_c + 1) * C]);
                    if (iw0_c + 2 < IW)  acc8 += g * to_float(sr[(iw0_c + 2) * C]);
                }
            }
            __syncthreads();
        }
    }

    float accs[9] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8};
    #pragma unroll
    for (int kk = 0; kk < 9; kk++) {
        sred[tid] = accs[kk];
        __syncthreads();
        if (tid < C) {
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_BLK; r++) {
                s += sred[r * C + tid];
            }
            partials[(chunk * C + tid) * 9 + kk] = s;
        }
        __syncthreads();
    }
}

__global__ void c26_dw3x3_bwd_w_reduce(
        const float* __restrict__ partials,
        precision_t* __restrict__ wgrad, int C) {
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= C * 9) return;
    int c = wid / 9;
    int kk = wid % 9;
    float sum = 0.0f;
    #pragma unroll 8
    for (int ch = 0; ch < C26_DW_CHUNKS; ch++) {
        sum += partials[(ch * C + c) * 9 + kk];
    }
    wgrad[wid] = from_float(sum);
}

template<int IH, int IW, int OH, int OW, int C, int STRIDE, int RELU_SRC = 0>
static inline void c26_launch_dw3x3_bwd_w(
        const precision_t* grad_out, const precision_t* src,
        float* partials, precision_t* wgrad,
        int B, cudaStream_t stream) {
    c26_dw3x3_bwd_w_fused9<IH, IW, OH, OW, C, STRIDE, RELU_SRC>
        <<<C26_DW_CHUNKS, 256, 0, stream>>>(grad_out, src, partials, B);
    c26_dw3x3_bwd_w_reduce<<<c26_grid(C * 9), BLOCK_SIZE, 0, stream>>>(
        partials, wgrad, C);
}

// Async side-stream DW3x3 wgrad overlapping concurrently with bwd_in on main_stream!
template<int IH, int IW, int OH, int OW, int C, int STRIDE, int RELU_SRC = 0>
static inline void c26_launch_dw3x3_bwd_w_async(
        const precision_t* grad_out, const precision_t* src,
        float* partials, precision_t* wgrad,
        int B, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    c26_launch_dw3x3_bwd_w<IH, IW, OH, OW, C, STRIDE, RELU_SRC>(
        grad_out, src, partials, wgrad, B, g_dw_stream);
}

// --- Vectorized Elementwise & Fused Concat/Slice Kernels ---

// Fused ReLU(f3) + concat [ReLU(f3), prefix(222), entities(497)] -> eliminates relu_inplace(f3)!
__global__ void c26_concat_obs_kernel(
        precision_t* __restrict__ out, const precision_t* __restrict__ f3,
        const precision_t* __restrict__ obs, int B, int obs_size) {
    int b = blockIdx.x;
    const precision_t* f3b = f3 + (int64_t)b * C26_CONV_FLAT;
    const precision_t* ob = obs + (int64_t)b * obs_size;
    precision_t* dst = out + (int64_t)b * C26_CONCAT;
    const precision_t zero = from_float(0.0f);
    for (int c = threadIdx.x; c < C26_CONCAT; c += 256) {
        precision_t v;
        if (c < C26_CONV_FLAT) {
            float x = to_float(f3b[c]);
            v = (x > 0.0f) ? f3b[c] : zero;
        } else if (c < C26_CONV_FLAT + C26_GRID_OFF) {
            v = ob[c - C26_CONV_FLAT];
        } else {
            v = ob[C26_GRID_END + (c - C26_CONV_FLAT - C26_GRID_OFF)];
        }
        dst[c] = v;
    }
}

// Fused slice + ReLU backward on f3 -> eliminates relu_bwd_inplace(f3_grad, f3)!
__global__ void c26_slice_conv_grad_relu(
        precision_t* __restrict__ f3_grad,
        const precision_t* __restrict__ concat_grad,
        const precision_t* __restrict__ f3, int B) {
    int b = blockIdx.x;
    precision_t* dst = f3_grad + (int64_t)b * C26_CONV_FLAT;
    const precision_t* src = concat_grad + (int64_t)b * C26_CONCAT;
    const precision_t* f3b = f3 + (int64_t)b * C26_CONV_FLAT;
    const precision_t zero = from_float(0.0f);
    for (int c = threadIdx.x; c < C26_CONV_FLAT; c += 256) {
        dst[c] = (to_float(f3b[c]) > 0.0f) ? src[c] : zero;
    }
}

__global__ void c26_relu_inplace(precision_t* __restrict__ data, int64_t total) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        float v = to_float(data[idx]);
        if (v < 0.0f) {
            data[idx] = from_float(0.0f);
        }
    }
}

__global__ void c26_add_relu_inplace(
        precision_t* __restrict__ dst, const precision_t* __restrict__ resid, int64_t total) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        float v = to_float(dst[idx]) + to_float(resid[idx]);
        dst[idx] = from_float(v > 0.0f ? v : 0.0f);
    }
}

__global__ void c26_relu_bwd_inplace(
        precision_t* __restrict__ grad, const precision_t* __restrict__ out, int64_t total) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        if (to_float(out[idx]) <= 0.0f) {
            grad[idx] = from_float(0.0f);
        }
    }
}

#ifndef PRECISION_FLOAT
__global__ void c26_relu_inplace_vec8(uint4* __restrict__ data, int64_t total_v8) {
    const __nv_bfloat16 z = from_float(0.0f);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total_v8; idx += (int64_t)blockDim.x * gridDim.x) {
        uint4 v = data[idx];
        __nv_bfloat16* p = (__nv_bfloat16*)&v;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (to_float(p[i]) < 0.0f) p[i] = z;
        }
        data[idx] = v;
    }
}

__global__ void c26_add_relu_inplace_vec8(
        uint4* __restrict__ dst, const uint4* __restrict__ resid, int64_t total_v8) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total_v8; idx += (int64_t)blockDim.x * gridDim.x) {
        uint4 a = dst[idx];
        uint4 b = resid[idx];
        __nv_bfloat16* pa = (__nv_bfloat16*)&a;
        const __nv_bfloat16* pb = (const __nv_bfloat16*)&b;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float s = to_float(pa[i]) + to_float(pb[i]);
            pa[i] = from_float(s > 0.0f ? s : 0.0f);
        }
        dst[idx] = a;
    }
}

__global__ void c26_relu_bwd_inplace_vec8(
        uint4* __restrict__ grad, const uint4* __restrict__ out, int64_t total_v8) {
    const __nv_bfloat16 z = from_float(0.0f);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total_v8; idx += (int64_t)blockDim.x * gridDim.x) {
        uint4 g = grad[idx];
        uint4 o = out[idx];
        __nv_bfloat16* pg = (__nv_bfloat16*)&g;
        const __nv_bfloat16* po = (const __nv_bfloat16*)&o;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (to_float(po[i]) <= 0.0f) pg[i] = z;
        }
        grad[idx] = g;
    }
}
#endif

static inline void c26_launch_relu_inplace(precision_t* data, int64_t total, cudaStream_t stream) {
#ifndef PRECISION_FLOAT
    if ((total & 7) == 0) {
        int64_t v8 = total >> 3;
        c26_relu_inplace_vec8<<<c26_grid(v8), BLOCK_SIZE, 0, stream>>>((uint4*)data, v8);
        return;
    }
#endif
    c26_relu_inplace<<<c26_grid(total), BLOCK_SIZE, 0, stream>>>(data, total);
}

static inline void c26_launch_add_relu_inplace(
        precision_t* dst, const precision_t* resid, int64_t total, cudaStream_t stream) {
#ifndef PRECISION_FLOAT
    if ((total & 7) == 0) {
        int64_t v8 = total >> 3;
        c26_add_relu_inplace_vec8<<<c26_grid(v8), BLOCK_SIZE, 0, stream>>>(
            (uint4*)dst, (const uint4*)resid, v8);
        return;
    }
#endif
    c26_add_relu_inplace<<<c26_grid(total), BLOCK_SIZE, 0, stream>>>(dst, resid, total);
}

static inline void c26_launch_relu_bwd_inplace(
        precision_t* grad, const precision_t* out, int64_t total, cudaStream_t stream) {
#ifndef PRECISION_FLOAT
    if ((total & 7) == 0) {
        int64_t v8 = total >> 3;
        c26_relu_bwd_inplace_vec8<<<c26_grid(v8), BLOCK_SIZE, 0, stream>>>(
            (uint4*)grad, (const uint4*)out, v8);
        return;
    }
#endif
    c26_relu_bwd_inplace<<<c26_grid(total), BLOCK_SIZE, 0, stream>>>(grad, out, total);
}

// --- Upsample / Downsample + Rollout Mega-Kernel + Warp Pointer ---

template<int FH, int FW, int CW, int C, int RELU_SKIP = 0>
__global__ void c26_upsample2x_skip_relu_smem(
        precision_t* __restrict__ out_fine,
        const precision_t* __restrict__ src_coarse, int src_row_stride,
        const precision_t* __restrict__ skip_fine) {
    __shared__ precision_t s_coarse[CW * C];
    int b = blockIdx.x;
    int cr = blockIdx.y;
    int tid = threadIdx.x;

    const precision_t* sc = src_coarse + (int64_t)b * src_row_stride + cr * CW * C;
    for (int i = tid; i < CW * C; i += 256) {
        s_coarse[i] = sc[i];
    }
    __syncthreads();

    int r0 = cr * 2;
    int r_end = (r0 + 2 <= FH) ? (r0 + 2) : FH;
    constexpr int ROW_ELEMS = FW * C;
    for (int r = r0; r < r_end; r++) {
        int64_t base = ((int64_t)b * FH + r) * ROW_ELEMS;
        for (int i = tid; i < ROW_ELEMS; i += 256) {
            int ch = i & (C - 1);
            int c_col = i / C;
            float s_val = to_float(s_coarse[(c_col >> 1) * C + ch]);
            float sk_val = to_float(skip_fine[base + i]);
            if constexpr (RELU_SKIP) {
                if (sk_val < 0.0f) sk_val = 0.0f;
            }
            float v = s_val + sk_val;
            out_fine[base + i] = from_float(v > 0.0f ? v : 0.0f);
        }
    }
}

template<int FH, int FW, int CW, int C, int RELU_SKIP = 0>
static inline void c26_launch_upsample2x_skip_relu(
        precision_t* out_fine, const precision_t* src_coarse, int src_row_stride,
        const precision_t* skip_fine, int B, cudaStream_t stream) {
    constexpr int CH_H = (FH + 1) / 2;
    c26_upsample2x_skip_relu_smem<FH, FW, CW, C, RELU_SKIP>
        <<<dim3(B, CH_H), 256, 0, stream>>>(out_fine, src_coarse, src_row_stride, skip_fine);
}

template<int FH, int FW, int CH_H, int CW, int C>
__global__ void c26_downsample2x_sum_fast(
        precision_t* __restrict__ dst_coarse, int dst_row_stride,
        const precision_t* __restrict__ grad_fine) {
    int b = blockIdx.x;
    int oh = blockIdx.y;
    int tid = threadIdx.x;
    int r0 = oh * 2;
    const precision_t* gf0 = grad_fine + ((int64_t)b * FH + r0) * FW * C;
    const precision_t* gf1 = (r0 + 1 < FH) ? (gf0 + FW * C) : NULL;
    precision_t* dst = dst_coarse + (int64_t)b * dst_row_stride + oh * CW * C;
    constexpr int TOTAL = CW * C;
    for (int i = tid; i < TOTAL; i += 256) {
        int ch = i & (C - 1);
        int ow = i / C;
        int c0 = ow * 2;
        float val = to_float(gf0[c0 * C + ch]);
        if (gf1) val += to_float(gf1[c0 * C + ch]);
        if (c0 + 1 < FW) {
            val += to_float(gf0[(c0 + 1) * C + ch]);
            if (gf1) val += to_float(gf1[(c0 + 1) * C + ch]);
        }
        dst[i] = from_float(val);
    }
}

template<int FH, int FW, int CH_H, int CW, int C>
static inline void c26_launch_downsample2x_sum(
        precision_t* dst_coarse, int dst_row_stride,
        const precision_t* grad_fine, int B, cudaStream_t stream) {
    c26_downsample2x_sum_fast<FH, FW, CH_H, CW, C>
        <<<dim3(B, CH_H), 256, 0, stream>>>(dst_coarse, dst_row_stride, grad_fine);
}

#ifdef CLASH26_V6
// ROLLOUT MEGA-KERNEL: fuses upsample2x_skip_relu(h2_16, f1) + dec1_dw3x3(h1_pre->h1)
// + 4-slot pointer dot products into ONE SINGLE KERNEL!
// h1_pre and h1 NEVER touch HBM during rollout (-58 GB/epoch, 3 fine-level kernels -> 1!).
// Bit-exact match to unfused path via precision_t staging in s_h1pre and hv rounding.
__global__ void c26_dec_fine_fused_rollout(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ seed,
        const precision_t* __restrict__ h2_16,
        const precision_t* __restrict__ f1,
        const precision_t* __restrict__ dec1_dw_w) {
    __shared__ __align__(16) precision_t s_h1pre[10 * C26_W1 * C26_C1]; // 11.5 KB BF16
    __shared__ float sk[C26_DEC_SLOTS][C26_C1];                         // 512 B
    __shared__ precision_t s_out[C26_DEC_SLOTS][144];                   // 1.15 KB

    int b = blockIdx.x;
    int ty = blockIdx.y; // 0..3 -> 8 rows x 18 cols = 144 tiles
    int tid = threadIdx.x;
    const precision_t* sb = seed + (int64_t)b * C26_SEED_OUT;
    precision_t* ob = out + (int64_t)b * C26_DEC_OUT;

    if (ty == 0) {
        if (tid < C26_CARD_N) {
            ob[tid] = sb[C26_CONV_FLAT + C26_DEC_KEYS + tid];
        } else if (tid == C26_CARD_N) {
            ob[C26_DEC_OUT - 1] = sb[C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N];
        }
    }
    if (tid < C26_DEC_KEYS) {
        sk[tid >> 5][tid & 31] = to_float(sb[C26_CONV_FLAT + tid]) * C26_KEY_SCALE;
    }

    int oh0 = ty * 8;
    int ih_start = (oh0 > 0) ? (oh0 - 1) : 0;
    int ih_end = oh0 + 8;
    if (ih_end >= C26_H1) ih_end = C26_H1 - 1;
    int n_in_rows = ih_end - ih_start + 1;

    // Build h1_pre = ReLU(Upsample2x(h2_16) + f1) straight into SMEM!
    const precision_t* h2b = h2_16 + (int64_t)b * C26_SP2 * C26_C1;
    const precision_t* f1b = f1 + ((int64_t)b * C26_H1 + ih_start) * C26_W1 * C26_C1;
    int load_elems = n_in_rows * C26_W1 * C26_C1;
    for (int i = tid; i < load_elems; i += 256) {
        int c = i & 31;
        int sp_l = i >> 5;
        int lih = sp_l / C26_W1;
        int iw = sp_l - lih * C26_W1;
        int ih = ih_start + lih;
        float s_val = to_float(h2b[((ih >> 1) * C26_W2 + (iw >> 1)) * C26_C1 + c]);
        float v = s_val + to_float(f1b[i]);
        s_h1pre[i] = from_float(v > 0.0f ? v : 0.0f);
    }
    __syncthreads();

    int group = tid >> 5; // 0..7 (8 warps)
    int lane = tid & 31;  // 0..31 (exact C26_C1!)
    const precision_t* wc = dec1_dw_w + lane * 9;
    float wk0 = to_float(wc[0]), wk1 = to_float(wc[1]), wk2 = to_float(wc[2]);
    float wk3 = to_float(wc[3]), wk4 = to_float(wc[4]), wk5 = to_float(wc[5]);
    float wk6 = to_float(wc[6]), wk7 = to_float(wc[7]), wk8 = to_float(wc[8]);

    for (int lsp = group; lsp < 144; lsp += 8) {
        int loh = lsp / C26_W1;
        int ow = lsp - loh * C26_W1;
        int oh = oh0 + loh;
        float sum = 0.0f;
        int ih0_r = oh - 1;
        int iw0_c = ow - 1;
        if (ih0_r >= 0) {
            const precision_t* sr = s_h1pre + (ih0_r - ih_start) * (C26_W1 * C26_C1) + lane;
            if (iw0_c >= 0)          sum += to_float(sr[iw0_c * C26_C1]) * wk0;
            sum += to_float(sr[ow * C26_C1]) * wk1;
            if (ow + 1 < C26_W1)     sum += to_float(sr[(ow + 1) * C26_C1]) * wk2;
        }
        float center = 0.0f;
        {
            const precision_t* sr = s_h1pre + (oh - ih_start) * (C26_W1 * C26_C1) + lane;
            if (iw0_c >= 0)          sum += to_float(sr[iw0_c * C26_C1]) * wk3;
            center = to_float(sr[ow * C26_C1]);
            sum += center * wk4;
            if (ow + 1 < C26_W1)     sum += to_float(sr[(ow + 1) * C26_C1]) * wk5;
        }
        int ih2_r = oh + 1;
        if (ih2_r < C26_H1) {
            const precision_t* sr = s_h1pre + (ih2_r - ih_start) * (C26_W1 * C26_C1) + lane;
            if (iw0_c >= 0)          sum += to_float(sr[iw0_c * C26_C1]) * wk6;
            sum += to_float(sr[ow * C26_C1]) * wk7;
            if (ow + 1 < C26_W1)     sum += to_float(sr[(ow + 1) * C26_C1]) * wk8;
        }
        sum += center;
        if (sum < 0.0f) sum = 0.0f;
        float hv = to_float(from_float(sum)); // exact precision_t parity with unfused path!

        #pragma unroll
        for (int s = 0; s < C26_DEC_SLOTS; s++) {
            float v = hv * sk[s][lane];
            v += __shfl_xor_sync(0xffffffff, v, 16);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (lane == 0) {
                s_out[s][lsp] = from_float(v);
            }
        }
    }
    __syncthreads();

    if (tid < 144) {
        int sp_base = ty * 144;
        #pragma unroll
        for (int s = 0; s < C26_DEC_SLOTS; s++) {
            ob[C26_CARD_N + s * C26_SP1 + sp_base + tid] = s_out[s][tid];
        }
    }
}
#endif

// Warp-cooperative pointer forward (used in Train and v4.6 Rollout).
__global__ void c26_dec_pointer_fwd(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ seed,
        const precision_t* __restrict__ h1,
        const float* __restrict__ mb_actions, int B) {
    __shared__ float sk[C26_DEC_SLOTS][C26_C1];
    __shared__ precision_t s_out[C26_DEC_SLOTS][144];
    int b = blockIdx.x;
    int blk_q = blockIdx.y;
    int tid = threadIdx.x;
    const precision_t* sb = seed + (int64_t)b * C26_SEED_OUT;
    precision_t* ob = out + (int64_t)b * C26_DEC_OUT;

    if (blk_q == 0) {
        if (tid < C26_CARD_N) {
            ob[tid] = sb[C26_CONV_FLAT + C26_DEC_KEYS + tid];
        } else if (tid == C26_CARD_N) {
            ob[C26_DEC_OUT - 1] = sb[C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N];
        }
    }

    int s0 = 0, s1 = C26_DEC_SLOTS;
    if (mb_actions) {
        int card_act = (int)mb_actions[(int64_t)b * 2];
        if (card_act <= 0 || card_act > C26_DEC_SLOTS) {
            return;
        }
        s0 = card_act - 1;
        s1 = card_act;
    }

    if (tid < C26_DEC_KEYS) {
        sk[tid / C26_C1][tid & (C26_C1 - 1)] = to_float(sb[C26_CONV_FLAT + tid]) * C26_KEY_SCALE;
    }
    __syncthreads();

    int sp_base = blk_q * 144;
    int group = tid / C26_C1;
    int lane = tid & (C26_C1 - 1);
    constexpr int NUM_GROUPS = 256 / C26_C1;
    const precision_t* h1_b = h1 + ((int64_t)b * C26_SP1 + sp_base) * C26_C1;

    for (int lsp = group; lsp < 144; lsp += NUM_GROUPS) {
        float hv = to_float(h1_b[lsp * C26_C1 + lane]);
        for (int s = s0; s < s1; s++) {
            float v = hv * sk[s][lane];
            if constexpr (C26_C1 == 32) v += __shfl_xor_sync(0xffffffff, v, 16);
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (lane == 0) {
                s_out[s][lsp] = from_float(v);
            }
        }
    }
    __syncthreads();

    if (tid < 144) {
        for (int s = s0; s < s1; s++) {
            ob[C26_CARD_N + s * C26_SP1 + sp_base + tid] = s_out[s][tid];
        }
    }
}

// Fused pointer backward + h1 ReLU mask -> eliminates relu_bwd_inplace(h1_grad, h1) (-29 GB/epoch)!
__global__ void c26_dec_pointer_bwd_h1_relu(
        precision_t* __restrict__ grad_h1,
        const float* __restrict__ grad_logits,
        const precision_t* __restrict__ seed,
        const precision_t* __restrict__ h1,
        const float* __restrict__ mb_actions, int B) {
    int b = blockIdx.x;
    int blk_q = blockIdx.y;
    int tid = threadIdx.x;
    int sp_base = blk_q * 144;
    precision_t* dst = grad_h1 + ((int64_t)b * C26_SP1 + sp_base) * C26_C1;
    constexpr int ELEMS = 144 * C26_C1;

    int card_act = (int)mb_actions[(int64_t)b * 2];
    if (card_act <= 0 || card_act > C26_DEC_SLOTS) {
#ifndef PRECISION_FLOAT
        uint4 z = {0, 0, 0, 0};
        uint4* dv = (uint4*)dst;
        for (int i = tid; i < (ELEMS >> 3); i += 256) dv[i] = z;
#else
        for (int i = tid; i < ELEMS; i += 256) dst[i] = 0.0f;
#endif
        return;
    }

    int s = card_act - 1;
    int k = tid & (C26_C1 - 1);
    int sp_off = tid / C26_C1;
    constexpr int SP_STEP = 256 / C26_C1;
    float kv = to_float(seed[(int64_t)b * C26_SEED_OUT + C26_CONV_FLAT + s * C26_C1 + k]) * C26_KEY_SCALE;
    const float* gl = grad_logits + (int64_t)b * C26_MASK_SIZE + C26_CARD_N + sp_base;
    const precision_t* h1_b = h1 + ((int64_t)b * C26_SP1 + sp_base) * C26_C1;
    const precision_t zero = from_float(0.0f);
    for (int lsp = sp_off; lsp < 144; lsp += SP_STEP) {
        int off = lsp * C26_C1 + k;
        dst[off] = (to_float(h1_b[off]) > 0.0f) ? from_float(gl[lsp] * kv) : zero;
    }
}

__global__ void c26_dec_grad_seed_tail(
        precision_t* __restrict__ grad_seed,
        const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value, int B) {
    int64_t total = (int64_t)B * (C26_CARD_N + 1);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / (C26_CARD_N + 1));
        int j = (int)(idx % (C26_CARD_N + 1));
        precision_t* dst = grad_seed + (int64_t)b * C26_SEED_OUT + C26_CONV_FLAT + C26_DEC_KEYS;
        if (j < C26_CARD_N) {
            dst[j] = from_float(grad_logits[(int64_t)b * C26_MASK_SIZE + j]);
        } else {
            dst[C26_CARD_N] = from_float(grad_value[b]);
        }
    }
}

__global__ void c26_dec_grad_slot_keys(
        precision_t* __restrict__ grad_seed,
        const float* __restrict__ grad_logits,
        const precision_t* __restrict__ h1,
        const float* __restrict__ mb_actions, int B) {
    constexpr int NUM_GROUPS = 256 / C26_C1;
    __shared__ float s_part[NUM_GROUPS][C26_C1];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    precision_t* dst = grad_seed + (int64_t)b * C26_SEED_OUT + C26_CONV_FLAT;
    if (tid < C26_DEC_KEYS) {
        dst[tid] = from_float(0.0f);
    }
    int card_act = (int)mb_actions[(int64_t)b * 2];
    if (card_act <= 0 || card_act > C26_DEC_SLOTS) {
        return;
    }
    int s = card_act - 1;
    int g = tid / C26_C1;
    int k = tid & (C26_C1 - 1);
    const float* gl = grad_logits + (int64_t)b * C26_MASK_SIZE + C26_CARD_N;
    const precision_t* hb = h1 + (int64_t)b * C26_SP1 * C26_C1 + k;
    float sum = 0.0f;
    for (int sp = g; sp < C26_SP1; sp += NUM_GROUPS) {
        sum += gl[sp] * to_float(hb[sp * C26_C1]);
    }
    s_part[g][k] = sum;
    __syncthreads();
    if (tid < C26_C1) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < NUM_GROUPS; i++) {
            acc += s_part[i][tid];
        }
        dst[s * C26_C1 + tid] = from_float(acc * C26_KEY_SCALE);
    }
}

// --- Encoder & Decoder Structs ---

struct Clash26EncoderWeights {
    Prec c1_pw_w, c1_dw_w, c2_dw_w, c2_pw_w, c3_dw_w, c3_pw_w, proj_w;
#ifdef CLASH26_V6
    Prec ent_w1, ent_w2;
#endif
    int obs_size, hidden;
};

struct Clash26EncoderActivations {
    void* dec_act;   // Clash26DecoderActivations*: its h1(_pre)_grad / u2_grad are the skip grads
    Prec stem_in, f0, f0_grad, f1, f1_grad;
#ifdef CLASH26_V6
    Prec ent_in, ent_h, ent_h_grad, ent_emb, ent_emb_grad, priv_obs;
#endif
    Prec f2_dw, f2_dw_grad, f2, f2_grad;
    Prec f3_dw, f3_dw_grad, f3, f3_grad;
    Prec concat, out;
    Float dw_part;   // 3 disjoint slices (c3, c2, c1) for concurrent async DW3x3 wgrad!
    Prec c1_pw_wgrad, c1_dw_wgrad, c2_dw_wgrad, c2_pw_wgrad, c3_dw_wgrad, c3_pw_wgrad, proj_wgrad;
#ifdef CLASH26_V6
    Prec ent_w1_wgrad, ent_w2_wgrad;
#endif
};

struct Clash26DecoderWeights {
    DecoderWeights base; // MUST be first: pufferl.cu reads ((DecoderWeights*)w->decoder)->continuous
    Prec seed_w, dec2_dw_w, dec2_pw_w, dec_proj_w;
#ifdef CLASH26_V6
    Prec dec1_dw_w, priv_w1, priv_w2;
#endif
};

struct Clash26DecoderActivations {
    Clash26EncoderActivations* enc_act; // per-buffer/train skip pointer
    const float* mb_actions;            // train minibatch actions (B_TT, 2); NULL in rollout
    Prec saved_h, seed, grad_seed, grad_h;
    Prec u2, u2_grad, u2_dw, u2_dw_grad, h2, h2_grad;
    Prec h2_16, h2_16_grad, h1, h1_grad, out;
#ifdef CLASH26_V6
    Prec h1_pre, h1_pre_grad;
    Prec priv_in, priv_in_grad, priv_h, priv_h_grad, priv_val, priv_vgrad;
#endif
    Float dw_part;   // 2 disjoint slices (dec1, dec2) for concurrent async DW3x3 wgrad!
    Prec seed_wgrad, dec2_dw_wgrad, dec2_pw_wgrad, dec_proj_wgrad;
#ifdef CLASH26_V6
    Prec dec1_dw_wgrad, priv_w1_wgrad, priv_w2_wgrad;
#endif
};

void clash26_link_skip(void* enc_act, void* dec_act) {
    ((Clash26DecoderActivations*)dec_act)->enc_act = (Clash26EncoderActivations*)enc_act;
    ((Clash26EncoderActivations*)enc_act)->dec_act = dec_act;
}

void clash26_set_train_actions(void* dec_act, const float* mb_actions) {
    ((Clash26DecoderActivations*)dec_act)->mb_actions = mb_actions;
}

static Prec clash26_encoder_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    int B = (int)input.shape[0];
    int r1 = B * C26_SP1;
    int r2 = B * C26_SP2;
    int r3 = B * C26_SP3;

    // Stage 1: 32x18 (1x1 tile), C26_C1 channels (16 in v4.6, 32 + 2L entity scatter in v6)
    c26_obs_to_stem_nhwc<<<dim3(B, 18), 256, 0, stream>>>(
        input.data, a->stem_in.data, B, ew->obs_size);
#ifdef CLASH26_V6
    {
        c26_build_ent_and_priv<<<B, 256, 0, stream>>>(
            input.data, a->ent_in.data, a->priv_obs.data, B, ew->obs_size);
        int re = B * C26_ENT_N;
        Prec ei = {.data = a->ent_in.data,  .shape = {re, C26_ENT_IN}};
        Prec eh = {.data = a->ent_h.data,   .shape = {re, C26_ENT_HID}};
        Prec ee = {.data = a->ent_emb.data, .shape = {re, C26_ENT_SC_CH}};
        puf_mm(&ei, &ew->ent_w1, &eh, stream);
        c26_launch_relu_inplace(a->ent_h.data, (int64_t)re * C26_ENT_HID, stream);
        puf_mm(&eh, &ew->ent_w2, &ee, stream);
        c26_launch_relu_inplace(a->ent_emb.data, (int64_t)re * C26_ENT_SC_CH, stream);
        c26_entity_scatter_fwd<<<((int64_t)B * C26_ENT_SC_CH + 255) / 256, 256, 0, stream>>>(
            a->ent_in.data, a->ent_emb.data, a->stem_in.data, B);
    }
#endif
    // f0 holds raw pre-ReLU; c1_dw fuses RELU_SRC=1 inside SMEM load (eliminates relu_inplace(f0)!)
    Prec st = {.data = a->stem_in.data, .shape = {r1, C26_STEM_IC}};
    Prec f0 = {.data = a->f0.data, .shape = {r1, C26_C1}};
    puf_mm(&st, &ew->c1_pw_w, &f0, stream);
    c26_launch_dw3x3_fwd<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1, 1>(
        a->f0.data, ew->c1_dw_w.data, a->f1.data, B, stream);

    // Stage 2: 32x18 -> 16x9 (stride 2); f2 holds raw pre-ReLU (fused in c3_dw & u2 skip!)
    c26_launch_dw3x3_fwd<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, 0, 0, 0>(
        a->f1.data, ew->c2_dw_w.data, a->f2_dw.data, B, stream);
    Prec f2_dw = {.data = a->f2_dw.data, .shape = {r2, C26_C1}};
    Prec f2 = {.data = a->f2.data, .shape = {r2, C26_CH}};
    puf_mm(&f2_dw, &ew->c2_pw_w, &f2, stream);

    // Stage 3: 16x9 -> 8x5 (stride 2); c3_dw fuses RELU_SRC=1 on f2; f3 raw pre-ReLU (fused in concat!)
    c26_launch_dw3x3_fwd<C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, 0, 0, 1>(
        a->f2.data, ew->c3_dw_w.data, a->f3_dw.data, B, stream);
    Prec f3_dw = {.data = a->f3_dw.data, .shape = {r3, C26_CH}};
    Prec f3 = {.data = a->f3.data, .shape = {r3, C26_CH}};
    puf_mm(&f3_dw, &ew->c3_pw_w, &f3, stream);

    // Fuse [ReLU(f3), prefix(222), entities(497)] -> Linear(H, C26_CONCAT) + ReLU
    c26_concat_obs_kernel<<<B, 256, 0, stream>>>(
        a->concat.data, a->f3.data, input.data, B, ew->obs_size);
    puf_mm(&a->concat, &ew->proj_w, &a->out, stream);
    c26_launch_relu_inplace(a->out.data, (int64_t)B * ew->hidden, stream);
    return a->out;
}

static void clash26_encoder_backward(
        void* w, void* activations, Prec grad, cudaStream_t stream) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    Clash26DecoderActivations* da = (Clash26DecoderActivations*)a->dec_act;
    int B = (int)grad.shape[0];
    int H = ew->hidden;
    int r1 = B * C26_SP1;
    int r2 = B * C26_SP2;
    int r3 = B * C26_SP3;

    c26_launch_relu_bwd_inplace(grad.data, a->out.data, (int64_t)B * H, stream);
    // NOTE: grad_concat aliases a->concat, so proj_wgrad MUST stay synchronous on main stream!
    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);
    Prec grad_concat = {.data = a->concat.data, .shape = {B, C26_CONCAT}};
    puf_mm_nn(&grad, &ew->proj_w, &grad_concat, stream);
    // Fused slice + ReLU mask on f3!
    c26_slice_conv_grad_relu<<<B, 256, 0, stream>>>(
        a->f3_grad.data, grad_concat.data, a->f3.data, B);

    // Stage 3 backward: async PW3 dW + async DW3 bwd_w (RELU_SRC=1) + fused MASK_RELU bwd_in on f2!
    Prec f3g = {.data = a->f3_grad.data, .shape = {r3, C26_CH}};
    Prec f3_dw = {.data = a->f3_dw.data, .shape = {r3, C26_CH}};
    Prec f3_dwg = {.data = a->f3_dw_grad.data, .shape = {r3, C26_CH}};
    puf_mm_tn_async_after(&f3g, &f3_dw, &a->c3_pw_wgrad, stream);
    puf_mm_nn(&f3g, &ew->c3_pw_w, &f3_dwg, stream);
    c26_launch_dw3x3_bwd_w_async<C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, 1>(
        a->f3_dw_grad.data, a->f2.data, a->dw_part.data + 0 * C26_DW_PART_STRIDE,
        a->c3_dw_wgrad.data, B, stream);
    c26_launch_dw3x3_bwd_in<C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, 0, 1>(
        a->f3_dw_grad.data, ew->c3_dw_w.data, da->u2_grad.data, a->f2.data,
        a->f2_grad.data, B, stream);

    // Stage 2 backward: async PW2 dW + async DW2 bwd_w + fused MASK_RELU bwd_in on f1!
    Prec f2g = {.data = a->f2_grad.data, .shape = {r2, C26_CH}};
    Prec f2_dw = {.data = a->f2_dw.data, .shape = {r2, C26_C1}};
    Prec f2_dwg = {.data = a->f2_dw_grad.data, .shape = {r2, C26_C1}};
    puf_mm_tn_async_after(&f2g, &f2_dw, &a->c2_pw_wgrad, stream);
    puf_mm_nn(&f2g, &ew->c2_pw_w, &f2_dwg, stream);
    c26_launch_dw3x3_bwd_w_async<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, 0>(
        a->f2_dw_grad.data, a->f1.data, a->dw_part.data + 1 * C26_DW_PART_STRIDE,
        a->c2_dw_wgrad.data, B, stream);
    c26_launch_dw3x3_bwd_in<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, 0, 1>(
        a->f2_dw_grad.data, ew->c2_dw_w.data,
#ifdef CLASH26_V6
        da->h1_pre_grad.data,
#else
        da->h1_grad.data,
#endif
        a->f1.data, a->f1_grad.data, B, stream);

    // Stage 1 backward: async DW1 bwd_w (RELU_SRC=1) + SELF_RESID & MASK_RELU bwd_in on f0!
    c26_launch_dw3x3_bwd_w_async<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1>(
        a->f1_grad.data, a->f0.data, a->dw_part.data + 2 * C26_DW_PART_STRIDE,
        a->c1_dw_wgrad.data, B, stream);
    c26_launch_dw3x3_bwd_in<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1>(
        a->f1_grad.data, ew->c1_dw_w.data, NULL, a->f0.data,
        a->f0_grad.data, B, stream);
    Prec f0g = {.data = a->f0_grad.data, .shape = {r1, C26_C1}};
    Prec st = {.data = a->stem_in.data, .shape = {r1, C26_STEM_IC}};
    puf_mm_tn_async_after(&f0g, &st, &a->c1_pw_wgrad, stream);
#ifdef CLASH26_V6
    {
        int re = B * C26_ENT_N;
        c26_entity_scatter_bwd_fused<<<((int64_t)re + 15) / 16, 256, 0, stream>>>(
            a->ent_in.data, a->ent_emb.data, a->f0_grad.data, ew->c1_pw_w.data,
            a->ent_emb_grad.data, B);
        Prec eeg = {.data = a->ent_emb_grad.data, .shape = {re, C26_ENT_SC_CH}};
        Prec eh  = {.data = a->ent_h.data,        .shape = {re, C26_ENT_HID}};
        Prec ehg = {.data = a->ent_h_grad.data,   .shape = {re, C26_ENT_HID}};
        Prec ei  = {.data = a->ent_in.data,       .shape = {re, C26_ENT_IN}};
        puf_mm_tn_async_after(&eeg, &eh, &a->ent_w2_wgrad, stream);
        puf_mm_nn(&eeg, &ew->ent_w2, &ehg, stream);
        c26_launch_relu_bwd_inplace(a->ent_h_grad.data, a->ent_h.data, (int64_t)re * C26_ENT_HID, stream);
        puf_mm_tn_async_after(&ehg, &ei, &a->ent_w1_wgrad, stream);
    }
#endif
    puf_dw_join(stream);
}

static void clash26_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    puf_kaiming_init(&ew->c1_pw_w, 1.4142135f, (*seed)++, stream);
    puf_kaiming_init(&ew->c1_dw_w, 0.5f,       (*seed)++, stream);
    puf_kaiming_init(&ew->c2_dw_w, 1.0f,       (*seed)++, stream);
    puf_kaiming_init(&ew->c2_pw_w, 1.4142135f, (*seed)++, stream);
    puf_kaiming_init(&ew->c3_dw_w, 1.0f,       (*seed)++, stream);
    puf_kaiming_init(&ew->c3_pw_w, 1.4142135f, (*seed)++, stream);
    puf_kaiming_init(&ew->proj_w,  1.4142135f, (*seed)++, stream);
#ifdef CLASH26_V6
    puf_kaiming_init(&ew->ent_w1,  1.4142135f, (*seed)++, stream);
    puf_kaiming_init(&ew->ent_w2,  1.4142135f, (*seed)++, stream);
#endif
}

static void clash26_encoder_reg_params(void* w, Allocator* alloc) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    ew->c1_pw_w = {.shape = {C26_C1, C26_STEM_IC}};
    ew->c1_dw_w = {.shape = {C26_C1, 9}};
    ew->c2_dw_w = {.shape = {C26_C1, 9}};
    ew->c2_pw_w = {.shape = {C26_CH, C26_C1}};
    ew->c3_dw_w = {.shape = {C26_CH, 9}};
    ew->c3_pw_w = {.shape = {C26_CH, C26_CH}};
    ew->proj_w  = {.shape = {ew->hidden, C26_CONCAT}};
    alloc_register(alloc, &ew->c1_pw_w);
    alloc_register(alloc, &ew->c1_dw_w);
    alloc_register(alloc, &ew->c2_dw_w);
    alloc_register(alloc, &ew->c2_pw_w);
    alloc_register(alloc, &ew->c3_dw_w);
    alloc_register(alloc, &ew->c3_pw_w);
    alloc_register(alloc, &ew->proj_w);
#ifdef CLASH26_V6
    ew->ent_w1 = {.shape = {C26_ENT_HID, C26_ENT_IN}};
    ew->ent_w2 = {.shape = {C26_ENT_SC_CH, C26_ENT_HID}};
    alloc_register(alloc, &ew->ent_w1);
    alloc_register(alloc, &ew->ent_w2);
#endif
}

static void clash26_encoder_reg_train(
        void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    int64_t r1 = (int64_t)B_TT * C26_SP1;
    int64_t r2 = (int64_t)B_TT * C26_SP2;
    int64_t r3 = (int64_t)B_TT * C26_SP3;
    a->stem_in      = {.shape = {r1, C26_STEM_IC}};
#ifdef CLASH26_V6
    int64_t re = (int64_t)B_TT * C26_ENT_N;
    a->ent_in       = {.shape = {re, C26_ENT_IN}};
    a->ent_h        = {.shape = {re, C26_ENT_HID}};
    a->ent_h_grad   = {.shape = {re, C26_ENT_HID}};
    a->ent_emb      = {.shape = {re, C26_ENT_SC_CH}};
    a->ent_emb_grad = {.shape = {re, C26_ENT_SC_CH}};
    a->priv_obs     = {.shape = {B_TT, C26_PRIV_DIM}};
#endif
    a->f0           = {.shape = {r1, C26_C1}};
    a->f0_grad      = {.shape = {r1, C26_C1}};
    a->f1           = {.shape = {r1, C26_C1}};
    a->f1_grad      = {.shape = {r1, C26_C1}};
    a->f2_dw        = {.shape = {r2, C26_C1}};
    a->f2_dw_grad   = {.shape = {r2, C26_C1}};
    a->f2           = {.shape = {r2, C26_CH}};
    a->f2_grad      = {.shape = {r2, C26_CH}};
    a->f3_dw        = {.shape = {r3, C26_CH}};
    a->f3_dw_grad   = {.shape = {r3, C26_CH}};
    a->f3           = {.shape = {r3, C26_CH}};
    a->f3_grad      = {.shape = {r3, C26_CH}};
    a->concat       = {.shape = {B_TT, C26_CONCAT}};
    a->out          = {.shape = {B_TT, ew->hidden}};
    a->dw_part      = {.shape = {3 * C26_DW_PART_STRIDE}};

    a->c1_pw_wgrad = {.shape = {C26_C1, C26_STEM_IC}};
    a->c1_dw_wgrad = {.shape = {C26_C1, 9}};
    a->c2_dw_wgrad = {.shape = {C26_C1, 9}};
    a->c2_pw_wgrad = {.shape = {C26_CH, C26_C1}};
    a->c3_dw_wgrad = {.shape = {C26_CH, 9}};
    a->c3_pw_wgrad = {.shape = {C26_CH, C26_CH}};
    a->proj_wgrad  = {.shape = {ew->hidden, C26_CONCAT}};
#ifdef CLASH26_V6
    a->ent_w1_wgrad = {.shape = {C26_ENT_HID, C26_ENT_IN}};
    a->ent_w2_wgrad = {.shape = {C26_ENT_SC_CH, C26_ENT_HID}};
#endif

    alloc_register(acts, &a->stem_in);
#ifdef CLASH26_V6
    alloc_register(acts, &a->ent_in);
    alloc_register(acts, &a->ent_h);
    alloc_register(acts, &a->ent_h_grad);
    alloc_register(acts, &a->ent_emb);
    alloc_register(acts, &a->ent_emb_grad);
    alloc_register(acts, &a->priv_obs);
#endif
    alloc_register(acts, &a->f0);       alloc_register(acts, &a->f0_grad);
    alloc_register(acts, &a->f1);       alloc_register(acts, &a->f1_grad);
    alloc_register(acts, &a->f2_dw);    alloc_register(acts, &a->f2_dw_grad);
    alloc_register(acts, &a->f2);       alloc_register(acts, &a->f2_grad);
    alloc_register(acts, &a->f3_dw);    alloc_register(acts, &a->f3_dw_grad);
    alloc_register(acts, &a->f3);       alloc_register(acts, &a->f3_grad);
    alloc_register(acts, &a->concat);   alloc_register(acts, &a->out);
    alloc_register(acts, &a->dw_part);

    // Same order as clash26_encoder_reg_params
    alloc_register(grads, &a->c1_pw_wgrad);
    alloc_register(grads, &a->c1_dw_wgrad);
    alloc_register(grads, &a->c2_dw_wgrad);
    alloc_register(grads, &a->c2_pw_wgrad);
    alloc_register(grads, &a->c3_dw_wgrad);
    alloc_register(grads, &a->c3_pw_wgrad);
    alloc_register(grads, &a->proj_wgrad);
#ifdef CLASH26_V6
    alloc_register(grads, &a->ent_w1_wgrad);
    alloc_register(grads, &a->ent_w2_wgrad);
#endif
}

static void clash26_encoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    int64_t r1 = (int64_t)B * C26_SP1;
    int64_t r2 = (int64_t)B * C26_SP2;
    int64_t r3 = (int64_t)B * C26_SP3;
    a->stem_in = {.shape = {r1, C26_STEM_IC}};
#ifdef CLASH26_V6
    int64_t re = (int64_t)B * C26_ENT_N;
    a->ent_in   = {.shape = {re, C26_ENT_IN}};
    a->ent_h    = {.shape = {re, C26_ENT_HID}};
    a->ent_emb  = {.shape = {re, C26_ENT_SC_CH}};
    a->priv_obs = {.shape = {B, C26_PRIV_DIM}};
#endif
    a->f0      = {.shape = {r1, C26_C1}};
    a->f1      = {.shape = {r1, C26_C1}};
    a->f2_dw   = {.shape = {r2, C26_C1}};
    a->f2      = {.shape = {r2, C26_CH}};
    a->f3_dw   = {.shape = {r3, C26_CH}};
    a->f3      = {.shape = {r3, C26_CH}};
    a->concat  = {.shape = {B, C26_CONCAT}};
    a->out     = {.shape = {B, ew->hidden}};
    alloc_register(alloc, &a->stem_in);
#ifdef CLASH26_V6
    alloc_register(alloc, &a->ent_in);
    alloc_register(alloc, &a->ent_h);
    alloc_register(alloc, &a->ent_emb);
    alloc_register(alloc, &a->priv_obs);
#endif
    alloc_register(alloc, &a->f0);    alloc_register(alloc, &a->f1);
    alloc_register(alloc, &a->f2_dw); alloc_register(alloc, &a->f2);
    alloc_register(alloc, &a->f3_dw); alloc_register(alloc, &a->f3);
    alloc_register(alloc, &a->concat); alloc_register(alloc, &a->out);
}

static void* clash26_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)calloc(1, sizeof(Clash26EncoderWeights));
    ew->obs_size = e->in_dim;
    ew->hidden = e->out_dim;
    return ew;
}

static void create_clash26_encoder(Encoder* enc) {
    *enc = Encoder{
        .forward = clash26_encoder_forward,
        .backward = clash26_encoder_backward,
        .init_weights = clash26_encoder_init_weights,
        .reg_params = clash26_encoder_reg_params,
        .reg_train = clash26_encoder_reg_train,
        .reg_rollout = clash26_encoder_reg_rollout,
        .create_weights = clash26_encoder_create_weights,
        .in_dim = enc->in_dim,
        .out_dim = enc->out_dim,
        .activation_size = sizeof(Clash26EncoderActivations),
    };
}

// --- Decoder callbacks ---

static Prec clash26_decoder_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int B = (int)input.shape[0];
    int r2 = B * C26_SP2;
    if (a->saved_h.data) {
        puf_copy(&a->saved_h, &input, stream);
    }
    puf_mm(&input, &dw->seed_w, &a->seed, stream);

    // 8x5 -> 16x9 (+ ReLU(f2) skip fused via RELU_SKIP=1!), CH channels, 3x3 refinement
    c26_launch_upsample2x_skip_relu<C26_H2, C26_W2, C26_W3, C26_CH, 1>(
        a->u2.data, a->seed.data, C26_SEED_OUT, a->enc_act->f2.data, B, stream);
    c26_launch_dw3x3_fwd<C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, 0, 0, 0>(
        a->u2.data, dw->dec2_dw_w.data, a->u2_dw.data, B, stream);
    Prec u2_dw = {.data = a->u2_dw.data, .shape = {r2, C26_CH}};
    Prec h2 = {.data = a->h2.data, .shape = {r2, C26_CH}};
    puf_mm(&u2_dw, &dw->dec2_pw_w, &h2, stream);
    c26_launch_add_relu_inplace(a->h2.data, a->u2.data, (int64_t)r2 * C26_CH, stream);
    Prec h2_16 = {.data = a->h2_16.data, .shape = {r2, C26_C1}};
    puf_mm(&h2, &dw->dec_proj_w, &h2_16, stream);

    // 16x9 -> 32x18 -> pointer logits!
#ifdef CLASH26_V6
    if (!a->saved_h.data && !a->mb_actions) {
        // Rollout Mega-Kernel: upsample2x + dec1_dw + 4-slot pointer (ZERO h1_pre/h1 HBM traffic!)
        c26_dec_fine_fused_rollout<<<dim3(B, 4), 256, 0, stream>>>(
            a->out.data, a->seed.data, a->h2_16.data, a->enc_act->f1.data, dw->dec1_dw_w.data);
    } else {
        c26_launch_upsample2x_skip_relu<C26_H1, C26_W1, C26_W2, C26_C1, 0>(
            a->h1_pre.data, a->h2_16.data, C26_SP2 * C26_C1, a->enc_act->f1.data, B, stream);
        c26_launch_dw3x3_fwd<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1, 0>(
            a->h1_pre.data, dw->dec1_dw_w.data, a->h1.data, B, stream);
        c26_dec_pointer_fwd<<<dim3(B, 4), 256, 0, stream>>>(
            a->out.data, a->seed.data, a->h1.data, a->mb_actions, B);
    }
    {
        // Asymmetric Privileged Critic: V(s) = V_base(h) + priv_w2 · ReLU(priv_w1 · [h, priv_obs])
        int H = dw->base.hidden_dim;
        int pcols = H + C26_PRIV_DIM;
        c26_build_priv_in<<<B, 256, 0, stream>>>(
            input.data, a->enc_act->priv_obs.data, a->priv_in.data, B, H);
        Prec pi  = {.data = a->priv_in.data,  .shape = {B, pcols}};
        Prec ph  = {.data = a->priv_h.data,   .shape = {B, C26_PRIV_HID}};
        Prec pw2 = {.data = dw->priv_w2.data, .shape = {1, C26_PRIV_HID}};
        Prec pv  = {.data = a->priv_val.data, .shape = {B, 1}};
        puf_mm(&pi, &dw->priv_w1, &ph, stream);
        c26_launch_relu_inplace(a->priv_h.data, (int64_t)B * C26_PRIV_HID, stream);
        puf_mm(&ph, &pw2, &pv, stream);
        c26_priv_val_add<<<c26_grid(B), BLOCK_SIZE, 0, stream>>>(
            a->out.data, a->priv_val.data, B);
    }
#else
    c26_launch_upsample2x_skip_relu<C26_H1, C26_W1, C26_W2, C26_C1, 0>(
        a->h1.data, a->h2_16.data, C26_SP2 * C26_C1, a->enc_act->f1.data, B, stream);
    c26_dec_pointer_fwd<<<dim3(B, 4), 256, 0, stream>>>(
        a->out.data, a->seed.data, a->h1.data, a->mb_actions, B);
#endif
    return a->out;
}

static Prec clash26_decoder_backward(
        void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    (void)grad_logstd;
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int B = (int)a->saved_h.shape[0];
    int r2 = B * C26_SP2;
    int64_t n2 = (int64_t)r2 * C26_CH;

    // Fused pointer backward + h1 ReLU mask!
    c26_dec_pointer_bwd_h1_relu<<<dim3(B, 4), 256, 0, stream>>>(
        a->h1_grad.data, grad_logits.data, a->seed.data, a->h1.data, a->mb_actions, B);
#ifdef CLASH26_V6
    // Async dec1_dw bwd_w + fused SELF_RESID & MASK_RELU bwd_in on h1_pre!
    c26_launch_dw3x3_bwd_w_async<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 0>(
        a->h1_grad.data, a->h1_pre.data, a->dw_part.data + 0 * C26_DW_PART_STRIDE,
        a->dec1_dw_wgrad.data, B, stream);
    c26_launch_dw3x3_bwd_in<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1>(
        a->h1_grad.data, dw->dec1_dw_w.data, NULL, a->h1_pre.data,
        a->h1_pre_grad.data, B, stream);
    c26_launch_downsample2x_sum<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1>(
        a->h2_16_grad.data, C26_SP2 * C26_C1, a->h1_pre_grad.data, B, stream);
#else
    c26_launch_downsample2x_sum<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1>(
        a->h2_16_grad.data, C26_SP2 * C26_C1, a->h1_grad.data, B, stream);
#endif
    Prec h16g = {.data = a->h2_16_grad.data, .shape = {r2, C26_C1}};
    Prec h2 = {.data = a->h2.data, .shape = {r2, C26_CH}};
    Prec h2g = {.data = a->h2_grad.data, .shape = {r2, C26_CH}};
    puf_mm_tn_async_after(&h16g, &h2, &a->dec_proj_wgrad, stream);
    puf_mm_nn(&h16g, &dw->dec_proj_w, &h2g, stream);

    // 16x9 refinement backward: h2 = ReLU(PW(DW(u2)) + u2) + fused MASK_RELU on u2!
    c26_launch_relu_bwd_inplace(a->h2_grad.data, a->h2.data, n2, stream);
    Prec u2_dw = {.data = a->u2_dw.data, .shape = {r2, C26_CH}};
    Prec u2_dwg = {.data = a->u2_dw_grad.data, .shape = {r2, C26_CH}};
    puf_mm_tn_async_after(&h2g, &u2_dw, &a->dec2_pw_wgrad, stream);
    puf_mm_nn(&h2g, &dw->dec2_pw_w, &u2_dwg, stream);
    c26_launch_dw3x3_bwd_w_async<C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, 0>(
        a->u2_dw_grad.data, a->u2.data, a->dw_part.data + 1 * C26_DW_PART_STRIDE,
        a->dec2_dw_wgrad.data, B, stream);
    c26_launch_dw3x3_bwd_in<C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, 0, 1>(
        a->u2_dw_grad.data, dw->dec2_dw_w.data, a->h2_grad.data, a->u2.data,
        a->u2_grad.data, B, stream);

    // grad_seed (B, C26_SEED_OUT): s0 | slot_keys | card + value
    c26_launch_downsample2x_sum<C26_H2, C26_W2, C26_H3, C26_W3, C26_CH>(
        a->grad_seed.data, C26_SEED_OUT, a->u2_grad.data, B, stream);
    c26_dec_grad_slot_keys<<<B, 256, 0, stream>>>(
        a->grad_seed.data, grad_logits.data, a->h1.data, a->mb_actions, B);
    c26_dec_grad_seed_tail<<<c26_grid((int64_t)B * (C26_CARD_N + 1)), BLOCK_SIZE, 0, stream>>>(
        a->grad_seed.data, grad_logits.data, grad_value.data, B);

    puf_mm_tn_async_after(&a->grad_seed, &a->saved_h, &a->seed_wgrad, stream);
    puf_mm_nn(&a->grad_seed, &dw->seed_w, &a->grad_h, stream);
#ifdef CLASH26_V6
    {
        int H = dw->base.hidden_dim;
        int pcols = H + C26_PRIV_DIM;
        c26_cast_grad_value<<<c26_grid(B), BLOCK_SIZE, 0, stream>>>(
            grad_value.data, a->priv_vgrad.data, B);
        Prec pvg  = {.data = a->priv_vgrad.data,   .shape = {B, 1}};
        Prec ph   = {.data = a->priv_h.data,       .shape = {B, C26_PRIV_HID}};
        Prec phg  = {.data = a->priv_h_grad.data,  .shape = {B, C26_PRIV_HID}};
        Prec pw2  = {.data = dw->priv_w2.data,     .shape = {1, C26_PRIV_HID}};
        Prec pw2g = {.data = a->priv_w2_wgrad.data,.shape = {1, C26_PRIV_HID}};
        Prec pi   = {.data = a->priv_in.data,      .shape = {B, pcols}};
        Prec pig  = {.data = a->priv_in_grad.data, .shape = {B, pcols}};
        puf_mm_tn_async_after(&pvg, &ph, &pw2g, stream);
        puf_mm_nn(&pvg, &pw2, &phg, stream);
        c26_launch_relu_bwd_inplace(a->priv_h_grad.data, a->priv_h.data, (int64_t)B * C26_PRIV_HID, stream);
        puf_mm_tn_async_after(&phg, &pi, &a->priv_w1_wgrad, stream);
        puf_mm_nn(&phg, &dw->priv_w1, &pig, stream);
        c26_add_priv_grad_h<<<B, 256, 0, stream>>>(
            a->grad_h.data, a->priv_in_grad.data, B, H);
    }
#endif
    return a->grad_h;
}

static void clash26_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    puf_kaiming_init(&dw->seed_w,     0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec2_dw_w,  0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec2_pw_w,  0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec_proj_w, 0.5f, (*seed)++, stream);
#ifdef CLASH26_V6
    puf_kaiming_init(&dw->dec1_dw_w,  0.5f,       (*seed)++, stream);
    puf_kaiming_init(&dw->priv_w1,    1.4142135f, (*seed)++, stream);
    puf_normal_init(&dw->priv_w2,     0.05f,      (*seed)++, stream);
#endif
}

static void clash26_decoder_reg_params(void* w, Allocator* alloc) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    dw->seed_w     = {.shape = {C26_SEED_OUT, dw->base.hidden_dim}};
    dw->dec2_dw_w  = {.shape = {C26_CH, 9}};
    dw->dec2_pw_w  = {.shape = {C26_CH, C26_CH}};
    dw->dec_proj_w = {.shape = {C26_C1, C26_CH}};
    alloc_register(alloc, &dw->seed_w);
    alloc_register(alloc, &dw->dec2_dw_w);
    alloc_register(alloc, &dw->dec2_pw_w);
    alloc_register(alloc, &dw->dec_proj_w);
#ifdef CLASH26_V6
    dw->dec1_dw_w  = {.shape = {C26_C1, 9}};
    dw->priv_w1    = {.shape = {C26_PRIV_HID, dw->base.hidden_dim + C26_PRIV_DIM}};
    dw->priv_w2    = {.shape = {C26_PRIV_HID}};
    alloc_register(alloc, &dw->dec1_dw_w);
    alloc_register(alloc, &dw->priv_w1);
    alloc_register(alloc, &dw->priv_w2);
#endif
}

static void clash26_decoder_reg_train(
        void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int64_t r1 = (int64_t)B_TT * C26_SP1;
    int64_t r2 = (int64_t)B_TT * C26_SP2;
    a->saved_h       = {.shape = {B_TT, dw->base.hidden_dim}};
    a->seed          = {.shape = {B_TT, C26_SEED_OUT}};
    a->grad_seed     = {.shape = {B_TT, C26_SEED_OUT}};
    a->grad_h        = {.shape = {B_TT, dw->base.hidden_dim}};
    a->u2            = {.shape = {r2, C26_CH}};
    a->u2_grad       = {.shape = {r2, C26_CH}};
    a->u2_dw         = {.shape = {r2, C26_CH}};
    a->u2_dw_grad    = {.shape = {r2, C26_CH}};
    a->h2            = {.shape = {r2, C26_CH}};
    a->h2_grad       = {.shape = {r2, C26_CH}};
    a->h2_16         = {.shape = {r2, C26_C1}};
    a->h2_16_grad    = {.shape = {r2, C26_C1}};
#ifdef CLASH26_V6
    a->h1_pre        = {.shape = {r1, C26_C1}};
    a->h1_pre_grad   = {.shape = {r1, C26_C1}};
    a->priv_in       = {.shape = {B_TT, dw->base.hidden_dim + C26_PRIV_DIM}};
    a->priv_in_grad  = {.shape = {B_TT, dw->base.hidden_dim + C26_PRIV_DIM}};
    a->priv_h        = {.shape = {B_TT, C26_PRIV_HID}};
    a->priv_h_grad   = {.shape = {B_TT, C26_PRIV_HID}};
    a->priv_val      = {.shape = {B_TT, 1}};
    a->priv_vgrad    = {.shape = {B_TT, 1}};
#endif
    a->h1            = {.shape = {r1, C26_C1}};
    a->h1_grad       = {.shape = {r1, C26_C1}};
    a->out           = {.shape = {B_TT, C26_DEC_OUT}};
    a->dw_part       = {.shape = {2 * C26_DW_PART_STRIDE}};

    a->seed_wgrad     = {.shape = {C26_SEED_OUT, dw->base.hidden_dim}};
    a->dec2_dw_wgrad  = {.shape = {C26_CH, 9}};
    a->dec2_pw_wgrad  = {.shape = {C26_CH, C26_CH}};
    a->dec_proj_wgrad = {.shape = {C26_C1, C26_CH}};
#ifdef CLASH26_V6
    a->dec1_dw_wgrad  = {.shape = {C26_C1, 9}};
    a->priv_w1_wgrad  = {.shape = {C26_PRIV_HID, dw->base.hidden_dim + C26_PRIV_DIM}};
    a->priv_w2_wgrad  = {.shape = {C26_PRIV_HID}};
#endif

    alloc_register(acts, &a->saved_h);
    alloc_register(acts, &a->seed);      alloc_register(acts, &a->grad_seed);
    alloc_register(acts, &a->grad_h);
    alloc_register(acts, &a->u2);        alloc_register(acts, &a->u2_grad);
    alloc_register(acts, &a->u2_dw);     alloc_register(acts, &a->u2_dw_grad);
    alloc_register(acts, &a->h2);        alloc_register(acts, &a->h2_grad);
    alloc_register(acts, &a->h2_16);     alloc_register(acts, &a->h2_16_grad);
#ifdef CLASH26_V6
    alloc_register(acts, &a->h1_pre);    alloc_register(acts, &a->h1_pre_grad);
    alloc_register(acts, &a->priv_in);   alloc_register(acts, &a->priv_in_grad);
    alloc_register(acts, &a->priv_h);    alloc_register(acts, &a->priv_h_grad);
    alloc_register(acts, &a->priv_val);  alloc_register(acts, &a->priv_vgrad);
#endif
    alloc_register(acts, &a->h1);        alloc_register(acts, &a->h1_grad);
    alloc_register(acts, &a->out);       alloc_register(acts, &a->dw_part);

    // Same order as clash26_decoder_reg_params
    alloc_register(grads, &a->seed_wgrad);
    alloc_register(grads, &a->dec2_dw_wgrad);
    alloc_register(grads, &a->dec2_pw_wgrad);
    alloc_register(grads, &a->dec_proj_wgrad);
#ifdef CLASH26_V6
    alloc_register(grads, &a->dec1_dw_wgrad);
    alloc_register(grads, &a->priv_w1_wgrad);
    alloc_register(grads, &a->priv_w2_wgrad);
#endif
}

static void clash26_decoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    (void)dw;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int64_t r2 = (int64_t)B * C26_SP2;
    a->seed  = {.shape = {B, C26_SEED_OUT}};
    a->u2    = {.shape = {r2, C26_CH}};
    a->u2_dw = {.shape = {r2, C26_CH}};
    a->h2    = {.shape = {r2, C26_CH}};
    a->h2_16 = {.shape = {r2, C26_C1}};
#ifdef CLASH26_V6
    // Mega-kernel skips h1_pre & h1 buffers completely during rollout!
    a->priv_in  = {.shape = {B, dw->base.hidden_dim + C26_PRIV_DIM}};
    a->priv_h   = {.shape = {B, C26_PRIV_HID}};
    a->priv_val = {.shape = {B, 1}};
#else
    int64_t r1 = (int64_t)B * C26_SP1;
    a->h1    = {.shape = {r1, C26_C1}};
#endif
    a->out   = {.shape = {B, C26_DEC_OUT}};
    alloc_register(alloc, &a->seed);
    alloc_register(alloc, &a->u2);    alloc_register(alloc, &a->u2_dw); alloc_register(alloc, &a->h2);
    alloc_register(alloc, &a->h2_16);
#ifdef CLASH26_V6
    alloc_register(alloc, &a->priv_in);
    alloc_register(alloc, &a->priv_h);
    alloc_register(alloc, &a->priv_val);
#else
    alloc_register(alloc, &a->h1);
#endif
    alloc_register(alloc, &a->out);
}

static void* clash26_decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)calloc(1, sizeof(Clash26DecoderWeights));
    dw->base.hidden_dim = d->hidden_dim;
    dw->base.output_dim = d->output_dim;
    dw->base.continuous = d->continuous;
    return dw;
}

static void create_clash26_decoder(Decoder* dec) {
    assert(dec->output_dim == C26_MASK_SIZE
        && "clash26 v4.2 spatial decoder requires 582 mask_size (6 card + 576 1x1 tiles)");
    *dec = Decoder{
        .forward = clash26_decoder_forward,
        .backward = clash26_decoder_backward,
        .init_weights = clash26_decoder_init_weights,
        .reg_params = clash26_decoder_reg_params,
        .reg_train = clash26_decoder_reg_train,
        .reg_rollout = clash26_decoder_reg_rollout,
        .create_weights = clash26_decoder_create_weights,
        .hidden_dim = dec->hidden_dim,
        .output_dim = dec->output_dim,
        .continuous = dec->continuous,
        .activation_size = sizeof(Clash26DecoderActivations),
    };
}
