// Clash26 v4.2: 18x32 (1 tile) 3-scale NHWC depthwise-separable U-Net, light fine level,
// + autoregressive card-query pointer decoder (CUDA).
// Included by src/ocean.cu when building with -DPUFFER_CLASH26.
//
// Action space: ACT_SIZES = {6, 576} (NUM_ATNS = 2, MASK_SIZE = 582; card 5 = champion ability):
//   Head 0: card_act in {0=WAIT, 1..4=hand slot 0..3}
//   Head 1: tile_act in {0..575} (1x1 tile on the 18x32 board, conditioned on card_act > 0)
//   action_mask[5 + t]: 4-bit bitmask, bit s = hand slot s legal at tile t.
//
// v4.2 vs v4: the 32x18 level runs at 16 channels and the decoder has no 3x3 conv there
// (the fine tensors dominated memory traffic); 16x9 and 8x5 keep 32 channels.
//   Encoder (NHWC):
//     obs(B, 5211) -> stem_in(B*576, 12) [8 grid ch + y + x + arena geometry + midline cue]
//     PW0: 12 -> 16 + ReLU                            -> f0 (B, 32, 18, 16)
//     DW1: 3x3 s=1 (16ch) + resid(f0) + ReLU          -> f1 (B, 32, 18, 16)  [fine skip]
//     DW2: 3x3 s=2 (16ch, 32x18 -> 16x9) + PW2 16->32 + ReLU -> f2 (B, 16, 9, 32) [mid skip]
//     DW3: 3x3 s=2 (32ch, 16x9 -> 8x5) + PW3 + ReLU   -> f3 (B, 8, 5, 32) = 1280
//     Concat [f3(1280), prefix(222), entities(448) + v4.6 tail(49)] = 1999 -> Linear(H, 1999) + ReLU
//   Trunk: 2-layer MinGRU (H -> H)
//   Decoder:
//     Linear(1351, H) -> s0(8x5x32=1280) | slot_keys(4x16=64) | card_logits(6) | value(1)
//     u2 = ReLU(Upsample2x(s0) + f2)                 -> (B, 16, 9, 32)
//     h2 = ReLU(PW(DW3x3(u2)) + u2)                  -> (B, 16, 9, 32)
//     h2_16 = PW(32 -> 16)(h2)  (no ReLU)            -> (B, 16, 9, 16)
//     h1 = ReLU(Upsample2x(h2_16) + f1)              -> (B, 32, 18, 16)
//     Output (B, 2311):
//       out(b, 0..4)           = card_logits(b, 0..4)
//       out(b, 6 + s*576 + t)  = (1/sqrt(16)) * dot(slot_keys[b, s], h1[b, t, :])
//       out(b, 2309)           = value(b)
//     In training (mb_actions set) the pointer computes only the chosen slot's 576 logits
//     and nothing for WAIT: the PPO loss reads no others.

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

#define C26_STEM_IC   12 // 8 grid + y + x + river/bridge/tower geometry + midline cue
#define C26_C1        16 // channels at 32x18
#define C26_CH        32 // channels at 16x9 and 8x5
#define C26_CONV_FLAT (C26_SP3 * C26_CH) // 1280
#define C26_CONCAT    (C26_CONV_FLAT + C26_VEC_DIM) // 1999

#define C26_DEC_SLOTS 4
#define C26_CARD_N    (2 + C26_DEC_SLOTS)                    // 6: WAIT, 4 slots, ability
#define C26_MASK_SIZE (C26_CARD_N + C26_SP1)                 // 582
#define C26_DEC_OUT   (C26_CARD_N + C26_DEC_SLOTS * C26_SP1 + 1) // 2311
#define C26_DEC_KEYS  (C26_DEC_SLOTS * C26_C1)               // 64
#define C26_SEED_OUT  (C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N + 1) // 1351
#define C26_KEY_SCALE 0.25f // 1 / sqrt(16)

static inline int c26_grid(int64_t n) {
    int64_t g = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return (int)(g > 65535 ? 65535 : (g < 1 ? 1 : g));
}

// --- Core NHWC Kernels (Zero im2col, 100% Coalesced 32-Ch Warps!) ---

// Build NHWC stem_in (B*576, 12) from obs NCHW 18x32 grid (8ch) + 4 FREE geometric channels!
__global__ void c26_obs_to_stem_nhwc(
        const precision_t* __restrict__ obs, precision_t* __restrict__ stem,
        int B, int obs_size) {
    int64_t total = (int64_t)B * C26_SP1 * C26_STEM_IC;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int ch = (int)(idx % C26_STEM_IC);
        int64_t row = idx / C26_STEM_IC;
        int b = (int)(row / C26_SP1);
        int sp = (int)(row % C26_SP1);
        float v;
        if (ch < C26_GRID_CH) {
            v = to_float(obs[(int64_t)b * obs_size + C26_GRID_OFF + ch * C26_SP1 + sp]);
        } else {
            int r = sp / C26_W1;
            int c = sp % C26_W1;
            if (ch == 8) {
                v = (float)r * (1.0f / 31.0f);
            } else if (ch == 9) {
                v = (float)c * (1.0f / 17.0f);
            } else if (ch == 10) {
                // Exact 1x1 Clash Royale arena geometry: bridges (+1), river (-1), towers (+0.5)
                if (r == 15 || r == 16) {
                    v = (c == 3 || c == 14) ? 1.0f : -1.0f;
                } else if ((((r >= 5 && r <= 7) || (r >= 24 && r <= 26))
                            && ((c >= 2 && c <= 4) || (c >= 13 && c <= 15)))
                        || (((r >= 1 && r <= 4) || (r >= 27 && r <= 30))
                            && (c >= 7 && c <= 10))) {
                    v = 0.5f;
                } else {
                    v = 0.0f;
                }
            } else {
                // Midline proximity cue (peaks at c=8,9 for exact cross-lane kiting & 4-3 pulls!)
                v = 1.0f - fabsf((float)c - 8.5f) * (1.0f / 8.5f);
            }
        }
        stem[idx] = from_float(v);
    }
}

// Direct NHWC Depthwise 3x3 Conv (pad=1, stride 1 or 2), optional residual + ReLU.
__global__ void c26_dw3x3_fwd(
        const precision_t* __restrict__ src,
        const precision_t* __restrict__ w,
        precision_t* __restrict__ dst,
        int B, int IH, int IW, int OH, int OW, int C,
        int stride, int add_resid, int do_relu) {
    int osp = OH * OW;
    int isp = IH * IW;
    int64_t total = (int64_t)B * osp * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int c = (int)(idx % C);
        int64_t row = idx / C;
        int b = (int)(row / osp);
        int sp = (int)(row % osp);
        int oh = sp / OW;
        int ow = sp % OW;
        const precision_t* wc = w + c * 9;
        const precision_t* sb = src + (int64_t)b * isp * C + c;
        float sum = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; kh++) {
            int ih = oh * stride + kh - 1;
            if (ih < 0 || ih >= IH) continue;
            #pragma unroll
            for (int kw = 0; kw < 3; kw++) {
                int iw = ow * stride + kw - 1;
                if (iw < 0 || iw >= IW) continue;
                sum += to_float(sb[(int64_t)(ih * IW + iw) * C]) * to_float(wc[kh * 3 + kw]);
            }
        }
        if (add_resid) {
            sum += to_float(src[idx]);
        }
        if (do_relu && sum < 0.0f) {
            sum = 0.0f;
        }
        dst[idx] = from_float(sum);
    }
}

// Exact transpose of c26_dw3x3_fwd for grad_in (plus optional residual/skip gradient add!).
__global__ void c26_dw3x3_bwd_in(
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ w,
        const precision_t* __restrict__ resid_grad,
        precision_t* __restrict__ grad_in,
        int B, int IH, int IW, int OH, int OW, int C, int stride) {
    int osp = OH * OW;
    int isp = IH * IW;
    int64_t total = (int64_t)B * isp * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int c = (int)(idx % C);
        int64_t row = idx / C;
        int b = (int)(row / isp);
        int sp = (int)(row % isp);
        int ih = sp / IW;
        int iw = sp % IW;
        const precision_t* wc = w + c * 9;
        const precision_t* gb = grad_out + (int64_t)b * osp * C + c;
        float sum = resid_grad ? to_float(resid_grad[idx]) : 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; kh++) {
            int th = ih + 1 - kh;
            if (stride == 2 && (th & 1)) continue;
            int oh = (stride == 2) ? (th >> 1) : th;
            if (oh < 0 || oh >= OH) continue;
            #pragma unroll
            for (int kw = 0; kw < 3; kw++) {
                int tw = iw + 1 - kw;
                if (stride == 2 && (tw & 1)) continue;
                int ow = (stride == 2) ? (tw >> 1) : tw;
                if (ow < 0 || ow >= OW) continue;
                sum += to_float(gb[(int64_t)(oh * OW + ow) * C]) * to_float(wc[kh * 3 + kw]);
            }
        }
        grad_in[idx] = from_float(sum);
    }
}

// Coalesced deterministic 2-stage wgrad for DW3x3 (zero atomics, 100% coalesced NHWC warps!).
#define C26_DW_CHUNKS 64 // 9 x 64 = 576 blocks: fills the 4090's 128 SMs

__global__ void c26_dw3x3_bwd_w_part(
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ src,
        float* __restrict__ partials, // (C26_DW_CHUNKS, C, 9)
        int B, int IH, int IW, int OH, int OW, int C, int stride) {
    __shared__ float sdata[256];
    int blk = blockIdx.x;
    int chunk = blk / 9;
    int kk = blk % 9;
    int kh = kk / 3;
    int kw = kk % 3;
    int osp = OH * OW;
    int isp = IH * IW;
    int64_t total_rows = (int64_t)B * osp;
    int64_t r_start = (total_rows * chunk) / C26_DW_CHUNKS;
    int64_t r_end   = (total_rows * (chunk + 1)) / C26_DW_CHUNKS;

    int rows_per_blk = 256 / C; // 8 for C=32
    int active_threads = rows_per_blk * C;
    int tid = threadIdx.x;
    float sum = 0.0f;
    if (tid < active_threads) {
        int c = tid % C;
        int r_off = tid / C;
        for (int64_t row = r_start + r_off; row < r_end; row += rows_per_blk) {
            int b = (int)(row / osp);
            int sp = (int)(row % osp);
            int oh = sp / OW;
            int ow = sp % OW;
            int ih = oh * stride + kh - 1;
            int iw = ow * stride + kw - 1;
            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                float g = to_float(grad_out[row * C + c]);
                float x = to_float(src[((int64_t)b * isp + ih * IW + iw) * C + c]);
                sum += g * x;
            }
        }
    }
    sdata[tid] = sum;
    __syncthreads();
    if (tid < C) {
        float acc = 0.0f;
        for (int r = 0; r < rows_per_blk; r++) {
            acc += sdata[r * C + tid];
        }
        partials[(chunk * C + tid) * 9 + kk] = acc;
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
    #pragma unroll
    for (int ch = 0; ch < C26_DW_CHUNKS; ch++) {
        sum += partials[(ch * C + c) * 9 + kk];
    }
    wgrad[wid] = from_float(sum);
}

static inline void c26_launch_dw3x3_bwd_w(
        const precision_t* grad_out, const precision_t* src,
        float* partials, precision_t* wgrad,
        int B, int IH, int IW, int OH, int OW, int C, int stride, cudaStream_t stream) {
    c26_dw3x3_bwd_w_part<<<9 * C26_DW_CHUNKS, 256, 0, stream>>>(
        grad_out, src, partials, B, IH, IW, OH, OW, C, stride);
    c26_dw3x3_bwd_w_reduce<<<c26_grid(C * 9), BLOCK_SIZE, 0, stream>>>(
        partials, wgrad, C);
}

__global__ void c26_concat_obs_kernel(
        precision_t* __restrict__ out, const precision_t* __restrict__ f3,
        const precision_t* __restrict__ obs, int B, int obs_size) {
    int64_t total = (int64_t)B * C26_CONCAT;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / C26_CONCAT);
        int c = (int)(idx % C26_CONCAT);
        precision_t v;
        if (c < C26_CONV_FLAT) {
            v = f3[(int64_t)b * C26_CONV_FLAT + c];
        } else if (c < C26_CONV_FLAT + C26_GRID_OFF) {
            v = obs[(int64_t)b * obs_size + (c - C26_CONV_FLAT)];
        } else {
            v = obs[(int64_t)b * obs_size + C26_GRID_END
                + (c - C26_CONV_FLAT - C26_GRID_OFF)];
        }
        out[idx] = v;
    }
}

__global__ void c26_slice_conv_grad(
        precision_t* __restrict__ f3_grad,
        const precision_t* __restrict__ concat_grad, int B) {
    int64_t total = (int64_t)B * C26_CONV_FLAT;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / C26_CONV_FLAT);
        int c = (int)(idx % C26_CONV_FLAT);
        f3_grad[idx] = concat_grad[(int64_t)b * C26_CONCAT + c];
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

// --- Upsample / downsample (generic channel count) + pointer kernels ---

// NHWC 2x nearest upsample + skip add + ReLU, C channels:
//   src_coarse: `src_row_stride` elements per batch element (seed or h2_16)
//   skip_fine / out_fine: (B, FH, FW, C)
__global__ void c26_upsample2x_skip_relu(
        precision_t* __restrict__ out_fine,
        const precision_t* __restrict__ src_coarse, int src_row_stride,
        const precision_t* __restrict__ skip_fine,
        int B, int FH, int FW, int CW, int C) {
    int fsp = FH * FW;
    int64_t total = (int64_t)B * fsp * C;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int ch = (int)(idx % C);
        int64_t row = idx / C;
        int b = (int)(row / fsp);
        int sp = (int)(row % fsp);
        int r = sp / FW;
        int c = sp % FW;
        int csp_idx = (r >> 1) * CW + (c >> 1);
        float s_val = to_float(src_coarse[(int64_t)b * src_row_stride + csp_idx * C + ch]);
        float v = s_val + to_float(skip_fine[idx]);
        out_fine[idx] = from_float(v > 0.0f ? v : 0.0f);
    }
}

// Transpose of the 2x nearest upsample: sums each 2x2 fine block into its coarse cell.
__global__ void c26_downsample2x_sum(
        precision_t* __restrict__ dst_coarse, int dst_row_stride,
        const precision_t* __restrict__ grad_fine,
        int B, int FH, int FW, int CH_H, int CW, int C) {
    int fsp = FH * FW;
    int csp = CH_H * CW;
    int cflat = csp * C;
    int64_t total = (int64_t)B * cflat;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / cflat);
        int col = (int)(idx % cflat);
        int ch = col % C;
        int csp_idx = col / C;
        int oh = csp_idx / CW;
        int ow = csp_idx % CW;
        const precision_t* gf = grad_fine + (int64_t)b * fsp * C + ch;
        int r0 = oh * 2;
        int c0 = ow * 2;
        float val = to_float(gf[(r0 * FW + c0) * C]);
        if (r0 + 1 < FH) {
            val += to_float(gf[((r0 + 1) * FW + c0) * C]);
        }
        if (c0 + 1 < FW) {
            val += to_float(gf[(r0 * FW + (c0 + 1)) * C]);
            if (r0 + 1 < FH) {
                val += to_float(gf[((r0 + 1) * FW + (c0 + 1)) * C]);
            }
        }
        dst_coarse[(int64_t)b * dst_row_stride + col] = from_float(val);
    }
}

// Pointer forward, one thread per (b, tile): out[b, 0..4] = card logits,
// out[b, 6 + s*576 + t] = dot(slot_key[s], h1[t]) / 4, out[b, 2310] = value.
// mb_actions NULL (rollout): all 4 slots. Set (train forward): only the chosen slot, and no
// tile logits for WAIT; the PPO loss reads nothing else.
__global__ void c26_dec_pointer_fwd(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ seed,
        const precision_t* __restrict__ h1,
        const float* __restrict__ mb_actions, int B) {
    int64_t total = (int64_t)B * C26_SP1;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / C26_SP1);
        int sp = (int)(idx % C26_SP1);
        const precision_t* sb = seed + (int64_t)b * C26_SEED_OUT;
        precision_t* ob = out + (int64_t)b * C26_DEC_OUT;
        if (sp < C26_CARD_N) {
            ob[sp] = sb[C26_CONV_FLAT + C26_DEC_KEYS + sp];
        } else if (sp == C26_CARD_N) {
            ob[C26_DEC_OUT - 1] = sb[C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N];
        }
        int s0 = 0, s1 = C26_DEC_SLOTS;
        if (mb_actions) {
            int card_act = (int)mb_actions[(int64_t)b * 2];
            if (card_act <= 0 || card_act > C26_DEC_SLOTS) {
                continue;   // WAIT / champion ability: no tile
            }
            s0 = card_act - 1;
            s1 = card_act;
        }
        float hv[C26_C1];
        const precision_t* hr = h1 + idx * C26_C1;
        #pragma unroll
        for (int k = 0; k < C26_C1; k++) {
            hv[k] = to_float(hr[k]);
        }
        for (int s = s0; s < s1; s++) {
            const precision_t* kb = sb + C26_CONV_FLAT + s * C26_C1;
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < C26_C1; k++) {
                dot += hv[k] * to_float(kb[k]);
            }
            ob[C26_CARD_N + s * C26_SP1 + sp] = from_float(dot * C26_KEY_SCALE);
        }
    }
}

// Pointer backward -> grad_h1 (B, 576, 16): only the chosen slot s = card_act - 1 (0 for WAIT).
__global__ void c26_dec_pointer_bwd_h1(
        precision_t* __restrict__ grad_h1,
        const float* __restrict__ grad_logits,
        const precision_t* __restrict__ seed,
        const float* __restrict__ mb_actions, int B) {
    int64_t total = (int64_t)B * C26_SP1 * C26_C1;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int k = (int)(idx % C26_C1);
        int64_t row = idx / C26_C1;
        int b = (int)(row / C26_SP1);
        int sp = (int)(row % C26_SP1);
        int card_act = (int)mb_actions[(int64_t)b * 2];
        if (card_act <= 0 || card_act > C26_DEC_SLOTS) {
            grad_h1[idx] = from_float(0.0f);
            continue;
        }
        int s = card_act - 1;
        float gl = grad_logits[(int64_t)b * C26_MASK_SIZE + C26_CARD_N + sp];
        float kv = to_float(seed[(int64_t)b * C26_SEED_OUT + C26_CONV_FLAT + s * C26_C1 + k]);
        grad_h1[idx] = from_float(gl * kv * C26_KEY_SCALE);
    }
}

// Copy card_logits (6) and value (1) gradients into the grad_seed tail.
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

// slot_keys grad, one thread per (b, s, k): non-zero only for the chosen slot.
__global__ void c26_dec_grad_slot_keys(
        precision_t* __restrict__ grad_seed,
        const float* __restrict__ grad_logits,
        const precision_t* __restrict__ h1,
        const float* __restrict__ mb_actions, int B) {
    int64_t total = (int64_t)B * C26_DEC_KEYS;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            idx < total; idx += (int64_t)blockDim.x * gridDim.x) {
        int b = (int)(idx / C26_DEC_KEYS);
        int sk = (int)(idx % C26_DEC_KEYS);
        int s = sk / C26_C1;
        int k = sk % C26_C1;
        int card_act = (int)mb_actions[(int64_t)b * 2];
        float sum = 0.0f;
        if (card_act == s + 1) {
            const float* gl = grad_logits + (int64_t)b * C26_MASK_SIZE + C26_CARD_N;
            const precision_t* hb = h1 + (int64_t)b * C26_SP1 * C26_C1 + k;
            for (int sp = 0; sp < C26_SP1; sp++) {
                sum += gl[sp] * to_float(hb[sp * C26_C1]);
            }
            sum *= C26_KEY_SCALE;
        }
        grad_seed[(int64_t)b * C26_SEED_OUT + C26_CONV_FLAT + sk] = from_float(sum);
    }
}

// --- Encoder & Decoder Structs ---

struct Clash26EncoderWeights {
    Prec c1_pw_w, c1_dw_w, c2_dw_w, c2_pw_w, c3_dw_w, c3_pw_w, proj_w;
    int obs_size, hidden;
};

struct Clash26EncoderActivations {
    void* dec_act;   // Clash26DecoderActivations*: its h1_grad / u2_grad are the skip grads
    Prec stem_in, f0, f0_grad, f1, f1_grad;
    Prec f2_dw, f2_dw_grad, f2, f2_grad;
    Prec f3_dw, f3_dw_grad, f3, f3_grad;
    Prec concat, out;
    Float dw_part;
    Prec c1_pw_wgrad, c1_dw_wgrad, c2_dw_wgrad, c2_pw_wgrad, c3_dw_wgrad, c3_pw_wgrad, proj_wgrad;
};

struct Clash26DecoderWeights {
    DecoderWeights base; // MUST be first: pufferl.cu reads ((DecoderWeights*)w->decoder)->continuous
    Prec seed_w, dec2_dw_w, dec2_pw_w, dec_proj_w;
};

struct Clash26DecoderActivations {
    Clash26EncoderActivations* enc_act; // per-buffer/train skip pointer
    const float* mb_actions;            // train minibatch actions (B_TT, 2); NULL in rollout
    Prec saved_h, seed, grad_seed, grad_h;
    Prec u2, u2_grad, u2_dw, u2_dw_grad, h2, h2_grad;
    Prec h2_16, h2_16_grad, h1, h1_grad, out;
    Float dw_part;
    Prec seed_wgrad, dec2_dw_wgrad, dec2_pw_wgrad, dec_proj_wgrad;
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

    // Stage 1: 32x18 (1x1 tile), 16 channels
    c26_obs_to_stem_nhwc<<<c26_grid((int64_t)r1 * C26_STEM_IC), BLOCK_SIZE, 0, stream>>>(
        input.data, a->stem_in.data, B, ew->obs_size);
    Prec st = {.data = a->stem_in.data, .shape = {r1, C26_STEM_IC}};
    Prec f0 = {.data = a->f0.data, .shape = {r1, C26_C1}};
    puf_mm(&st, &ew->c1_pw_w, &f0, stream);
    c26_relu_inplace<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f0.data, (int64_t)r1 * C26_C1);
    c26_dw3x3_fwd<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f0.data, ew->c1_dw_w.data, a->f1.data,
        B, C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1);

    // Stage 2: 32x18 -> 16x9 (stride 2), 16 -> 32 channels
    c26_dw3x3_fwd<<<c26_grid((int64_t)r2 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f1.data, ew->c2_dw_w.data, a->f2_dw.data,
        B, C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, 0, 0);
    Prec f2_dw = {.data = a->f2_dw.data, .shape = {r2, C26_C1}};
    Prec f2 = {.data = a->f2.data, .shape = {r2, C26_CH}};
    puf_mm(&f2_dw, &ew->c2_pw_w, &f2, stream);
    c26_relu_inplace<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f2.data, (int64_t)r2 * C26_CH);

    // Stage 3: 16x9 -> 8x5 (stride 2)
    c26_dw3x3_fwd<<<c26_grid((int64_t)r3 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f2.data, ew->c3_dw_w.data, a->f3_dw.data,
        B, C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, 0, 0);
    Prec f3_dw = {.data = a->f3_dw.data, .shape = {r3, C26_CH}};
    Prec f3 = {.data = a->f3.data, .shape = {r3, C26_CH}};
    puf_mm(&f3_dw, &ew->c3_pw_w, &f3, stream);
    c26_relu_inplace<<<c26_grid((int64_t)r3 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f3.data, (int64_t)r3 * C26_CH);

    // Fuse [f3(1280), prefix(222), entities(448)] -> Linear(H, 1950) + ReLU
    c26_concat_obs_kernel<<<c26_grid((int64_t)B * C26_CONCAT), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->f3.data, input.data, B, ew->obs_size);
    puf_mm(&a->concat, &ew->proj_w, &a->out, stream);
    c26_relu_inplace<<<c26_grid((int64_t)B * ew->hidden), BLOCK_SIZE, 0, stream>>>(
        a->out.data, (int64_t)B * ew->hidden);
    return a->out;
}

static void clash26_encoder_backward(
        void* w, void* activations, Prec grad, cudaStream_t stream) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    // Skip grads straight from the decoder (no copies): d f1 = decoder h1_grad (after its
    // ReLU), d f2 = decoder u2_grad (after its ReLU). Both are final when this runs.
    Clash26DecoderActivations* da = (Clash26DecoderActivations*)a->dec_act;
    int B = (int)grad.shape[0];
    int H = ew->hidden;
    int r1 = B * C26_SP1;
    int r2 = B * C26_SP2;
    int r3 = B * C26_SP3;

    c26_relu_bwd_inplace<<<c26_grid((int64_t)B * H), BLOCK_SIZE, 0, stream>>>(
        grad.data, a->out.data, (int64_t)B * H);
    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);
    Prec grad_concat = {.data = a->concat.data, .shape = {B, C26_CONCAT}};
    puf_mm_nn(&grad, &ew->proj_w, &grad_concat, stream);
    c26_slice_conv_grad<<<c26_grid((int64_t)B * C26_CONV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->f3_grad.data, grad_concat.data, B);

    // Stage 3 backward (PW3 + stride-2 DW3), + f2 skip grad from the decoder
    c26_relu_bwd_inplace<<<c26_grid((int64_t)r3 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f3_grad.data, a->f3.data, (int64_t)r3 * C26_CH);
    Prec f3g = {.data = a->f3_grad.data, .shape = {r3, C26_CH}};
    Prec f3_dw = {.data = a->f3_dw.data, .shape = {r3, C26_CH}};
    Prec f3_dwg = {.data = a->f3_dw_grad.data, .shape = {r3, C26_CH}};
    puf_mm_tn(&f3g, &f3_dw, &a->c3_pw_wgrad, stream);
    puf_mm_nn(&f3g, &ew->c3_pw_w, &f3_dwg, stream);
    c26_launch_dw3x3_bwd_w(a->f3_dw_grad.data, a->f2.data, a->dw_part.data, a->c3_dw_wgrad.data,
        B, C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, stream);
    c26_dw3x3_bwd_in<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f3_dw_grad.data, ew->c3_dw_w.data, da->u2_grad.data, a->f2_grad.data,
        B, C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2);

    // Stage 2 backward (PW2 16->32 + stride-2 DW2 at 16ch), + f1 skip grad from the decoder
    c26_relu_bwd_inplace<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->f2_grad.data, a->f2.data, (int64_t)r2 * C26_CH);
    Prec f2g = {.data = a->f2_grad.data, .shape = {r2, C26_CH}};
    Prec f2_dw = {.data = a->f2_dw.data, .shape = {r2, C26_C1}};
    Prec f2_dwg = {.data = a->f2_dw_grad.data, .shape = {r2, C26_C1}};
    puf_mm_tn(&f2g, &f2_dw, &a->c2_pw_wgrad, stream);
    puf_mm_nn(&f2g, &ew->c2_pw_w, &f2_dwg, stream);
    c26_launch_dw3x3_bwd_w(a->f2_dw_grad.data, a->f1.data, a->dw_part.data, a->c2_dw_wgrad.data,
        B, C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, stream);
    c26_dw3x3_bwd_in<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f2_dw_grad.data, ew->c2_dw_w.data, da->h1_grad.data, a->f1_grad.data,
        B, C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2);

    // Stage 1 backward (DW1 with residual + PW0), 16 channels
    c26_relu_bwd_inplace<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f1_grad.data, a->f1.data, (int64_t)r1 * C26_C1);
    c26_launch_dw3x3_bwd_w(a->f1_grad.data, a->f0.data, a->dw_part.data, a->c1_dw_wgrad.data,
        B, C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, stream);
    c26_dw3x3_bwd_in<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f1_grad.data, ew->c1_dw_w.data, a->f1_grad.data, a->f0_grad.data,
        B, C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1);
    c26_relu_bwd_inplace<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->f0_grad.data, a->f0.data, (int64_t)r1 * C26_C1);
    Prec f0g = {.data = a->f0_grad.data, .shape = {r1, C26_C1}};
    Prec st = {.data = a->stem_in.data, .shape = {r1, C26_STEM_IC}};
    puf_mm_tn(&f0g, &st, &a->c1_pw_wgrad, stream);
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
}

static void clash26_encoder_reg_train(
        void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    int64_t r1 = (int64_t)B_TT * C26_SP1;
    int64_t r2 = (int64_t)B_TT * C26_SP2;
    int64_t r3 = (int64_t)B_TT * C26_SP3;
    a->stem_in      = {.shape = {r1, C26_STEM_IC}};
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
    a->dw_part      = {.shape = {C26_DW_CHUNKS * C26_CH * 9}};

    a->c1_pw_wgrad = {.shape = {C26_C1, C26_STEM_IC}};
    a->c1_dw_wgrad = {.shape = {C26_C1, 9}};
    a->c2_dw_wgrad = {.shape = {C26_C1, 9}};
    a->c2_pw_wgrad = {.shape = {C26_CH, C26_C1}};
    a->c3_dw_wgrad = {.shape = {C26_CH, 9}};
    a->c3_pw_wgrad = {.shape = {C26_CH, C26_CH}};
    a->proj_wgrad  = {.shape = {ew->hidden, C26_CONCAT}};

    alloc_register(acts, &a->stem_in);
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
}

static void clash26_encoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    Clash26EncoderWeights* ew = (Clash26EncoderWeights*)w;
    Clash26EncoderActivations* a = (Clash26EncoderActivations*)activations;
    int64_t r1 = (int64_t)B * C26_SP1;
    int64_t r2 = (int64_t)B * C26_SP2;
    int64_t r3 = (int64_t)B * C26_SP3;
    a->stem_in = {.shape = {r1, C26_STEM_IC}};
    a->f0      = {.shape = {r1, C26_C1}};
    a->f1      = {.shape = {r1, C26_C1}};
    a->f2_dw   = {.shape = {r2, C26_C1}};
    a->f2      = {.shape = {r2, C26_CH}};
    a->f3_dw   = {.shape = {r3, C26_CH}};
    a->f3      = {.shape = {r3, C26_CH}};
    a->concat  = {.shape = {B, C26_CONCAT}};
    a->out     = {.shape = {B, ew->hidden}};
    alloc_register(alloc, &a->stem_in);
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
    int r1 = B * C26_SP1;
    int r2 = B * C26_SP2;
    if (a->saved_h.data) {
        puf_copy(&a->saved_h, &input, stream);
    }
    puf_mm(&input, &dw->seed_w, &a->seed, stream);

    // 8x5 -> 16x9 (+ f2 skip), 32 channels, 3x3 refinement
    c26_upsample2x_skip_relu<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->u2.data, a->seed.data, C26_SEED_OUT, a->enc_act->f2.data,
        B, C26_H2, C26_W2, C26_W3, C26_CH);
    c26_dw3x3_fwd<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->u2.data, dw->dec2_dw_w.data, a->u2_dw.data,
        B, C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, 0, 0);
    Prec u2_dw = {.data = a->u2_dw.data, .shape = {r2, C26_CH}};
    Prec h2 = {.data = a->h2.data, .shape = {r2, C26_CH}};
    puf_mm(&u2_dw, &dw->dec2_pw_w, &h2, stream);
    c26_add_relu_inplace<<<c26_grid((int64_t)r2 * C26_CH), BLOCK_SIZE, 0, stream>>>(
        a->h2.data, a->u2.data, (int64_t)r2 * C26_CH);
    Prec h2_16 = {.data = a->h2_16.data, .shape = {r2, C26_C1}};
    puf_mm(&h2, &dw->dec_proj_w, &h2_16, stream);

    // 16x9 -> 32x18: h1 = ReLU(Upsample2x(h2_16) + f1), 16 channels, straight to the pointer
    c26_upsample2x_skip_relu<<<c26_grid((int64_t)r1 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->h1.data, a->h2_16.data, C26_SP2 * C26_C1, a->enc_act->f1.data,
        B, C26_H1, C26_W1, C26_W2, C26_C1);

    c26_dec_pointer_fwd<<<c26_grid(r1), BLOCK_SIZE, 0, stream>>>(
        a->out.data, a->seed.data, a->h1.data, a->mb_actions, B);
    return a->out;
}

static Prec clash26_decoder_backward(
        void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    (void)grad_logstd;
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int B = (int)a->saved_h.shape[0];
    int r1 = B * C26_SP1;
    int r2 = B * C26_SP2;
    int64_t n1 = (int64_t)r1 * C26_C1;
    int64_t n2 = (int64_t)r2 * C26_CH;

    // Pointer -> h1_grad, through h1's ReLU. The encoder reads h1_grad as the f1 skip grad.
    c26_dec_pointer_bwd_h1<<<c26_grid(n1), BLOCK_SIZE, 0, stream>>>(
        a->h1_grad.data, grad_logits.data, a->seed.data, a->mb_actions, B);
    c26_relu_bwd_inplace<<<c26_grid(n1), BLOCK_SIZE, 0, stream>>>(
        a->h1_grad.data, a->h1.data, n1);

    // Upsample transpose -> h2_16_grad (16x9x16), then dec_proj (32 -> 16)
    c26_downsample2x_sum<<<c26_grid((int64_t)r2 * C26_C1), BLOCK_SIZE, 0, stream>>>(
        a->h2_16_grad.data, C26_SP2 * C26_C1, a->h1_grad.data,
        B, C26_H1, C26_W1, C26_H2, C26_W2, C26_C1);
    Prec h16g = {.data = a->h2_16_grad.data, .shape = {r2, C26_C1}};
    Prec h2 = {.data = a->h2.data, .shape = {r2, C26_CH}};
    Prec h2g = {.data = a->h2_grad.data, .shape = {r2, C26_CH}};
    puf_mm_tn(&h16g, &h2, &a->dec_proj_wgrad, stream);
    puf_mm_nn(&h16g, &dw->dec_proj_w, &h2g, stream);

    // 16x9 refinement backward: h2 = ReLU(PW(DW(u2)) + u2)
    c26_relu_bwd_inplace<<<c26_grid(n2), BLOCK_SIZE, 0, stream>>>(
        a->h2_grad.data, a->h2.data, n2);
    Prec u2_dw = {.data = a->u2_dw.data, .shape = {r2, C26_CH}};
    Prec u2_dwg = {.data = a->u2_dw_grad.data, .shape = {r2, C26_CH}};
    puf_mm_tn(&h2g, &u2_dw, &a->dec2_pw_wgrad, stream);
    puf_mm_nn(&h2g, &dw->dec2_pw_w, &u2_dwg, stream);
    c26_launch_dw3x3_bwd_w(a->u2_dw_grad.data, a->u2.data, a->dw_part.data, a->dec2_dw_wgrad.data,
        B, C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, stream);
    c26_dw3x3_bwd_in<<<c26_grid(n2), BLOCK_SIZE, 0, stream>>>(
        a->u2_dw_grad.data, dw->dec2_dw_w.data, a->h2_grad.data, a->u2_grad.data,
        B, C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1);
    // Through u2's ReLU. The encoder reads u2_grad as the f2 skip grad.
    c26_relu_bwd_inplace<<<c26_grid(n2), BLOCK_SIZE, 0, stream>>>(
        a->u2_grad.data, a->u2.data, n2);

    // grad_seed (B, 1351): s0 (0..1279), slot_keys (1280..1343), card + value (1344..1350)
    c26_downsample2x_sum<<<c26_grid((int64_t)B * C26_CONV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->grad_seed.data, C26_SEED_OUT, a->u2_grad.data,
        B, C26_H2, C26_W2, C26_H3, C26_W3, C26_CH);
    c26_dec_grad_slot_keys<<<c26_grid((int64_t)B * C26_DEC_KEYS), BLOCK_SIZE, 0, stream>>>(
        a->grad_seed.data, grad_logits.data, a->h1.data, a->mb_actions, B);
    c26_dec_grad_seed_tail<<<c26_grid((int64_t)B * (C26_CARD_N + 1)), BLOCK_SIZE, 0, stream>>>(
        a->grad_seed.data, grad_logits.data, grad_value.data, B);

    puf_mm_tn(&a->grad_seed, &a->saved_h, &a->seed_wgrad, stream);
    puf_mm_nn(&a->grad_seed, &dw->seed_w, &a->grad_h, stream);
    return a->grad_h;
}

static void clash26_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    Clash26DecoderWeights* dw = (Clash26DecoderWeights*)w;
    puf_kaiming_init(&dw->seed_w,     0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec2_dw_w,  0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec2_pw_w,  0.5f, (*seed)++, stream);
    puf_kaiming_init(&dw->dec_proj_w, 0.5f, (*seed)++, stream);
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
    a->h1            = {.shape = {r1, C26_C1}};
    a->h1_grad       = {.shape = {r1, C26_C1}};
    a->out           = {.shape = {B_TT, C26_DEC_OUT}};
    a->dw_part       = {.shape = {C26_DW_CHUNKS * C26_CH * 9}};

    a->seed_wgrad     = {.shape = {C26_SEED_OUT, dw->base.hidden_dim}};
    a->dec2_dw_wgrad  = {.shape = {C26_CH, 9}};
    a->dec2_pw_wgrad  = {.shape = {C26_CH, C26_CH}};
    a->dec_proj_wgrad = {.shape = {C26_C1, C26_CH}};

    alloc_register(acts, &a->saved_h);
    alloc_register(acts, &a->seed);      alloc_register(acts, &a->grad_seed);
    alloc_register(acts, &a->grad_h);
    alloc_register(acts, &a->u2);        alloc_register(acts, &a->u2_grad);
    alloc_register(acts, &a->u2_dw);     alloc_register(acts, &a->u2_dw_grad);
    alloc_register(acts, &a->h2);        alloc_register(acts, &a->h2_grad);
    alloc_register(acts, &a->h2_16);     alloc_register(acts, &a->h2_16_grad);
    alloc_register(acts, &a->h1);        alloc_register(acts, &a->h1_grad);
    alloc_register(acts, &a->out);       alloc_register(acts, &a->dw_part);

    // Same order as clash26_decoder_reg_params
    alloc_register(grads, &a->seed_wgrad);
    alloc_register(grads, &a->dec2_dw_wgrad);
    alloc_register(grads, &a->dec2_pw_wgrad);
    alloc_register(grads, &a->dec_proj_wgrad);
}

static void clash26_decoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    (void)w;
    Clash26DecoderActivations* a = (Clash26DecoderActivations*)activations;
    int64_t r1 = (int64_t)B * C26_SP1;
    int64_t r2 = (int64_t)B * C26_SP2;
    a->seed  = {.shape = {B, C26_SEED_OUT}};
    a->u2    = {.shape = {r2, C26_CH}};
    a->u2_dw = {.shape = {r2, C26_CH}};
    a->h2    = {.shape = {r2, C26_CH}};
    a->h2_16 = {.shape = {r2, C26_C1}};
    a->h1    = {.shape = {r1, C26_C1}};
    a->out   = {.shape = {B, C26_DEC_OUT}};
    alloc_register(alloc, &a->seed);
    alloc_register(alloc, &a->u2);    alloc_register(alloc, &a->u2_dw); alloc_register(alloc, &a->h2);
    alloc_register(alloc, &a->h2_16); alloc_register(alloc, &a->h1);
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
