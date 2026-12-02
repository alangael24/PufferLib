// Exhaustive GPU numerical parity verification for Clash26 v6.0 MAX Phase-2 Mega-Fused CUDA kernels.
// Compares every fused SMEM/warp/vectorized kernel directly against exact unfused CPU reference!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef PRECISION_FLOAT
typedef float precision_t;
#define to_float(x) (x)
#define from_float(x) (x)
#else
typedef __nv_bfloat16 precision_t;
#define to_float(x) __bfloat162float(x)
#define from_float(x) __float2bfloat16(x)
#endif

#define BLOCK_SIZE 256

// Minimal stubs so we can include ocean/clash26/clash26.cu directly and test its exact kernels!
struct Prec { precision_t* data; int64_t shape[8]; };
struct Float { float* data; int64_t shape[8]; };
struct Allocator { int dummy; };
struct Encoder {
    Prec (*forward)(void*, void*, Prec, cudaStream_t);
    void (*backward)(void*, void*, Prec, cudaStream_t);
    void (*init_weights)(void*, uint64_t*, cudaStream_t);
    void (*reg_params)(void*, Allocator*);
    void (*reg_train)(void*, void*, Allocator*, Allocator*, int);
    void (*reg_rollout)(void*, void*, Allocator*, int);
    void* (*create_weights)(void*);
    int in_dim, out_dim, activation_size;
};
struct DecoderWeights { int hidden_dim, output_dim; bool continuous; };
struct Decoder {
    Prec (*forward)(void*, void*, Prec, cudaStream_t);
    Prec (*backward)(void*, void*, Float, Float, Float, cudaStream_t);
    void (*init_weights)(void*, uint64_t*, cudaStream_t);
    void (*reg_params)(void*, Allocator*);
    void (*reg_train)(void*, void*, Allocator*, Allocator*, int);
    void (*reg_rollout)(void*, void*, Allocator*, int);
    void* (*create_weights)(void*);
    int hidden_dim, output_dim; bool continuous; int activation_size;
};
static cudaStream_t g_dw_stream = 0;
static cudaEvent_t g_main_ready = 0;
static inline void alloc_register(Allocator*, Prec*) {}
static inline void alloc_register(Allocator*, Float*) {}
static inline void puf_copy(Prec*, Prec*, cudaStream_t) {}
static inline void puf_mm(Prec*, Prec*, Prec*, cudaStream_t) {}
static inline void puf_mm_tn(Prec*, Prec*, Prec*, cudaStream_t) {}
static inline void puf_mm_nn(Prec*, Prec*, Prec*, cudaStream_t) {}
static inline void puf_mm_tn_async_after(Prec*, Prec*, Prec*, cudaStream_t) {}
static inline void puf_dw_join(cudaStream_t) {}
static inline void puf_kaiming_init(Prec*, float, uint64_t, cudaStream_t) {}
static inline void puf_normal_init(Prec*, float, uint64_t, cudaStream_t) {}

#include "clash26.cu"

static float randf(unsigned int* rng) {
    return ((float)(rand_r(rng) % 2001) / 1000.0f - 1.0f);
}

static std::vector<precision_t> to_prec(const std::vector<float>& v) {
    std::vector<precision_t> o(v.size());
    for (size_t i = 0; i < v.size(); i++) o[i] = from_float(v[i]);
    return o;
}

static std::vector<float> from_prec(const std::vector<precision_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); i++) o[i] = to_float(v[i]);
    return o;
}

static float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

template<int IH, int IW, int OH, int OW, int C, int STRIDE, int ADD_RESID, int DO_RELU, int RELU_SRC, int SELF_RESID, int MASK_RELU>
static void test_dw3x3(const char* name, int B, unsigned int* rng) {
    std::vector<float> h_src(B * IH * IW * C), h_w(C * 9), h_gout(B * OH * OW * C), h_resg(B * IH * IW * C);
    for (auto& x : h_src) x = randf(rng) * 0.5f; // includes negatives to test RELU_SRC & MASK_RELU!
    for (auto& x : h_w) x = randf(rng) * 0.5f;
    for (auto& x : h_gout) x = randf(rng) * 0.5f;
    for (auto& x : h_resg) x = randf(rng) * 0.5f;
    auto p_src = to_prec(h_src), p_w = to_prec(h_w), p_gout = to_prec(h_gout), p_resg = to_prec(h_resg);
    h_src = from_prec(p_src); h_w = from_prec(p_w); h_gout = from_prec(p_gout); h_resg = from_prec(p_resg);

    precision_t *d_src, *d_w, *d_dst, *d_gout, *d_resg, *d_gin, *d_wg;
    float* d_part;
    cudaMalloc(&d_src, p_src.size() * sizeof(precision_t));
    cudaMalloc(&d_w, p_w.size() * sizeof(precision_t));
    cudaMalloc(&d_dst, B * OH * OW * C * sizeof(precision_t));
    cudaMalloc(&d_gout, p_gout.size() * sizeof(precision_t));
    cudaMalloc(&d_resg, p_resg.size() * sizeof(precision_t));
    cudaMalloc(&d_gin, B * IH * IW * C * sizeof(precision_t));
    cudaMalloc(&d_wg, C * 9 * sizeof(precision_t));
    cudaMalloc(&d_part, C26_DW_PART_STRIDE * sizeof(float));
    cudaMemcpy(d_src, p_src.data(), p_src.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, p_w.data(), p_w.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gout, p_gout.data(), p_gout.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_resg, p_resg.data(), p_resg.size() * sizeof(precision_t), cudaMemcpyHostToDevice);

    c26_launch_dw3x3_fwd<IH, IW, OH, OW, C, STRIDE, ADD_RESID, DO_RELU, RELU_SRC>(d_src, d_w, d_dst, B, 0);
    c26_launch_dw3x3_bwd_in<IH, IW, OH, OW, C, STRIDE, SELF_RESID, MASK_RELU>(
        d_gout, d_w, SELF_RESID ? NULL : d_resg, d_src, d_gin, B, 0);
    c26_launch_dw3x3_bwd_w<IH, IW, OH, OW, C, STRIDE, RELU_SRC>(d_gout, d_src, d_part, d_wg, B, 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<precision_t> po_dst(B * OH * OW * C), po_gin(B * IH * IW * C), po_wg(C * 9);
    cudaMemcpy(po_dst.data(), d_dst, po_dst.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(po_gin.data(), d_gin, po_gin.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(po_wg.data(), d_wg, po_wg.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);

    // Exact unfused CPU reference
    std::vector<float> h_src_eff = h_src;
    if (RELU_SRC) for (auto& x : h_src_eff) if (x < 0.0f) x = 0.0f;
    std::vector<float> r_dst(B * OH * OW * C, 0.0f), r_gin(B * IH * IW * C, 0.0f), r_wg(C * 9, 0.0f);
    for (int b = 0; b < B; b++) {
        for (int oh = 0; oh < OH; oh++) for (int ow = 0; ow < OW; ow++) for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int kh = 0; kh < 3; kh++) for (int kw = 0; kw < 3; kw++) {
                int ih = oh * STRIDE + kh - 1, iw = ow * STRIDE + kw - 1;
                if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                    s += h_src_eff[((b * IH + ih) * IW + iw) * C + c] * h_w[c * 9 + kh * 3 + kw];
                    r_wg[c * 9 + kh * 3 + kw] += h_gout[((b * OH + oh) * OW + ow) * C + c] * h_src_eff[((b * IH + ih) * IW + iw) * C + c];
                }
            }
            if (ADD_RESID) s += h_src_eff[((b * IH + oh) * IW + ow) * C + c];
            if (DO_RELU && s < 0.0f) s = 0.0f;
            r_dst[((b * OH + oh) * OW + ow) * C + c] = to_float(from_float(s));
        }
        for (int ih = 0; ih < IH; ih++) for (int iw = 0; iw < IW; iw++) for (int c = 0; c < C; c++) {
            int idx = ((b * IH + ih) * IW + iw) * C + c;
            float s = SELF_RESID ? h_gout[idx] : h_resg[idx];
            for (int kh = 0; kh < 3; kh++) {
                int th = ih + 1 - kh;
                if (STRIDE == 2 && (th & 1)) continue;
                int oh = (STRIDE == 2) ? (th >> 1) : th;
                if (oh < 0 || oh >= OH) continue;
                for (int kw = 0; kw < 3; kw++) {
                    int tw = iw + 1 - kw;
                    if (STRIDE == 2 && (tw & 1)) continue;
                    int ow = (STRIDE == 2) ? (tw >> 1) : tw;
                    if (ow < 0 || ow >= OW) continue;
                    s += h_gout[((b * OH + oh) * OW + ow) * C + c] * h_w[c * 9 + kh * 3 + kw];
                }
            }
            if (MASK_RELU && h_src[idx] <= 0.0f) s = 0.0f;
            r_gin[idx] = to_float(from_float(s));
        }
    }
    for (auto& x : r_wg) x = to_float(from_float(x));

    float df = max_diff(from_prec(po_dst), r_dst);
    float di = max_diff(from_prec(po_gin), r_gin);
    float dw = max_diff(from_prec(po_wg), r_wg);
#ifdef PRECISION_FLOAT
    float tol = 1e-4f, tol_w = 1e-3f;
#else
    float tol = 1e-2f, tol_w = 0.5f;
#endif
    printf("  DW3x3 %-10s: fwd=%.2e  bwd_in=%.2e  bwd_w=%.2e\n", name, df, di, dw);
    assert(df <= tol && di <= tol && dw <= tol_w);
    cudaFree(d_src); cudaFree(d_w); cudaFree(d_dst); cudaFree(d_gout);
    cudaFree(d_resg); cudaFree(d_gin); cudaFree(d_wg); cudaFree(d_part);
}

int main() {
    cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming);
    unsigned int rng = 42;
    int B = 17;
    int obs_size = 5411;

    // 1. Test ALL 5 DW3x3 layers with their exact Phase-2 fused flags!
    test_dw3x3<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1, 1, 1, 1>("c1_dw",   B, &rng);
    test_dw3x3<C26_H1, C26_W1, C26_H2, C26_W2, C26_C1, 2, 0, 0, 0, 0, 1>("c2_dw",   B, &rng);
    test_dw3x3<C26_H2, C26_W2, C26_H3, C26_W3, C26_CH, 2, 0, 0, 1, 0, 1>("c3_dw",   B, &rng);
    test_dw3x3<C26_H2, C26_W2, C26_H2, C26_W2, C26_CH, 1, 0, 0, 0, 0, 1>("dec2_dw", B, &rng);
    test_dw3x3<C26_H1, C26_W1, C26_H1, C26_W1, C26_C1, 1, 1, 1, 0, 1, 1>("dec1_dw", B, &rng);

    // 2. Test Rollout Mega-Kernel (upsample2x + dec1_dw + 4-slot pointer) vs unfused 3-step CPU ref!
    {
        std::vector<float> h_seed(B * C26_SEED_OUT), h_h216(B * C26_SP2 * C26_C1), h_f1(B * C26_SP1 * C26_C1), h_w(C26_C1 * 9);
        for (auto& x : h_seed) x = randf(&rng) * 0.5f;
        for (auto& x : h_h216) x = randf(&rng) * 0.5f;
        for (auto& x : h_f1)   x = randf(&rng) * 0.5f;
        for (auto& x : h_w)    x = randf(&rng) * 0.5f;
        auto p_seed = to_prec(h_seed), p_h216 = to_prec(h_h216), p_f1 = to_prec(h_f1), p_w = to_prec(h_w);
        h_seed = from_prec(p_seed); h_h216 = from_prec(p_h216); h_f1 = from_prec(p_f1); h_w = from_prec(p_w);

        precision_t *d_out, *d_seed, *d_h216, *d_f1, *d_w;
        cudaMalloc(&d_out, B * C26_DEC_OUT * sizeof(precision_t));
        cudaMalloc(&d_seed, p_seed.size() * sizeof(precision_t));
        cudaMalloc(&d_h216, p_h216.size() * sizeof(precision_t));
        cudaMalloc(&d_f1, p_f1.size() * sizeof(precision_t));
        cudaMalloc(&d_w, p_w.size() * sizeof(precision_t));
        cudaMemcpy(d_seed, p_seed.data(), p_seed.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_h216, p_h216.data(), p_h216.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_f1, p_f1.data(), p_f1.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, p_w.data(), p_w.size() * sizeof(precision_t), cudaMemcpyHostToDevice);

        c26_dec_fine_fused_rollout<<<dim3(B, 4), 256>>>(d_out, d_seed, d_h216, d_f1, d_w);
        assert(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<precision_t> po_out(B * C26_DEC_OUT);
        cudaMemcpy(po_out.data(), d_out, po_out.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);

        // Unfused 3-step CPU reference (exact precision_t staging!)
        std::vector<float> r_out(B * C26_DEC_OUT, 0.0f);
        for (int b = 0; b < B; b++) {
            for (int j = 0; j < C26_CARD_N; j++) r_out[b * C26_DEC_OUT + j] = h_seed[b * C26_SEED_OUT + C26_CONV_FLAT + C26_DEC_KEYS + j];
            r_out[b * C26_DEC_OUT + C26_DEC_OUT - 1] = h_seed[b * C26_SEED_OUT + C26_CONV_FLAT + C26_DEC_KEYS + C26_CARD_N];
            std::vector<float> h1pre(C26_SP1 * C26_C1, 0.0f), h1(C26_SP1 * C26_C1, 0.0f);
            for (int r = 0; r < C26_H1; r++) for (int c = 0; c < C26_W1; c++) for (int ch = 0; ch < C26_C1; ch++) {
                float v = h_h216[(b * C26_SP2 + (r >> 1) * C26_W2 + (c >> 1)) * C26_C1 + ch]
                        + h_f1[(b * C26_SP1 + r * C26_W1 + c) * C26_C1 + ch];
                h1pre[(r * C26_W1 + c) * C26_C1 + ch] = to_float(from_float(v > 0.0f ? v : 0.0f));
            }
            for (int r = 0; r < C26_H1; r++) for (int c = 0; c < C26_W1; c++) for (int ch = 0; ch < C26_C1; ch++) {
                float s = 0.0f;
                for (int kh = 0; kh < 3; kh++) for (int kw = 0; kw < 3; kw++) {
                    int ih = r + kh - 1, iw = c + kw - 1;
                    if (ih >= 0 && ih < C26_H1 && iw >= 0 && iw < C26_W1)
                        s += h1pre[(ih * C26_W1 + iw) * C26_C1 + ch] * h_w[ch * 9 + kh * 3 + kw];
                }
                s += h1pre[(r * C26_W1 + c) * C26_C1 + ch];
                if (s < 0.0f) s = 0.0f;
                h1[(r * C26_W1 + c) * C26_C1 + ch] = to_float(from_float(s));
            }
            for (int s = 0; s < 4; s++) for (int sp = 0; sp < C26_SP1; sp++) {
                float dot = 0.0f;
                for (int k = 0; k < C26_C1; k++) dot += h1[sp * C26_C1 + k] * h_seed[b * C26_SEED_OUT + C26_CONV_FLAT + s * C26_C1 + k];
                r_out[b * C26_DEC_OUT + C26_CARD_N + s * C26_SP1 + sp] = to_float(from_float(dot * C26_KEY_SCALE));
            }
        }
        float dm = max_diff(from_prec(po_out), r_out);
        printf("  rollout_mega: out=%.2e\n", dm);
        assert(dm <= 1e-2f);
        cudaFree(d_out); cudaFree(d_seed); cudaFree(d_h216); cudaFree(d_f1); cudaFree(d_w);
    }

    // 3. Test fused pointer_bwd_h1_relu + concat(ReLU f3) + slice_conv_grad_relu + upsample(RELU_SKIP=1)
    {
        std::vector<float> h_seed(B * C26_SEED_OUT), h_h1(B * 576 * C26_C1), h_gl(B * C26_MASK_SIZE), h_act(B * 2);
        for (auto& x : h_seed) x = randf(&rng) * 0.5f;
        for (auto& x : h_h1)   x = randf(&rng) * 0.5f; // includes <= 0!
        for (auto& x : h_gl)   x = randf(&rng) * 0.5f;
        for (int b = 0; b < B; b++) { h_act[b * 2] = (float)(b % 6); h_act[b * 2 + 1] = 10.0f; }
        auto p_seed = to_prec(h_seed), p_h1 = to_prec(h_h1);
        h_seed = from_prec(p_seed); h_h1 = from_prec(p_h1);

        precision_t *d_seed, *d_h1, *d_h1g;
        float *d_gl, *d_act;
        cudaMalloc(&d_seed, p_seed.size() * sizeof(precision_t));
        cudaMalloc(&d_h1, p_h1.size() * sizeof(precision_t));
        cudaMalloc(&d_h1g, p_h1.size() * sizeof(precision_t));
        cudaMalloc(&d_gl, h_gl.size() * sizeof(float));
        cudaMalloc(&d_act, h_act.size() * sizeof(float));
        cudaMemcpy(d_seed, p_seed.data(), p_seed.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_h1, p_h1.data(), p_h1.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gl, h_gl.data(), h_gl.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice);

        c26_dec_pointer_bwd_h1_relu<<<dim3(B, 4), 256>>>(d_h1g, d_gl, d_seed, d_h1, d_act, B);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<precision_t> po_h1g(p_h1.size());
        cudaMemcpy(po_h1g.data(), d_h1g, po_h1g.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);

        std::vector<float> r_h1g(p_h1.size(), 0.0f);
        for (int b = 0; b < B; b++) {
            int ca = (int)h_act[b * 2];
            if (ca >= 1 && ca <= 4) {
                int s = ca - 1;
                for (int sp = 0; sp < 576; sp++) for (int k = 0; k < C26_C1; k++) {
                    int idx = (b * 576 + sp) * C26_C1 + k;
                    if (h_h1[idx] > 0.0f) {
                        float gl = h_gl[b * C26_MASK_SIZE + C26_CARD_N + sp];
                        float kv = h_seed[b * C26_SEED_OUT + C26_CONV_FLAT + s * C26_C1 + k];
                        r_h1g[idx] = to_float(from_float(gl * kv * C26_KEY_SCALE));
                    }
                }
            }
        }
        float dh = max_diff(from_prec(po_h1g), r_h1g);
        printf("  ptr_bwd_relu: bwd_h1=%.2e\n", dh);
        assert(dh <= 1e-2f);
        cudaFree(d_seed); cudaFree(d_h1); cudaFree(d_h1g); cudaFree(d_gl); cudaFree(d_act);
    }

    // 4. Test concat(ReLU f3) + slice_conv_grad_relu + upsample(RELU_SKIP=1)
    {
        std::vector<float> h_f3(B * C26_CONV_FLAT), h_obs(B * obs_size), h_cg(B * C26_CONCAT);
        std::vector<float> h_c(B * C26_SEED_OUT), h_f2(B * C26_SP2 * C26_CH);
        for (auto& x : h_f3)  x = randf(&rng);
        for (auto& x : h_obs) x = randf(&rng);
        for (auto& x : h_cg)  x = randf(&rng);
        for (auto& x : h_c)   x = randf(&rng);
        for (auto& x : h_f2)  x = randf(&rng);
        auto p_f3 = to_prec(h_f3), p_obs = to_prec(h_obs), p_cg = to_prec(h_cg), p_c = to_prec(h_c), p_f2 = to_prec(h_f2);
        h_f3 = from_prec(p_f3); h_obs = from_prec(p_obs); h_cg = from_prec(p_cg); h_c = from_prec(p_c); h_f2 = from_prec(p_f2);

        precision_t *d_f3, *d_obs, *d_cat, *d_cg, *d_f3g, *d_c, *d_f2, *d_u2;
        cudaMalloc(&d_f3, p_f3.size() * sizeof(precision_t));
        cudaMalloc(&d_obs, p_obs.size() * sizeof(precision_t));
        cudaMalloc(&d_cat, B * C26_CONCAT * sizeof(precision_t));
        cudaMalloc(&d_cg, p_cg.size() * sizeof(precision_t));
        cudaMalloc(&d_f3g, p_f3.size() * sizeof(precision_t));
        cudaMalloc(&d_c, p_c.size() * sizeof(precision_t));
        cudaMalloc(&d_f2, p_f2.size() * sizeof(precision_t));
        cudaMalloc(&d_u2, p_f2.size() * sizeof(precision_t));
        cudaMemcpy(d_f3, p_f3.data(), p_f3.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_obs, p_obs.data(), p_obs.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cg, p_cg.data(), p_cg.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_c, p_c.data(), p_c.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_f2, p_f2.data(), p_f2.size() * sizeof(precision_t), cudaMemcpyHostToDevice);

        c26_concat_obs_kernel<<<B, 256>>>(d_cat, d_f3, d_obs, B, obs_size);
        c26_slice_conv_grad_relu<<<B, 256>>>(d_f3g, d_cg, d_f3, B);
        c26_launch_upsample2x_skip_relu<C26_H2, C26_W2, C26_W3, C26_CH, 1>(d_u2, d_c, C26_SEED_OUT, d_f2, B, 0);
        assert(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<precision_t> po_cat(B * C26_CONCAT), po_f3g(p_f3.size()), po_u2(p_f2.size());
        cudaMemcpy(po_cat.data(), d_cat, po_cat.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(po_f3g.data(), d_f3g, po_f3g.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(po_u2.data(), d_u2, po_u2.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);

        std::vector<float> r_cat(B * C26_CONCAT), r_f3g(p_f3.size()), r_u2(p_f2.size());
        for (int b = 0; b < B; b++) {
            for (int c = 0; c < C26_CONCAT; c++) {
                if (c < C26_CONV_FLAT) r_cat[b * C26_CONCAT + c] = h_f3[b * C26_CONV_FLAT + c] > 0.0f ? h_f3[b * C26_CONV_FLAT + c] : 0.0f;
                else if (c < C26_CONV_FLAT + C26_GRID_OFF) r_cat[b * C26_CONCAT + c] = h_obs[b * obs_size + (c - C26_CONV_FLAT)];
                else r_cat[b * C26_CONCAT + c] = h_obs[b * obs_size + C26_GRID_END + (c - C26_CONV_FLAT - C26_GRID_OFF)];
            }
            for (int c = 0; c < C26_CONV_FLAT; c++) {
                r_f3g[b * C26_CONV_FLAT + c] = h_f3[b * C26_CONV_FLAT + c] > 0.0f ? h_cg[b * C26_CONCAT + c] : 0.0f;
            }
            for (int r = 0; r < C26_H2; r++) for (int c = 0; c < C26_W2; c++) for (int ch = 0; ch < C26_CH; ch++) {
                float sk = h_f2[((b * C26_H2 + r) * C26_W2 + c) * C26_CH + ch];
                if (sk < 0.0f) sk = 0.0f;
                float v = h_c[b * C26_SEED_OUT + ((r >> 1) * C26_W3 + (c >> 1)) * C26_CH + ch] + sk;
                r_u2[((b * C26_H2 + r) * C26_W2 + c) * C26_CH + ch] = to_float(from_float(v > 0.0f ? v : 0.0f));
            }
        }
        float dc = max_diff(from_prec(po_cat), r_cat);
        float ds = max_diff(from_prec(po_f3g), r_f3g);
        float du = max_diff(from_prec(po_u2), r_u2);
        printf("  f3+u2 fused:  concat=%.2e  slice_relu=%.2e  up_reluskip=%.2e\n", dc, ds, du);
        assert(dc == 0.0f && ds == 0.0f && du <= 1e-2f);
        cudaFree(d_f3); cudaFree(d_obs); cudaFree(d_cat); cudaFree(d_cg);
        cudaFree(d_f3g); cudaFree(d_c); cudaFree(d_f2); cudaFree(d_u2);
    }

    printf("ALL PHASE-2 MEGA-FUSED CUDA KERNEL PARITY CHECKS PASSED!\n");
    return 0;
}
