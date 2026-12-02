#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>

const char* __asan_default_options(void) { return "detect_leaks=0"; }

// File format: flat fp32 tensors.
typedef struct Weights {
    float* data;
    int size;
    int idx;
} Weights;

Weights* load_weights(const char* filename) {
    FILE* file = fopen(filename, "rb");
    if (!file) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    rewind(file);
    size_t num_weights = file_size / sizeof(float);
    // +7 pad so 8-float-aligned bf16 reads never go past the buffer.
    Weights* weights = calloc(1, sizeof(Weights) + (num_weights + 7)*sizeof(float));
    weights->data = (float*)(weights + 1);
    size_t read_size = fread(weights->data, sizeof(float), num_weights, file);
    fclose(file);
    if (read_size != num_weights) {
        perror("Error reading file");
    }
    weights->size = num_weights + 7;
    weights->idx = 0;
    return weights;
}

float* get_weights(Weights* weights, int num_weights) {
    float* data = &weights->data[weights->idx];
    weights->idx += num_weights;
    assert(weights->idx <= weights->size);
    return data;
}

// Advances index to next 8-float (16-byte) boundary after reading, matching
// the native backend's Allocator which aligns to 16 bytes with bf16 params.
float* get_weights_aligned(Weights* weights, int num_weights) {
    float* data = &weights->data[weights->idx];
    weights->idx += num_weights;
    weights->idx = (weights->idx + 7) & ~7;
    assert(weights->idx <= weights->size);
    return data;
}

// PufferNet implementation of PyTorch functions
// These are tested against the PyTorch implementation
void _relu(float* input, float* output, int size) {
    for (int i = 0; i < size; i++) {
        output[i] = fmaxf(0.0f, input[i]);
    }
}

float _sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void _linear(float* input, float* weights, float* bias, float* output,
        int batch_size, int input_dim, int output_dim) {
    for (int b = 0; b < batch_size; b++) {
        for (int o = 0; o < output_dim; o++) {
            float sum = 0.0f;
            for (int i = 0; i < input_dim; i++)
                sum += input[b*input_dim + i] * weights[o*input_dim + i];
            output[b*output_dim + o] = sum + bias[o];
        }
    }
}

void _conv2d(float* input, float* weights,
        float* output, int batch_size, int in_width, int in_height,
        int in_channels, int out_channels, int kernel_size, int stride) {
    int h_out = (in_height - kernel_size)/stride + 1;
    int w_out = (in_width - kernel_size)/stride + 1;
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int h = 0; h < h_out; h++) {
                for (int w = 0; w < w_out; w++) {
                    int out_adr = (
                        b*out_channels*h_out*w_out
                        + oc*h_out*w_out+ 
                        + h*w_out
                        + w
                    );
                    output[out_adr] = 0.0f;
                    for (int ic = 0; ic < in_channels; ic++) {
                        for (int kh = 0; kh < kernel_size; kh++) {
                            for (int kw = 0; kw < kernel_size; kw++) {
                                int in_adr = (
                                    b*in_channels*in_height*in_width
                                    + ic*in_height*in_width
                                    + (h*stride + kh)*in_width
                                    + (w*stride + kw)
                                );
                                int weight_adr = (
                                    oc*in_channels*kernel_size*kernel_size
                                    + ic*kernel_size*kernel_size
                                    + kh*kernel_size
                                    + kw
                                );
                                output[out_adr] += input[in_adr]*weights[weight_adr];
                            }
                        }
                    }
               }
            }
        }
    }
}

void _embedding(int* input, float* weights, float* output, int batch_size, int num_embeddings, int embedding_dim) {
    for (int b = 0; b < batch_size; b++) {
        memcpy(output + b*embedding_dim, weights + input[b]*embedding_dim, embedding_dim*sizeof(float));
    }
}

void _one_hot(int* input, int* output, int batch_size, int input_size, int num_classes) {
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < input_size; i++) {
            int in_adr = b*input_size + i;
            int out_adr = (
                b*input_size*num_classes
                + i*num_classes
                + input[in_adr]
            );
            output[out_adr] = 1;
        }
    }
}

double _randn(double mean, double std) {
    static int has_spare = 0;
    static double spare;

    if (has_spare) {
        has_spare = 0;
        return mean + std * spare;
    }

    has_spare = 1;
    double u, v, s;
    do {
        u = 2.0 * rand() / RAND_MAX - 1.0;
        v = 2.0 * rand() / RAND_MAX - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    return mean + std * (u * s);
}

void _gaussian_sample(float* input, float* log_std, float* output, int batch_size, int num_actions) {
    for (int b = 0; b < batch_size; b++) {
        // +1 skips the value head fused into the decoder output
        int in_adr = b * (num_actions + 1);
        for (int a = 0; a < num_actions; a++) {
            int out_adr = b * num_actions + a;
            float mean = input[in_adr + a];
            float std = expf(log_std[a]);
            output[out_adr] = _randn(mean, std);
        }
    }
}

// hard=1: argmax; hard=0: softmax sample. +1 on in_adr skips fused value head.
// mask is optional (batch * atn_sum); NULL means every logit is legal.
void _multidiscrete(float* input, float* output, int batch_size, int logit_sizes[],
        int num_actions, int hard, const unsigned char* mask) {
    int atn_sum = 0;
    for (int a = 0; a < num_actions; a++) {
        atn_sum += logit_sizes[a];
    }
    for (int b = 0; b < batch_size; b++) {
        int in_adr = b * (atn_sum + 1);
        int mask_adr = b * atn_sum;
        for (int a = 0; a < num_actions; a++) {
            int out_adr = b * num_actions + a;
            int n = logit_sizes[a];
            const unsigned char* head_mask = mask ? mask + mask_adr : NULL;
            output[out_adr] = 0.0f;
            int first = -1;
            for (int i = 0; i < n; i++) {
                if (!head_mask || head_mask[i]) {
                    first = i;
                    break;
                }
            }
            if (first < 0) {
                in_adr += n;
                mask_adr += n;
                continue;
            }
            if (hard) {
                // Two-stage greedy for Clash26 (577 = 1 WAIT + 576 card x tile):
                // prevents flat WAIT logit from dominating split spatial play mass at 10 elixir.
                if (n == 577 && first == 0) {
                    float max_l = input[in_adr];
                    int best_play = -1;
                    float best_play_l = -1e30f;
                    for (int i = 1; i < n; i++) {
                        if (head_mask && !head_mask[i]) {
                            continue;
                        }
                        float v = input[in_adr + i];
                        if (v > max_l) max_l = v;
                        if (v > best_play_l) {
                            best_play_l = v;
                            best_play = i;
                        }
                    }
                    if (best_play < 0) {
                        output[out_adr] = 0.0f;
                    } else {
                        float e_wait = expf(input[in_adr] - max_l);
                        float e_sum = e_wait;
                        for (int i = 1; i < n; i++) {
                            if (!head_mask || head_mask[i]) {
                                e_sum += expf(input[in_adr + i] - max_l);
                            }
                        }
                        output[out_adr] = (e_wait / e_sum >= 0.5f) ? 0.0f : (float)best_play;
                    }
                } else {
                    float max_logit = input[in_adr + first];
                    output[out_adr] = first;
                    for (int i = first + 1; i < n; i++) {
                        if (head_mask && !head_mask[i]) {
                            continue;
                        }
                        float out = input[in_adr + i];
                        if (out > max_logit) {
                            max_logit = out;
                            output[out_adr] = i;
                        }
                    }
                }
            } else {
                float max_logit = input[in_adr + first];
                for (int i = first + 1; i < n; i++) {
                    if ((!head_mask || head_mask[i]) &&
                            input[in_adr + i] > max_logit) {
                        max_logit = input[in_adr + i];
                    }
                }
                float logit_exp_sum = 0.0f;
                for (int i = 0; i < n; i++) {
                    if (!head_mask || head_mask[i]) {
                        logit_exp_sum += expf(input[in_adr + i] - max_logit);
                    }
                }
                float prob = rand() / (float)RAND_MAX;
                float logit_prob = 0.0f;
                output[out_adr] = first;
                for (int i = 0; i < n; i++) {
                    if (head_mask && !head_mask[i]) {
                        continue;
                    }
                    logit_prob += expf(input[in_adr + i] - max_logit) / logit_exp_sum;
                    if (prob < logit_prob) {
                        output[out_adr] = i;
                        break;
                    }
                }
            }
            in_adr += n;
            mask_adr += n;
        }
    }
}

void _max_dim1(float* input, float* output, int batch_size, int seq_len, int feature_dim) {
    for (int b = 0; b < batch_size; b++) {
        for (int f = 0; f < feature_dim; f++) {
            float max_val = input[b*seq_len*feature_dim + f];
            for (int s = 1; s < seq_len; s++) {
                float val = input[b*seq_len*feature_dim + s*feature_dim + f];
                if (val > max_val) {
                    max_val = val;
                }
            }
            output[b*feature_dim + f] = max_val;
        }
    }
}

// User API. Provided to help organize layers
typedef struct Linear {
    float* output;
    float* weights;
    int batch_size;
    int input_dim;
    int output_dim;
} Linear;

Linear* make_linear(Weights* weights, int batch_size, int input_dim, int output_dim) {
    size_t buffer_size = batch_size*output_dim*sizeof(float);
    Linear* layer = calloc(1, sizeof(Linear) + buffer_size);
    *layer = (Linear){
        .output = (float*)(layer + 1),
        .weights = get_weights_aligned(weights, output_dim*input_dim),
        .batch_size = batch_size,
        .input_dim = input_dim,
        .output_dim = output_dim,
    };
    return layer;
}

void linear(Linear* layer, float* input) {
    for (int b = 0; b < layer->batch_size; b++) {
        for (int o = 0; o < layer->output_dim; o++) {
            float sum = 0.0f;
            for (int i = 0; i < layer->input_dim; i++)
                sum += input[b*layer->input_dim + i] * layer->weights[o*layer->input_dim + i];
            layer->output[b*layer->output_dim + o] = sum;
        }
    }
}

typedef struct ReLU {
    float* output;
    int batch_size;
    int input_dim;
} ReLU;

ReLU* make_relu(int batch_size, int input_dim) {
    size_t buffer_size = batch_size*input_dim*sizeof(float);
    ReLU* layer = calloc(1, sizeof(ReLU) + buffer_size);
    *layer = (ReLU){
        .output = (float*)(layer + 1),
        .batch_size = batch_size,
        .input_dim = input_dim,
    };
    return layer;
}

void relu(ReLU* layer, float* input) {
    _relu(input, layer->output, layer->batch_size*layer->input_dim);
}

typedef struct MaxDim1 {
    float* output;
    int batch_size;
    int seq_len;
    int feature_dim;
} MaxDim1;

MaxDim1* make_max_dim1(int batch_size, int seq_len, int feature_dim) {
    size_t buffer_size = batch_size*feature_dim*sizeof(float);
    MaxDim1* layer = calloc(1, sizeof(MaxDim1) + buffer_size);
    *layer = (MaxDim1){
        .output = (float*)(layer + 1),
        .batch_size = batch_size,
        .seq_len = seq_len,
        .feature_dim = feature_dim,
    };
    return layer;
}

void max_dim1(MaxDim1* layer, float* input) {
    _max_dim1(input, layer->output, layer->batch_size, layer->seq_len, layer->feature_dim);
}

typedef struct Conv2D {
    float* output;
    float* weights;
    int batch_size;
    int in_width;
    int in_height;
    int in_channels;
    int out_channels;
    int kernel_size;
    int stride;
} Conv2D;

Conv2D* make_conv2d(Weights* weights, int batch_size, int in_width, int in_height,
        int in_channels, int out_channels, int kernel_size, int stride) {
    size_t buffer_size = batch_size*out_channels*in_height*in_width*sizeof(float);
    int num_weights = out_channels*in_channels*kernel_size*kernel_size;
    Conv2D* layer = calloc(1, sizeof(Conv2D) + buffer_size);
    *layer = (Conv2D){
        .output = (float*)(layer + 1),
        .weights = get_weights(weights, num_weights),
        .batch_size = batch_size,
        .in_width = in_width,
        .in_height = in_height,
        .in_channels = in_channels,
        .out_channels = out_channels,
        .kernel_size = kernel_size,
        .stride = stride,
    };
    return layer;
}

void conv2d(Conv2D* layer, float* input) {
    _conv2d(input, layer->weights, layer->output,
        layer->batch_size, layer->in_width, layer->in_height,
        layer->in_channels, layer->out_channels, layer->kernel_size, layer->stride);
}

typedef struct Embedding {
    float* output;
    float* weights;
    int batch_size;
    int num_embeddings;
    int embedding_dim;
} Embedding;

Embedding* make_embedding(Weights* weights, int batch_size, int num_embeddings, int embedding_dim) {
    size_t output_size = batch_size*embedding_dim*sizeof(float);
    Embedding* layer = calloc(1, sizeof(Embedding) + batch_size + output_size);
    *layer = (Embedding){
        .output = (float*)(layer + 1),
        .weights = get_weights(weights, num_embeddings*embedding_dim),
        .batch_size = batch_size,
        .num_embeddings = num_embeddings,
        .embedding_dim = embedding_dim,
    };
    return layer;
}

void embedding(Embedding* layer, int* input) {
    _embedding(input, layer->weights, layer->output, layer->batch_size, layer->num_embeddings, layer->embedding_dim);
}

typedef struct OneHot {
    int* output;
    int batch_size;
    int input_size;
    int num_classes;
} OneHot;

OneHot* make_one_hot(int batch_size, int input_size, int num_classes) {
    size_t buffer_size = batch_size*input_size*num_classes*sizeof(int);
    OneHot* layer = calloc(1, sizeof(OneHot) + buffer_size);
    *layer = (OneHot){
        .output = (int*)(layer + 1),
        .batch_size = batch_size,
        .input_size = input_size,
        .num_classes = num_classes,
    };
    return layer;
}

void one_hot(OneHot* layer, int* input) {
    _one_hot(input, layer->output, layer->batch_size, layer->input_size, layer->num_classes);
}

typedef struct Multidiscrete {
    int batch_size;
    int logit_sizes[32];
    int num_actions;
} Multidiscrete;

Multidiscrete* make_multidiscrete(int batch_size, int logit_sizes[], int num_actions) {
    Multidiscrete* layer = calloc(1, sizeof(Multidiscrete));
    layer->batch_size = batch_size;
    layer->num_actions = num_actions;
    memcpy(layer->logit_sizes, logit_sizes, num_actions*sizeof(int));
    return layer;
}

void multidiscrete(Multidiscrete* layer, float* input, float* output, int hard,
        const unsigned char* mask) {
    _multidiscrete(input, output, layer->batch_size, layer->logit_sizes,
        layer->num_actions, hard, mask);
}

// MinGRU: inference-only single-step recurrent layer.
// Matches the fused gate + highway connection in models.cu mingru_gate kernel.
// Each layer has a bias-free projection (hidden -> 3*hidden).
// State layout: (num_layers, batch_size, hidden_size).
typedef struct MinGRU {
    float* state;    // (num_layers, batch_size, hidden_size) - persists across steps
    float* output;   // (batch_size, hidden_size)
    Linear** proj;   // [num_layers], each projects hidden -> 3*hidden
    int batch_size;
    int hidden_size;
    int num_layers;
} MinGRU;

MinGRU* make_mingru(Weights* weights, int batch_size, int hidden_size, int num_layers) {
    MinGRU* layer = calloc(1, sizeof(MinGRU));
    layer->state = calloc(num_layers * batch_size * hidden_size, sizeof(float));
    layer->output = calloc(batch_size * hidden_size, sizeof(float));
    layer->proj = calloc(num_layers, sizeof(Linear*));
    layer->batch_size  = batch_size;
    layer->hidden_size = hidden_size;
    layer->num_layers  = num_layers;
    for (int l = 0; l < num_layers; l++) {
        layer->proj[l] = make_linear(weights, batch_size, hidden_size, 3 * hidden_size);
    }
    return layer;
}

void mingru(MinGRU* layer, float* input) {
    int B = layer->batch_size;
    int H = layer->hidden_size;
    float* x = input;
    for (int l = 0; l < layer->num_layers; l++) {
        float* state_l = layer->state + l * B * H;
        linear(layer->proj[l], x);
        float* combined = layer->proj[l]->output;
        for (int b = 0; b < B; b++) {
            float* cb = combined + b * 3 * H;
            float* sb = state_l + b * H;
            float* xb = x + b * H;
            float* ob = layer->output + b * H;
            for (int h = 0; h < H; h++) {
                float hidden     = cb[h];
                float gate       = cb[H + h];
                float hw         = cb[2*H + h];
                float s          = sb[h];
                float gate_s     = _sigmoid(gate);
                float h_tilde    = (hidden >= 0.0f) ? hidden + 0.5f : _sigmoid(hidden);
                float mingru_out = s + gate_s * (h_tilde - s);
                float hw_s       = _sigmoid(hw);
                ob[h] = hw_s * mingru_out + (1.0f - hw_s) * xb[h];
                sb[h] = mingru_out;
            }
        }
        x = layer->output;
    }
}

void free_mingru(MinGRU* layer) {
    for (int l = 0; l < layer->num_layers; l++) free(layer->proj[l]);
    free(layer->state);
    free(layer->output);
    free(layer->proj);
    free(layer);
}

// Trainer zero_term_state: clear carry before encoding a post-terminal obs.
void mingru_zero_term(MinGRU* layer, const float* terminals) {
    int B = layer->batch_size;
    int H = layer->hidden_size;
    for (int b = 0; b < B; b++) {
        if (terminals[b] <= 0.5f) {
            continue;
        }
        for (int l = 0; l < layer->num_layers; l++) {
            memset(layer->state + (l * B + b) * H, 0, H * sizeof(float));
        }
    }
}

// PufferNet: default policy matching the native backend Arch in algo.cu.
// Architecture: Linear encoder -> N x MinGRU -> Linear decoder (fused value).
// Weight file order (matches weights_create reg_params call order):
//   encoder weight (hidden_dim x input_dim)
//   decoder weight ((atn_sum+1) x hidden_dim, last output is value)
//   decoder logstd (1 x num_actions) IF continuous
//   mingru weights[0..num_layers-1] (3*hidden_dim x hidden_dim each)
typedef struct PufferNet {
    int num_agents;
    float* obs;
    Linear* encoder;
    MinGRU* mingru;
    Linear* decoder;   // output_dim = atn_sum+1; last element is value
    float* log_std;
    int is_continuous;
    int num_actions;
    int hard;
    Multidiscrete* multidiscrete;
} PufferNet;

PufferNet* make_puffernet(Weights* weights, int num_agents, int input_dim,
        int hidden_dim, int num_layers, int logit_sizes[], int num_actions) {
    PufferNet* net = calloc(1, sizeof(PufferNet));
    net->num_agents = num_agents;
    net->obs = calloc(num_agents * input_dim, sizeof(float));
    int atn_sum = 0;
    int is_continuous = 1;
    for (int i = 0; i < num_actions; i++) {
        atn_sum += logit_sizes[i];
        if (logit_sizes[i] != 1) is_continuous = 0;
    }
    net->is_continuous = is_continuous;
    net->num_actions = num_actions;

    net->encoder = make_linear(weights, num_agents, input_dim, hidden_dim);
    net->decoder = make_linear(weights, num_agents, hidden_dim, atn_sum + 1);
    if (net->is_continuous) {
        net->log_std = get_weights_aligned(weights, num_actions);
    }
    net->mingru  = make_mingru(weights, num_agents, hidden_dim, num_layers);
    if (!net->is_continuous) {
        net->multidiscrete = make_multidiscrete(num_agents, logit_sizes, num_actions);
    }
    return net;
}

void _gaussian_mean(float* input, float* output, int batch_size, int num_actions) {
    for (int b = 0; b < batch_size; b++) {
        // +1 skips the value head fused into the decoder output
        int in_adr = b * (num_actions + 1);
        for (int a = 0; a < num_actions; a++)
            output[b * num_actions + a] = input[in_adr + a];
    }
}

void forward_puffernet(PufferNet* net, float* observations, float* actions,
        const unsigned char* mask, const float* terminals) {
    mingru_zero_term(net->mingru, terminals);
    linear(net->encoder, observations);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    if (net->is_continuous) {
        _gaussian_mean(net->decoder->output, actions, net->num_agents, net->num_actions);
    } else {
        multidiscrete(net->multidiscrete, net->decoder->output, actions, net->hard, mask);
    }
}

void free_puffernet(PufferNet* net) {
    free(net->obs);
    free(net->encoder);
    free(net->decoder);
    free_mingru(net->mingru);
    free(net->multidiscrete);
    free(net);
}

// --- Clash26 v4.4 (v4.2 net, 109-card obs, ability action): 18x32 (1 tile) 3-scale NHWC U-Net, 16ch fine level, light decoder + autoregressive pointer (CPU parity with clash26.cu) ---
#define C26CPU_H1        32
#define C26CPU_W1        18
#define C26CPU_SP1       (C26CPU_H1 * C26CPU_W1) // 576
#define C26CPU_H2        16
#define C26CPU_W2        9
#define C26CPU_SP2       (C26CPU_H2 * C26CPU_W2) // 144
#define C26CPU_H3        8
#define C26CPU_W3        5
#define C26CPU_SP3       (C26CPU_H3 * C26CPU_W3) // 40
#define C26CPU_GRID_CH   8
#define C26CPU_GRID_OFF  222 // v4.4: 21 global + 12 towers + 80 hand/next + 109 opp tracker
#define C26CPU_GRID_END  (C26CPU_GRID_OFF + C26CPU_GRID_CH * C26CPU_SP1) // 4830
#define C26CPU_ENT_DIM   497 // 448 entities + v4.6 tail (own cycle 48, drill time 1)
#define C26CPU_VEC_DIM   (C26CPU_GRID_OFF + C26CPU_ENT_DIM)           // 719
#ifdef CLASH26_V6
#define C26CPU_ENT_N     32
#define C26CPU_ENT_FEAT  14
#define C26CPU_ENT_IN    16
#define C26CPU_ENT_HID   32
#define C26CPU_ENT_SC_CH 16
#define C26CPU_STEM_IC   (12 + C26CPU_ENT_SC_CH) // 28
#define C26CPU_C1        32 // 2x wider fine U-Net & pointer keys
#define C26CPU_CH        64 // 2x wider mid/coarse U-Net
#define C26CPU_KEY_SCALE 0.176776695f // 1 / sqrt(32)
#define C26CPU_PRIV_OFF  (C26CPU_GRID_END + C26CPU_ENT_DIM) // 5327
#define C26CPU_PRIV_DIM  84
#define C26CPU_PRIV_HID  128
#else
#define C26CPU_STEM_IC   12
#define C26CPU_C1        16 // channels at 32x18
#define C26CPU_CH        32 // channels at 16x9 and 8x5
#define C26CPU_KEY_SCALE 0.25f
#define C26CPU_PRIV_DIM  0
#endif
#define C26CPU_CONV_FLAT (C26CPU_SP3 * C26CPU_CH)                     // 1280 or 2560
#define C26CPU_CONCAT    (C26CPU_CONV_FLAT + C26CPU_VEC_DIM)          // 1999 or 3279
#define C26CPU_DEC_SLOTS 4
#define C26CPU_CARD_N    (2 + C26CPU_DEC_SLOTS)                       // 6 (ability last)
#define C26CPU_MASK_SIZE (C26CPU_CARD_N + C26CPU_SP1)                 // 582
#define C26CPU_DEC_OUT   (C26CPU_CARD_N + C26CPU_DEC_SLOTS * C26CPU_SP1 + 1) // 2311
#define C26CPU_DEC_KEYS  (C26CPU_DEC_SLOTS * C26CPU_C1)               // 64 or 128
#define C26CPU_SEED_OUT  (C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + C26CPU_CARD_N + 1) // 1351 or 2695

typedef struct Clash26Net {
    int num_agents, hidden, num_layers, hard;
    float* c1_pw_w;
    float* c1_dw_w;
    float* c2_dw_w;
    float* c2_pw_w;
    float* c3_dw_w;
    float* c3_pw_w;
    float* proj_w;
#ifdef CLASH26_V6
    float* ent_w1;
    float* ent_w2;
#endif
    float* seed_w;
    float* dec2_dw_w;
    float* dec2_pw_w;
    float* dec_proj_w;
#ifdef CLASH26_V6
    float* dec1_dw_w;
    float* priv_w1;
    float* priv_w2;
#endif
    MinGRU* mingru;
    float* stem;
    float* f0;
    float* f1;
    float* f2_dw;
    float* f2;
    float* f3_dw;
    float* f3;
    float* concat;
    float* enc_out;
    float* seed;
    float* u2;
    float* u2_dw;
    float* h2;
    float* h2_16;
#ifdef CLASH26_V6
    float* h1_pre;
#endif
    float* h1;
    float* logits;
} Clash26Net;

static int clash26_align8(int n) { return (n + 7) & ~7; }

static int clash26_weight_count(int hidden, int num_layers) {
    int n = 0;
    n = clash26_align8(n + C26CPU_C1 * C26CPU_STEM_IC);
    n = clash26_align8(n + C26CPU_C1 * 9);
    n = clash26_align8(n + C26CPU_C1 * 9);
    n = clash26_align8(n + C26CPU_CH * C26CPU_C1);
    n = clash26_align8(n + C26CPU_CH * 9);
    n = clash26_align8(n + C26CPU_CH * C26CPU_CH);
    n = clash26_align8(n + hidden * C26CPU_CONCAT);
#ifdef CLASH26_V6
    n = clash26_align8(n + C26CPU_ENT_HID * C26CPU_ENT_IN);
    n = clash26_align8(n + C26CPU_ENT_SC_CH * C26CPU_ENT_HID);
#endif
    n = clash26_align8(n + C26CPU_SEED_OUT * hidden);
    n = clash26_align8(n + C26CPU_CH * 9);
    n = clash26_align8(n + C26CPU_CH * C26CPU_CH);
    n = clash26_align8(n + C26CPU_C1 * C26CPU_CH);
#ifdef CLASH26_V6
    n = clash26_align8(n + C26CPU_C1 * 9);
    n = clash26_align8(n + C26CPU_PRIV_HID * (hidden + C26CPU_PRIV_DIM));
    n = clash26_align8(n + C26CPU_PRIV_HID);
#endif
    for (int l = 0; l < num_layers; l++) {
        n = clash26_align8(n + 3 * hidden * hidden);
    }
    return n;
}

static Clash26Net* init_clash26_net(Weights* weights, int num_agents,
        int hidden, int num_layers) {
    Clash26Net* net = calloc(1, sizeof(Clash26Net));
    net->num_agents = num_agents;
    net->hidden = hidden;
    net->num_layers = num_layers;
    net->c1_pw_w   = get_weights_aligned(weights, C26CPU_C1 * C26CPU_STEM_IC);
    net->c1_dw_w   = get_weights_aligned(weights, C26CPU_C1 * 9);
    net->c2_dw_w   = get_weights_aligned(weights, C26CPU_C1 * 9);
    net->c2_pw_w   = get_weights_aligned(weights, C26CPU_CH * C26CPU_C1);
    net->c3_dw_w   = get_weights_aligned(weights, C26CPU_CH * 9);
    net->c3_pw_w   = get_weights_aligned(weights, C26CPU_CH * C26CPU_CH);
    net->proj_w    = get_weights_aligned(weights, hidden * C26CPU_CONCAT);
#ifdef CLASH26_V6
    net->ent_w1    = get_weights_aligned(weights, C26CPU_ENT_HID * C26CPU_ENT_IN);
    net->ent_w2    = get_weights_aligned(weights, C26CPU_ENT_SC_CH * C26CPU_ENT_HID);
#endif
    net->seed_w    = get_weights_aligned(weights, C26CPU_SEED_OUT * hidden);
    net->dec2_dw_w = get_weights_aligned(weights, C26CPU_CH * 9);
    net->dec2_pw_w = get_weights_aligned(weights, C26CPU_CH * C26CPU_CH);
    net->dec_proj_w = get_weights_aligned(weights, C26CPU_C1 * C26CPU_CH);
#ifdef CLASH26_V6
    net->dec1_dw_w = get_weights_aligned(weights, C26CPU_C1 * 9);
    net->priv_w1   = get_weights_aligned(weights, C26CPU_PRIV_HID * (hidden + C26CPU_PRIV_DIM));
    net->priv_w2   = get_weights_aligned(weights, C26CPU_PRIV_HID);
#endif
    net->mingru    = make_mingru(weights, num_agents, hidden, num_layers);

    net->stem    = calloc((size_t)C26CPU_SP1 * C26CPU_STEM_IC, sizeof(float));
    net->f0      = calloc((size_t)num_agents * C26CPU_SP1 * C26CPU_C1, sizeof(float));
    net->f1      = calloc((size_t)num_agents * C26CPU_SP1 * C26CPU_C1, sizeof(float));
    net->f2_dw   = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_C1, sizeof(float));
    net->f2      = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_CH, sizeof(float));
    net->f3_dw   = calloc((size_t)num_agents * C26CPU_SP3 * C26CPU_CH, sizeof(float));
    net->f3      = calloc((size_t)num_agents * C26CPU_SP3 * C26CPU_CH, sizeof(float));
    net->concat  = calloc((size_t)num_agents * C26CPU_CONCAT, sizeof(float));
    net->enc_out = calloc((size_t)num_agents * hidden, sizeof(float));
    net->seed    = calloc((size_t)num_agents * C26CPU_SEED_OUT, sizeof(float));
    net->u2      = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_CH, sizeof(float));
    net->u2_dw   = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_CH, sizeof(float));
    net->h2      = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_CH, sizeof(float));
    net->h2_16   = calloc((size_t)num_agents * C26CPU_SP2 * C26CPU_C1, sizeof(float));
#ifdef CLASH26_V6
    net->h1_pre  = calloc((size_t)num_agents * C26CPU_SP1 * C26CPU_C1, sizeof(float));
#endif
    net->h1      = calloc((size_t)num_agents * C26CPU_SP1 * C26CPU_C1, sizeof(float));
    net->logits  = calloc((size_t)num_agents * C26CPU_DEC_OUT, sizeof(float));
    return net;
}

static inline void free_clash26_net(Clash26Net* net) {
    free_mingru(net->mingru);
    free(net->stem);
    free(net->f0); free(net->f1); free(net->f2_dw); free(net->f2);
    free(net->f3_dw); free(net->f3); free(net->concat); free(net->enc_out);
    free(net->seed);
    free(net->u2); free(net->u2_dw); free(net->h2);
    free(net->h2_16);
#ifdef CLASH26_V6
    free(net->h1_pre);
#endif
    free(net->h1);
    free(net->logits);
    free(net);
}

static void c26cpu_dw3x3(const float* src, const float* w, float* dst,
        int IH, int IW, int OH, int OW, int C, int stride, int add_resid, int do_relu) {
    for (int oh = 0; oh < OH; oh++) {
        for (int ow = 0; ow < OW; ow++) {
            float* out_row = dst + (oh * OW + ow) * C;
            for (int c = 0; c < C; c++) {
                const float* wc = w + c * 9;
                float sum = 0.0f;
                for (int kh = 0; kh < 3; kh++) {
                    int ih = oh * stride + kh - 1;
                    if (ih < 0 || ih >= IH) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int iw = ow * stride + kw - 1;
                        if (iw < 0 || iw >= IW) continue;
                        sum += src[(ih * IW + iw) * C + c] * wc[kh * 3 + kw];
                    }
                }
                if (add_resid) sum += src[(oh * OW + ow) * C + c];
                if (do_relu && sum < 0.0f) sum = 0.0f;
                out_row[c] = sum;
            }
        }
    }
}

static void c26cpu_pw1x1(const float* src, const float* w, const float* resid, float* dst,
        int sp, int IC, int OC, int do_relu) {
    for (int s = 0; s < sp; s++) {
        const float* xr = src + s * IC;
        float* yr = dst + s * OC;
        const float* rr = resid ? (resid + s * OC) : NULL;
        for (int oc = 0; oc < OC; oc++) {
            const float* wr = w + oc * IC;
            float sum = rr ? rr[oc] : 0.0f;
            for (int ic = 0; ic < IC; ic++) {
                sum += xr[ic] * wr[ic];
            }
            if (do_relu && sum < 0.0f) sum = 0.0f;
            yr[oc] = sum;
        }
    }
}

static void c26cpu_upsample2x_skip_relu(const float* coarse, const float* skip, float* dst,
        int FH, int FW, int CW, int C) {
    for (int r = 0; r < FH; r++) {
        int oh = r >> 1;
        for (int c = 0; c < FW; c++) {
            int ow = c >> 1;
            int sp = r * FW + c;
            const float* cr = coarse + (oh * CW + ow) * C;
            const float* sr = skip + sp * C;
            float* dr = dst + sp * C;
            for (int ch = 0; ch < C; ch++) {
                float v = cr[ch] + sr[ch];
                dr[ch] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

static void forward_clash26(Clash26Net* net, const float* observations,
        const float* terminals, float* actions, const unsigned char* mask) {
    int B = net->num_agents;
    int H = net->hidden;
    const int obs_size = C26CPU_GRID_END + C26CPU_ENT_DIM + C26CPU_PRIV_DIM;
    mingru_zero_term(net->mingru, terminals);

    float* stem = net->stem;
    for (int b = 0; b < B; b++) {
        const float* ob = observations + b * obs_size;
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
                for (int k = 0; k < C26CPU_ENT_SC_CH; k++) {
                    sr[12 + k] = 0.0f;
                }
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
        float* f0    = net->f0    + b * C26CPU_SP1 * C26CPU_C1;
        float* f1    = net->f1    + b * C26CPU_SP1 * C26CPU_C1;
        float* f2_dw = net->f2_dw + b * C26CPU_SP2 * C26CPU_C1;
        float* f2    = net->f2    + b * C26CPU_SP2 * C26CPU_CH;
        float* f3_dw = net->f3_dw + b * C26CPU_SP3 * C26CPU_CH;
        float* f3    = net->f3    + b * C26CPU_SP3 * C26CPU_CH;

        c26cpu_pw1x1(stem, net->c1_pw_w, NULL, f0, C26CPU_SP1, C26CPU_STEM_IC, C26CPU_C1, 1);
        c26cpu_dw3x3(f0, net->c1_dw_w, f1, C26CPU_H1, C26CPU_W1, C26CPU_H1, C26CPU_W1, C26CPU_C1, 1, 1, 1);
        c26cpu_dw3x3(f1, net->c2_dw_w, f2_dw, C26CPU_H1, C26CPU_W1, C26CPU_H2, C26CPU_W2, C26CPU_C1, 2, 0, 0);
        c26cpu_pw1x1(f2_dw, net->c2_pw_w, NULL, f2, C26CPU_SP2, C26CPU_C1, C26CPU_CH, 1);
        c26cpu_dw3x3(f2, net->c3_dw_w, f3_dw, C26CPU_H2, C26CPU_W2, C26CPU_H3, C26CPU_W3, C26CPU_CH, 2, 0, 0);
        c26cpu_pw1x1(f3_dw, net->c3_pw_w, NULL, f3, C26CPU_SP3, C26CPU_CH, C26CPU_CH, 1);

        float* cat = net->concat + b * C26CPU_CONCAT;
        memcpy(cat, f3, C26CPU_CONV_FLAT * sizeof(float));
        memcpy(cat + C26CPU_CONV_FLAT, ob, C26CPU_GRID_OFF * sizeof(float));
        memcpy(cat + C26CPU_CONV_FLAT + C26CPU_GRID_OFF, ob + C26CPU_GRID_END, C26CPU_ENT_DIM * sizeof(float));

        float* eo = net->enc_out + b * H;
        for (int o = 0; o < H; o++) {
            const float* wr = net->proj_w + o * C26CPU_CONCAT;
            float sum = 0.0f;
            for (int i = 0; i < C26CPU_CONCAT; i++) sum += cat[i] * wr[i];
            eo[o] = sum > 0.0f ? sum : 0.0f;
        }
    }

    mingru(net->mingru, net->enc_out);

    for (int b = 0; b < B; b++) {
        const float* hb = net->mingru->output + b * H;
        float* sb = net->seed + b * C26CPU_SEED_OUT;
        for (int o = 0; o < C26CPU_SEED_OUT; o++) {
            const float* wr = net->seed_w + o * H;
            float sum = 0.0f;
            for (int i = 0; i < H; i++) sum += hb[i] * wr[i];
            sb[o] = sum;
        }

        const float* f2 = net->f2 + b * C26CPU_SP2 * C26CPU_CH;
        const float* f1 = net->f1 + b * C26CPU_SP1 * C26CPU_C1;
        float* u2   = net->u2    + b * C26CPU_SP2 * C26CPU_CH;
        float* u2dw = net->u2_dw + b * C26CPU_SP2 * C26CPU_CH;
        float* h2   = net->h2    + b * C26CPU_SP2 * C26CPU_CH;
        float* h216 = net->h2_16 + b * C26CPU_SP2 * C26CPU_C1;
        float* h1   = net->h1    + b * C26CPU_SP1 * C26CPU_C1;

        c26cpu_upsample2x_skip_relu(sb, f2, u2, C26CPU_H2, C26CPU_W2, C26CPU_W3, C26CPU_CH);
        c26cpu_dw3x3(u2, net->dec2_dw_w, u2dw, C26CPU_H2, C26CPU_W2, C26CPU_H2, C26CPU_W2, C26CPU_CH, 1, 0, 0);
        c26cpu_pw1x1(u2dw, net->dec2_pw_w, u2, h2, C26CPU_SP2, C26CPU_CH, C26CPU_CH, 1);
        c26cpu_pw1x1(h2, net->dec_proj_w, NULL, h216, C26CPU_SP2, C26CPU_CH, C26CPU_C1, 0);

        // h1 = ReLU(Upsample2x(h2_16) + f1); v6 adds fine 3x3 residual conv before pointer
#ifdef CLASH26_V6
        float* h1p = net->h1_pre + b * C26CPU_SP1 * C26CPU_C1;
        c26cpu_upsample2x_skip_relu(h216, f1, h1p, C26CPU_H1, C26CPU_W1, C26CPU_W2, C26CPU_C1);
        c26cpu_dw3x3(h1p, net->dec1_dw_w, h1, C26CPU_H1, C26CPU_W1, C26CPU_H1, C26CPU_W1, C26CPU_C1, 1, 1, 1);
#else
        c26cpu_upsample2x_skip_relu(h216, f1, h1, C26CPU_H1, C26CPU_W1, C26CPU_W2, C26CPU_C1);
#endif

        float* lo = net->logits + b * C26CPU_DEC_OUT;
        for (int i = 0; i < C26CPU_CARD_N; i++) {
            lo[i] = sb[C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + i];
        }
        lo[C26CPU_DEC_OUT - 1] = sb[C26CPU_CONV_FLAT + C26CPU_DEC_KEYS + C26CPU_CARD_N];
#ifdef CLASH26_V6
        {
            const float* priv = observations + b * obs_size + C26CPU_PRIV_OFF;
            int pcols = H + C26CPU_PRIV_DIM;
            float v_delta = 0.0f;
            for (int j = 0; j < C26CPU_PRIV_HID; j++) {
                const float* wr = net->priv_w1 + j * pcols;
                float s = 0.0f;
                for (int i = 0; i < H; i++) s += hb[i] * wr[i];
                for (int i = 0; i < C26CPU_PRIV_DIM; i++) s += priv[i] * wr[H + i];
                if (s > 0.0f) v_delta += s * net->priv_w2[j];
            }
            lo[C26CPU_DEC_OUT - 1] += v_delta;
        }
#endif
        for (int s = 0; s < C26CPU_DEC_SLOTS; s++) {
            const float* kb = sb + C26CPU_CONV_FLAT + s * C26CPU_C1;
            for (int sp = 0; sp < C26CPU_SP1; sp++) {
                const float* hr = h1 + sp * C26CPU_C1;
                float dot = 0.0f;
                for (int k = 0; k < C26CPU_C1; k++) dot += kb[k] * hr[k];
                lo[C26CPU_CARD_N + s * C26CPU_SP1 + sp] = dot * C26CPU_KEY_SCALE;
            }
        }

        // Autoregressive exact-masked sampling / native greedy (--argmax):
        // Head 0: card_act in {0=WAIT, 1..4=slot 0..3, 5=champion ability}
        const unsigned char* mb = mask ? (mask + b * C26CPU_MASK_SIZE) : NULL;
        int card_act = 0;
        if (net->hard) {
            float best = -1e30f;
            for (int i = 0; i < C26CPU_CARD_N; i++) {
                if (mb && !mb[i]) continue;
                if (lo[i] > best) { best = lo[i]; card_act = i; }
            }
        } else {
            float max_l = -1e30f;
            for (int i = 0; i < C26CPU_CARD_N; i++) {
                if ((!mb || mb[i]) && lo[i] > max_l) max_l = lo[i];
            }
            float sum = 0.0f;
            for (int i = 0; i < C26CPU_CARD_N; i++) {
                if (!mb || mb[i]) sum += expf(lo[i] - max_l);
            }
            float u = (float)rand() / (float)RAND_MAX;
            float acc = 0.0f;
            for (int i = 0; i < C26CPU_CARD_N; i++) {
                if (mb && !mb[i]) continue;
                acc += expf(lo[i] - max_l) / sum;
                card_act = i;
                if (u < acc) break;
            }
        }
        // Head 1: exact 1x1 tile (0..575) conditioned on card_act!
        int tile_act = 0;
        if (card_act > 0 && card_act <= C26CPU_DEC_SLOTS) {
            int s = card_act - 1;
            unsigned char bit = (unsigned char)(1u << s);
            const float* tl = lo + C26CPU_CARD_N + s * C26CPU_SP1;
            const unsigned char* tm = mb ? (mb + C26CPU_CARD_N) : NULL;
            if (net->hard) {
                float best = -1e30f;
                for (int t = 0; t < C26CPU_SP1; t++) {
                    if (tm && !(tm[t] & bit)) continue;
                    if (tl[t] > best) { best = tl[t]; tile_act = t; }
                }
            } else {
                float max_l = -1e30f;
                for (int t = 0; t < C26CPU_SP1; t++) {
                    if ((!tm || (tm[t] & bit)) && tl[t] > max_l) max_l = tl[t];
                }
                float sum = 0.0f;
                for (int t = 0; t < C26CPU_SP1; t++) {
                    if (!tm || (tm[t] & bit)) sum += expf(tl[t] - max_l);
                }
                float u = (float)rand() / (float)RAND_MAX;
                float acc = 0.0f;
                for (int t = 0; t < C26CPU_SP1; t++) {
                    if (tm && !(tm[t] & bit)) continue;
                    acc += expf(tl[t] - max_l) / sum;
                    tile_act = t;
                    if (u < acc) break;
                }
            }
        }
        actions[b * 2]     = (float)card_act;
        actions[b * 2 + 1] = (float)tile_act;
    }
}

#ifdef PUFFERCPU_EVAL_MAIN

#ifndef ENV_HEADER
#error "ENV_HEADER required for PUFFERCPU_EVAL_MAIN"
#endif

#include ENV_HEADER

#if defined(PUFFER_CLASH26) && defined(CLASH26_V6)
#include "clash26_search.h"
#endif

#if !defined(PUF_NMMO3_NET) && !defined(PUF_ASTEROIDS_NET) && !defined(PUF_MINIMAL_NET) && !defined(PUF_CRAFTAX_NET) && !defined(PUFFER_CLASH26)
static int puf_align8(int n) {
    return (n + 7) & ~7;
}

static int puffernet_weight_count(int input_dim, int hidden, int layers,
        const int act_sizes[], int num_actions) {
    int atn_sum = 0;
    int continuous = 1;
    for (int i = 0; i < num_actions; i++) {
        atn_sum += act_sizes[i];
        if (act_sizes[i] != 1) {
            continuous = 0;
        }
    }
    int n = 0;
    n = puf_align8(n + hidden * input_dim);
    n = puf_align8(n + (atn_sum + 1) * hidden);
    if (continuous) {
        n = puf_align8(n + num_actions);
    }
    for (int l = 0; l < layers; l++) {
        n = puf_align8(n + 3 * hidden * hidden);
    }
    return n;
}
#endif

static void puf_find_latest_checkpoint(const char* dir,
        char* out, size_t out_size, time_t* best_time) {
    DIR* dp = opendir(dir);
    if (!dp) {
        return;
    }

    struct dirent* ent;
    while ((ent = readdir(dp))) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }

        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);

        struct stat st;
        if (stat(path, &st) != 0) {
            continue;
        }

        size_t pn = strlen(path);
        if (S_ISDIR(st.st_mode)) {
            puf_find_latest_checkpoint(path, out, out_size, best_time);
        } else if (S_ISREG(st.st_mode) && pn >= 4 &&
                strcmp(path + pn - 4, ".bin") == 0 &&
                st.st_ctime >= *best_time) {
            *best_time = st.st_ctime;
            snprintf(out, out_size, "%s", path);
        }
    }

    closedir(dp);
}

static const char* puf_model_path(const char* env_name, const char* cli_path,
        int latest, char* out, size_t out_size) {
    if (cli_path) {
        return cli_path;
    }
    if (latest) {
        char root[2048];
        snprintf(root, sizeof(root), "checkpoints/%s", env_name);
        out[0] = 0;
        time_t best_time = 0;
        puf_find_latest_checkpoint(root, out, out_size, &best_time);
        return out[0] ? out : NULL;
    }
#ifdef PLATFORM_WEB
    snprintf(out, out_size, "resources/%s/%s_weights.bin", env_name, env_name);
    return out;
#else
    return NULL;
#endif
}

int main(int argc, char** argv) {
    const char* env_name = PUFFER_ENV_NAME;
    int argi = 1;
    if (argc >= 2 && argv[1][0] && argv[1][0] != '-' &&
            strchr(argv[1], '=') == NULL && strchr(argv[1], '/') == NULL &&
            strstr(argv[1], ".bin") == NULL && strcmp(argv[1], "latest") != 0) {
        if (strcmp(argv[1], "eval") != 0 && strcmp(argv[1], "train") != 0
                && strcmp(argv[1], "match") != 0 && strcmp(argv[1], "sweep") != 0) {
            env_name = argv[1];
        }
        argi = 2;
    }
    Ini ini = {0};
    int headless = 0;
    int argmax = 0;
    const char* cli_path = NULL;
    int cli_latest = 0;
#if defined(PUFFER_CLASH26) && defined(CLASH26_V6)
    int c26_search_on = 0;
    int c26_search_side = 0;    // 0 = Blue (side 0), 1 = Red (side 1), 2 = both sides
    const char* c26_enemy_path = NULL;
    C26SearchConfig c26_scfg = c26s_default_config();
    // Default --search preset: 2-Ply Beam (2s+2s, K=8, M=4, B2=3 -> 71% WR vs M3, 9.5ms on A18 Pro!)
    c26_scfg.max_cands     = 8;
    c26_scfg.horizon_ticks = 8;
    c26_scfg.beam_width    = 4;
    c26_scfg.ply2_cands    = 3;
    c26_scfg.ply2_ticks    = 8;
#endif

    char* ini_argv[argc > 0 ? argc : 1];
    int ini_argc = 0;
    for (int i = argi; i < argc; i++) {
        if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
            continue;
        }
        if (strcmp(argv[i], "--argmax") == 0 || strcmp(argv[i], "--hard") == 0) {
            argmax = 1;
            continue;
        }
        if (strcmp(argv[i], "latest") == 0) {
            cli_latest = 1;
            continue;
        }
#if defined(PUFFER_CLASH26) && defined(CLASH26_V6)
        if (strcmp(argv[i], "--search") == 0) {
            c26_search_on = 1;
            continue;
        }
        if (strcmp(argv[i], "--search-both") == 0) {
            c26_search_on = 1;
            c26_search_side = 2;
            continue;
        }
        if (strncmp(argv[i], "--search-side=", 14) == 0) {
            c26_search_on = 1;
            c26_search_side = atoi(argv[i] + 14);
            continue;
        }
        if (strncmp(argv[i], "--search-beam=", 14) == 0) {
            c26_search_on = 1;
            c26_scfg.beam_width = atoi(argv[i] + 14);
            if (c26_scfg.beam_width == 0 && c26_scfg.horizon_ticks == 8) {
                c26_scfg.horizon_ticks = 16;
                c26_scfg.max_cands = 10;
            }
            continue;
        }
        if (strncmp(argv[i], "--search-horizon=", 17) == 0) {
            c26_search_on = 1;
            c26_scfg.horizon_ticks = atoi(argv[i] + 17);
            continue;
        }
        if (strncmp(argv[i], "--search-ply2=", 14) == 0) {
            c26_search_on = 1;
            c26_scfg.ply2_ticks = atoi(argv[i] + 14);
            continue;
        }
        if (strncmp(argv[i], "--search-cands=", 15) == 0) {
            c26_search_on = 1;
            c26_scfg.max_cands = atoi(argv[i] + 15);
            continue;
        }
        if (strncmp(argv[i], "--enemy=", 8) == 0) {
            c26_enemy_path = argv[i] + 8;
            continue;
        }
#endif
        if (strchr(argv[i], '=') == NULL &&
                (strstr(argv[i], ".bin") != NULL || strchr(argv[i], '/'))) {
            cli_path = argv[i];
            continue;
        }
        ini_argv[ini_argc++] = argv[i];
    }
    puf_ini_load_env(&ini, env_name, ini_argc, ini_argv);
    // Trainer default.ini eval_episodes is for ./puffer eval, not CPU play.
    // Honor it only when the CLI actually passed --eval_episodes=N.
    int eval_episodes = 0;
    for (int i = 0; i < ini_argc; i++) {
        if (strstr(ini_argv[i], "eval_episodes") != NULL) {
            eval_episodes = puf_ini_get(&ini, "base", "eval_episodes");
            break;
        }
    }

    int act_sizes[] = ACT_SIZES;
    int num_actions = sizeof(act_sizes) / sizeof(act_sizes[0]);
    char path_buf[1024];
    const char* path = puf_model_path(env_name, cli_path, cli_latest,
        path_buf, sizeof(path_buf));
    Weights* weights = path ? load_weights(path) : NULL;
    int hidden_size = puf_ini_get(&ini, "policy", "hidden_size");
    int num_layers = puf_ini_get(&ini, "policy", "num_layers");
    int file_floats = weights ? (weights->size - 7) : 0;
#ifdef PUF_NMMO3_NET
    int need = nmmo3_weight_count(hidden_size, num_layers);
#elif defined(PUF_ASTEROIDS_NET)
    int need = asteroids_weight_count(hidden_size, num_layers);
#elif defined(PUF_MINIMAL_NET)
    int need = minimal_weight_count(hidden_size, num_layers);
#elif defined(PUF_CRAFTAX_NET)
    int need = craftax_weight_count(hidden_size, num_layers);
#elif defined(PUFFER_CLASH26)
    int need = clash26_weight_count(hidden_size, num_layers);
#else
    int need = puffernet_weight_count(OBS_SIZE, hidden_size, num_layers,
        act_sizes, num_actions);
#endif
    assert(!weights || (need - file_floats <= 7 && file_floats <= need));
    int have_net = weights != NULL;
    if (headless && eval_episodes > 0) {
        printf("CPU_META env=%s path=%s file_floats=%d need=%d untrained=%d hidden=%d layers=%d\n",
            env_name, path ? path : "-", file_floats, need, !have_net,
            hidden_size, num_layers);
        fflush(stdout);
    }

    Dict* env_sec = puf_ini_section(&ini, "env", 0);
    int frameskip = 1;
    DictItem* fs_item = dict_find(env_sec, "frameskip");
    if (fs_item && fs_item->value > 1.0) {
        frameskip = fs_item->value;
        dict_set(env_sec, "frameskip", 1);
    }
#ifdef PUF_EVAL_SHOULD_FORWARD
    frameskip = 1;
#endif

    Env env = {0};
    puf_init(&env, env_sec);

    // Heap, not VLAs: snake=256 / obs=968 overflows the 512KB WASM stack.
    size_t n_obs = (size_t)env.num_agents * (size_t)OBS_SIZE;
    size_t n_atn = (size_t)env.num_agents * (size_t)NUM_ATNS;
    size_t n_agt = env.num_agents;
    obs_t* observations = calloc(n_obs, sizeof(obs_t));
#if !defined(PUF_NMMO3_NET) && !defined(PUF_ASTEROIDS_NET) && !defined(PUF_MINIMAL_NET) && !defined(PUF_CRAFTAX_NET) && !defined(PUFFER_CLASH26)
    float* obs_f = calloc(n_obs, sizeof(float));
#endif
    float* actions = calloc(n_atn, sizeof(float));
    float* rewards = calloc(n_agt, sizeof(float));
    float* terminals = calloc(n_agt, sizeof(float));
    int act_n = 0;
    for (int i = 0; i < num_actions; i++) {
        act_n += act_sizes[i];
    }
    unsigned char* masks = calloc(
        (size_t)env.num_agents * (size_t)act_n, 1);
    memset(masks, 1, (size_t)env.num_agents * (size_t)act_n);
    for (int i = 0; i < env.num_agents; i++) {
        env.agents[i].observations = observations + i * OBS_SIZE;
        env.agents[i].actions = actions + i * NUM_ATNS;
        env.agents[i].rewards = rewards + i;
        env.agents[i].terminals = terminals + i;
        env.agents[i].action_mask = masks + i * act_n;
        env.agents[i].policy = 0;
    }
    puf_reset(&env);

#ifdef PUF_NMMO3_NET
    MMONet* net = NULL;
    if (have_net) {
        net = init_mmonet_arch(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_ASTEROIDS_NET)
    AsteroidsNet* net = NULL;
    if (have_net) {
        net = init_asteroids_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_MINIMAL_NET)
    MinimalNet* net = NULL;
    if (have_net) {
        net = init_minimal_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_CRAFTAX_NET)
    CraftaxNet* net = NULL;
    if (have_net) {
        net = init_craftax_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUFFER_CLASH26)
    Clash26Net* net = NULL;
    if (have_net) {
        net = init_clash26_net(weights, env.num_agents,
            hidden_size, num_layers);
        net->hard = argmax;
    }
#ifdef CLASH26_V6
    Weights* c26_enemy_w = NULL;
    Clash26Net* c26_enemy_net = NULL;
    C26SearchEngine* c26_se[2] = {NULL, NULL};
    float* c26_s_gru[2] = {NULL, NULL};
    if (have_net && (c26_search_on || c26_enemy_path != NULL)) {
        if (c26_enemy_path != NULL) {
            c26_enemy_w = load_weights(c26_enemy_path);
            c26_enemy_net = init_clash26_net(c26_enemy_w, 1, hidden_size, num_layers);
            c26_enemy_net->hard = 1;
        }
        c26_se[0] = c26s_create(net, (c26_search_on && (c26_search_side == 0 || c26_search_side == 2))
                                     ? C26S_MAX_BATCH : 1);
        c26_s_gru[0] = (float*)calloc((size_t)num_layers * hidden_size, sizeof(float));
        if (env.num_agents > 1) {
            Clash26Net* n1 = c26_enemy_net ? c26_enemy_net : net;
            c26_se[1] = c26s_create(n1, (c26_search_on && (c26_search_side == 1 || c26_search_side == 2))
                                        ? C26S_MAX_BATCH : 1);
            c26_s_gru[1] = (float*)calloc((size_t)num_layers * hidden_size, sizeof(float));
        }
        if (c26_search_on) {
            printf("[CLASH26 SEARCH] enabled side=%d mode=%s (h1=%d beam=%d p2=%d b2=%d K=%d)%s%s\n",
                   c26_search_side,
                   c26_scfg.beam_width > 0 ? "2-Ply-Beam" : "1-Ply-PhysLeaf",
                   c26_scfg.horizon_ticks, c26_scfg.beam_width,
                   c26_scfg.ply2_ticks, c26_scfg.ply2_cands, c26_scfg.max_cands,
                   c26_enemy_path ? " enemy=" : "", c26_enemy_path ? c26_enemy_path : "");
            fflush(stdout);
        }
    }
#endif
#else
    PufferNet* net = NULL;
    if (have_net) {
        net = make_puffernet(weights, env.num_agents, OBS_SIZE,
            hidden_size, num_layers, act_sizes, num_actions);
        net->hard = argmax;
    }
#endif

#ifndef PLATFORM_WEB
    SetConfigFlags(FLAG_MSAA_4X_HINT);
#endif

#ifndef PUF_STEPS_PER_SEC
#define PUF_STEPS_PER_SEC 60
#endif
    // Interactive: keep sim at PUF_STEPS_PER_SEC using wall clock.
    // Each tick is still one training step (one forward + one puf_step / ACTION_DT).
    // Slow renders catch up with extra ticks; they do not stretch dt.
    const double sim_dt = 1.0 / PUF_STEPS_PER_SEC;
    double sim_accum = 0.0;
    double sim_prev = -1.0;
    int sim_tick_cap = 5;
    int hold = 0;
    int steps = 0;
#ifndef PLATFORM_WEB
    if (!headless) {
        SetTargetFPS(60);
    }
#endif
    if (!headless) {
        puf_render(&env);
    }
    // Web: Raylib 5.5 WindowShouldClose() always emscripten_sleep(16).
    // Pace frames with puf_web_vsync. Native checks WindowShouldClose after render.
    while (headless
            ? (eval_episodes > 0 ? (env.log.n < eval_episodes)
                                 : (steps < 1024))
            : IsWindowReady()) {
        int ticks = 1;
        if (!headless) {
            double now = GetTime();
            ticks = 0;
            if (sim_prev >= 0.0) {
                double dt = now - sim_prev;
                if (dt < 0.0) dt = 0.0;
                if (dt > 0.25) dt = 0.25;
                sim_accum += dt;
                if (sim_accum > sim_dt * sim_tick_cap) {
                    sim_accum = sim_dt * sim_tick_cap;
                }
                while (sim_accum >= sim_dt && ticks < sim_tick_cap) {
                    sim_accum -= sim_dt;
                    ticks++;
                }
            } else {
                ticks = 1;
            }
            sim_prev = now;
        }
        for (int t = 0; t < ticks; t++) {
#ifdef PUF_EVAL_SHOULD_FORWARD
            int eval_fwd = env.tick_frames_left <= 0;
#else
            int eval_fwd = 1;
#endif
            int eval_human = !headless && IsWindowReady() &&
                IsKeyDown(KEY_LEFT_SHIFT);
            if (have_net && eval_fwd && hold == 0 && !eval_human) {
#ifdef PUF_NMMO3_NET
                forward(net, observations, terminals, actions);
#elif defined(PUF_ASTEROIDS_NET)
                forward_asteroids(net, (float*)observations, terminals, actions);
#elif defined(PUF_MINIMAL_NET)
                forward_minimal(net, (float*)observations, terminals, actions);
#elif defined(PUF_CRAFTAX_NET)
                forward_craftax(net, (float*)observations, terminals, actions, masks);
                env.predicted_value = craftax_value(net, 0);
#elif defined(PUFFER_CLASH26)
#ifdef CLASH26_V6
                if (c26_se[0] != NULL) {
                    for (int a = 0; a < env.num_agents; a++) {
                        if (terminals[a] > 0.5f) {
                            memset(c26_s_gru[a], 0, (size_t)num_layers * hidden_size * sizeof(float));
                            c26s_reset_episode(c26_se[a]);
                        }
                        if (a == 0 && env.client && env.client->human_mode) continue;
                        int use_srch = c26_search_on && (c26_search_side == 2 || c26_search_side == a);
                        int ca = 0, ta = 0;
                        const float* ob = (const float*)observations + (size_t)a * OBS_SIZE;
                        const unsigned char* mb = masks + (size_t)a * act_n;
                        if (use_srch) {
                            c26s_select_action(c26_se[a], &env, a, ob, mb, c26_s_gru[a], &c26_scfg, &ca, &ta);
                        } else {
                            c26s_forward_batch(c26_se[a], 1, ob, c26_s_gru[a], 1);
                            c26s_greedy_from_logits(c26_se[a]->logits, mb, &ca, &ta);
                        }
                        actions[a * 2]     = (float)ca;
                        actions[a * 2 + 1] = (float)ta;
                    }
                } else {
                    forward_clash26(net, (float*)observations, terminals, actions, masks);
                }
#else
                forward_clash26(net, (float*)observations, terminals, actions, masks);
#endif
#else
                float* fwd = (float*)observations;
                if (sizeof(obs_t) != sizeof(float)) {
                    for (size_t i = 0; i < n_obs; i++) {
                        obs_f[i] = observations[i];
                    }
                    fwd = obs_f;
                }
                forward_puffernet(net, fwd, actions, masks, terminals);
#endif
            }
            puf_step(&env);
            if (headless) {
                steps++;
            }
            if (eval_fwd) {
                int reset_hold = 0;
                for (int a = 0; a < env.num_agents; a++) {
                    if (rewards[a] != 0.0f || terminals[a] > 0.5f) {
                        reset_hold = 1;
                    }
                }
                hold = reset_hold ? 0 : (hold + 1) % frameskip;
            }
        }
        if (!headless) {
            puf_render(&env);
#ifndef PLATFORM_WEB
            if (WindowShouldClose()) {
                break;
            }
#endif
        }
    }

    if (headless && eval_episodes > 0) {
        float n = env.log.n;
        float perf = 0.0f;
        float score = 0.0f;
        if (n > 0.0f) {
            Log avg = env.log;
            float* acc = (float*)&avg;
            int nf = sizeof(Log) / sizeof(float);
            for (int i = 0; i < nf; i++) {
                acc[i] /= n;
            }
            Dict out = {0};
            puf_log(&avg, &out);
            dict_set(&out, "n", n);
            DictItem* pi = dict_find(&out, "perf");
            DictItem* si = dict_find(&out, "score");
            if (pi) perf = pi->value;
            if (si) score = si->value;
            dict_clear(&out);
        }
        printf("CPU_EVAL env=%s file_floats=%d need=%d match=%d untrained=%d n=%.0f perf=%.6f score=%.6f steps=%d agents=%d\n",
            env_name, file_floats, need,
            (need - file_floats <= 7) ? 1 : 0,
            !have_net, n, perf, score, steps, env.num_agents);
        fflush(stdout);
    }

#ifdef PUFFER_CLASH26
#ifdef CLASH26_V6
    if (c26_search_on) {
        for (int a = 0; a < 2; a++) {
            if (c26_se[a] && c26_se[a]->search_ticks > 0) {
                printf("[CLASH26 SEARCH side=%d] ticks=%ld searches=%ld overrides=%ld (wait_saves=%ld spell_shifts=%ld diff_card=%ld)\n",
                       a, c26_se[a]->total_ticks, c26_se[a]->search_ticks, c26_se[a]->override_ticks,
                       c26_se[a]->override_to_wait, c26_se[a]->override_spell_tile, c26_se[a]->override_diff_card);
            }
        }
        fflush(stdout);
    }
    for (int a = 0; a < 2; a++) {
        if (c26_se[a]) c26s_free(c26_se[a]);
        free(c26_s_gru[a]);
    }
    if (c26_enemy_net) free_clash26_net(c26_enemy_net);
    free(c26_enemy_w);
#endif
    if (net) {
        free_clash26_net(net);
    }
#endif
    puf_close(&env);
    puf_ini_free(&ini);
    return 0;
}

#endif
