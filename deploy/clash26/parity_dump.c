// Reference outputs from the C PufferNet (src/puffercpu.c) for the parity test.
// Usage: parity_dump <weights.bin> <out.bin> [steps]
// Writes, per step: obs[OBS] then decoder output[NUM_ACTIONS + 1], all float32.
#include "../../src/puffercpu.c"

#define OBS 1750
#define NACT 577

static unsigned int lcg_state = 12345u;
static float lcg01(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 16777216.0f;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s weights.bin out.bin [steps]\n", argv[0]);
        return 1;
    }
    int steps = argc > 3 ? atoi(argv[3]) : 16;
    Weights* w = load_weights(argv[1]);
    if (!w) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    int act_sizes[] = {NACT};
    PufferNet* net = make_puffernet(w, 1, OBS, 768, 2, act_sizes, 1);
    float obs[OBS];
    float actions[1];
    float term[1] = {0.0f};
    FILE* out = fopen(argv[2], "wb");
    for (int t = 0; t < steps; t++) {
        // Sparse-ish obs in [-1, 1.5] so both MinGRU branches get exercised.
        for (int i = 0; i < OBS; i++) {
            float r = lcg01();
            obs[i] = (r < 0.7f) ? 0.0f : (lcg01() * 2.5f - 1.0f);
        }
        forward_puffernet(net, obs, actions, NULL, term);
        fwrite(obs, sizeof(float), OBS, out);
        fwrite(net->decoder->output, sizeof(float), NACT + 1, out);
    }
    fclose(out);
    return 0;
}
