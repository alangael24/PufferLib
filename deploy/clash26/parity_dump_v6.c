// Reference outputs of the v6 Clash26 U-Net in C (built with -DCLASH26_V6; the 84-float
// privileged critic tail is left at zero, as the deploy feeds it). Otherwise as below:
// Reference outputs of the v4.6 Clash26 U-Net in C (src/puffercpu.c forward_clash26, the net
// h2h.c and the CPU eval run) for the parity test against deploy/clash26/policy.py.
// Usage: parity_dump_v6 <weights.bin> <out.bin> [steps]
// Writes, per step: obs[OBS] then logits[C26CPU_DEC_OUT] (6 card logits with the champion
// ability last, 4 x 576 tile logits, value), all float32. Steps share the recurrent state.
//   cc -O2 -DCLASH26_V6 -o /tmp/parity_dump_v6 deploy/clash26/parity_dump_v6.c -lm
#ifndef CLASH26_V6
#define CLASH26_V6
#endif
#include "../../src/puffercpu.c"

#define OBS (C26CPU_GRID_END + C26CPU_ENT_DIM)
#define OBS_ALL (OBS + C26CPU_PRIV_DIM)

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
    Clash26Net* net = init_clash26_net(w, 1, 512, 2);
    net->hard = 1;
    static float obs[OBS_ALL];
    static unsigned char mask[C26CPU_MASK_SIZE];
    memset(mask, 0xff, sizeof(mask));
    float actions[2];
    float term[1] = {0.0f};
    FILE* out = fopen(argv[2], "wb");
    for (int t = 0; t < steps; t++) {
        // Sparse obs in [-1, 1.5] so every branch (conv, entities, tail, MinGRU) is exercised.
        for (int i = 0; i < OBS; i++) {
            float r = lcg01();
            obs[i] = (r < 0.7f) ? 0.0f : (lcg01() * 2.5f - 1.0f);
        }
        forward_clash26(net, obs, term, actions, mask);
        fwrite(obs, sizeof(float), OBS, out);
        fwrite(net->logits, sizeof(float), C26CPU_DEC_OUT, out);
    }
    fclose(out);
    return 0;
}
