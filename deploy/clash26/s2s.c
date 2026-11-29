// Thin C API over the clash26 sim for sim2sim tests (s2s.py loads it with ctypes).
// One env = our agent (side 0) vs a scripted bot (side 1). The Python side picks the
// action, so it can feed the policy either the sim's own observation or the one the
// deploy pipeline builds from perceivable state.
#include "clash26.h"

// Builds against either sim version. v3 and earlier: one flat action head (NUM_ATNS 1) and
// a NUM_ACTIONS-byte mask. v4: two heads (card 0..4, tile 0..GRID_CELLS-1) and a packed
// MASK_SIZE-byte mask (slot flags + one 4-bit slot bitmask per tile). The Python side always
// sees the flat layout: action 0 = wait, 1 + slot * GRID_CELLS + cell, and a flat mask.
#ifndef MASK_SIZE
#define MASK_SIZE NUM_ACTIONS
#endif

typedef struct {
    Env env;
    obs_t obs[OBS_SIZE];
    unsigned char mask[MASK_SIZE];
    float act[NUM_ATNS], rew, term;
    Dict kw;
    int opp_deck[DECK_N];   // custom opponent deck (card ids), used when has_opp_deck
    int has_opp_deck;
} S2S;

// Give side 1 the custom deck (shuffled like init_side) at the start of each match.
static void apply_opp_deck(S2S* s) {
    if (!s->has_opp_deck) {
        return;
    }
    Side* op = &s->env.sides[1];
    for (int i = 0; i < DECK_N; i++) {
        op->deck[i] = s->opp_deck[i];
    }
    for (int i = DECK_N - 1; i > 0; i--) {
        int j = (int)(rand_r(&s->env.rng) % (unsigned int)(i + 1));
        int tmp = op->deck[i];
        op->deck[i] = op->deck[j];
        op->deck[j] = tmp;
    }
}

// Fix the opponent's 8 cards for every following match (call right after s2s_new).
void s2s_set_opp_deck(S2S* s, const int* cards) {
    for (int i = 0; i < DECK_N; i++) {
        s->opp_deck[i] = cards[i];
    }
    s->has_opp_deck = 1;
    apply_opp_deck(s);
}

S2S* s2s_new(unsigned int seed, int p0_deck, int p1_deck, int bot_policy) {
    S2S* s = (S2S*)calloc(1, sizeof(S2S));
    dict_set(&s->kw, "num_agents", 1);
    dict_set(&s->kw, "num_bots", 1);
    dict_set(&s->kw, "bot_policy", bot_policy);
    dict_set(&s->kw, "deploy_delay", 1.0f);
    dict_set(&s->kw, "p0_deck", p0_deck);
    dict_set(&s->kw, "p1_deck", p1_deck);
    s->env.rng = seed;
    puf_init(&s->env, &s->kw);
    s->env.agents[0].observations = s->obs;
    s->env.agents[0].actions = s->act;
    s->env.agents[0].rewards = &s->rew;
    s->env.agents[0].terminals = &s->term;
    s->env.agents[0].action_mask = s->mask;
    puf_reset(&s->env);
    return s;
}

// Returns 1 when the step ended a match (the env has already reset for the next one).
int s2s_step(S2S* s, int action) {
#if NUM_ATNS == 2
    int ok = action > 0 && action < NUM_ACTIONS;
    s->act[0] = ok ? (float)(1 + (action - 1) / GRID_CELLS) : 0.0f;
    s->act[1] = ok ? (float)((action - 1) % GRID_CELLS) : 0.0f;
#else
    s->act[0] = (float)action;
#endif
    puf_step(&s->env);
    if (s->term > 0.5f) {
        apply_opp_deck(s);
    }
    return s->term > 0.5f;
}

// Sim mask -> flat NUM_ACTIONS mask (identity before v4).
static void flat_mask(const unsigned char* m, unsigned char* out) {
#if NUM_ATNS == 2
    out[0] = m[0];
    for (int sl = 0; sl < HAND_N; sl++) {
        unsigned char bit = (unsigned char)(1u << sl);
        for (int c = 0; c < GRID_CELLS; c++) {
            out[1 + sl * GRID_CELLS + c] = (m[1 + sl] && (m[CARD_ACT_N + c] & bit)) ? 1 : 0;
        }
    }
#else
    memcpy(out, m, NUM_ACTIONS);
#endif
}

void s2s_obs(S2S* s, float* obs, unsigned char* mask) {
    for (int i = 0; i < OBS_SIZE; i++) {
        obs[i] = (float)s->obs[i];
    }
    flat_mask(s->mask, mask);
}

// [OBS_SIZE, NUM_ACTIONS, GRID_X, GRID_Y, NUM_ATNS]: lets s2s.py check it loaded the
// library built for the checkpoint's grid.
void s2s_dims(int* out) {
    out[0] = OBS_SIZE;
    out[1] = NUM_ACTIONS;
    out[2] = GRID_X;
    out[3] = GRID_Y;
    out[4] = NUM_ATNS;
}

// What the deploy pipeline can perceive, in obs.py's state order:
// [match_time, elixir, hp x6, alive x6, hand x4 (card ids), next, deck_id]
void s2s_state(S2S* s, float* out) {
    Side* me = &s->env.sides[0];
    Side* op = &s->env.sides[1];
    const Tower* t[6] = {&me->towers[TOWER_LEFT], &me->towers[TOWER_RIGHT],
        &me->towers[TOWER_KING], &op->towers[TOWER_LEFT], &op->towers[TOWER_RIGHT],
        &op->towers[TOWER_KING]};
    out[0] = s->env.match_time;
    out[1] = me->elixir;
    for (int i = 0; i < 6; i++) {
        out[2 + i] = t[i]->hp / t[i]->max_hp;
        out[8 + i] = (float)t[i]->alive;
    }
    for (int i = 0; i < 5; i++) {
        out[14 + i] = (float)me->deck[i];
    }
    out[19] = (float)me->deck_id;
}

// Units side 0 can see (as compute_obs_for_side: hidden enemies skipped), 12 floats each:
// [ally, ego x, ego y, hp, max_hp, shield, air, targets buildings, building, card,
//  deploy_timer, has splash]. Returns the count (at most max_units).
int s2s_units(S2S* s, float* out, int max_units) {
    int n = 0;
    for (int i = 0; i < s->env.units_hi && n < max_units; i++) {
        const Unit* u = &s->env.units[i];
        if (!u->alive || (u->hidden && u->owner != 0)) {
            continue;
        }
        const CardSpec* cs = &CARDS[u->card];
        float ex, ey;
        world_to_ego(0, u->x, u->y, &ex, &ey);
        float* d = out + 12 * n++;
        d[0] = (float)(u->owner == 0);
        d[1] = ex;
        d[2] = ey;
        d[3] = u->hp;
        d[4] = u->max_hp;
        d[5] = u->shield;
        d[6] = (cs->flags & F_AIR) ? 1.0f : 0.0f;
        d[7] = (cs->flags & F_TGT_BLDG) ? 1.0f : 0.0f;
        d[8] = (cs->flags & F_BUILDING) ? 1.0f : 0.0f;
        d[9] = (float)u->card;
        d[10] = u->deploy_timer;
        d[11] = (cs->splash_rad > 0.0f) ? 1.0f : 0.0f;
    }
    return n;
}

// Card / tower levels for both sides (as the p0_level / p1_level kwargs); takes effect
// from the next match, so this also resets.
void s2s_set_levels(S2S* s, int p0_level, int p1_level) {
    s->env.p0_level = p0_level;
    s->env.p1_level = p1_level;
    puf_reset(&s->env);
    apply_opp_deck(s);
}

// [games, wins (draw = 0.5), crown diff sum, crowns_0 sum, crowns_1 sum]
void s2s_log(S2S* s, float* out) {
    out[0] = s->env.log.n;
    out[1] = s->env.log.perf;
    out[2] = s->env.log.score;
    out[3] = s->env.log.crowns_0;
    out[4] = s->env.log.crowns_1;
}
