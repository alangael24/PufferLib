// Reference observations/masks from the sim for test_obs.py.
// Builds a few hand-made states (no units), prints the state and the sim's obs + mask as JSON.
// Builds against either sim version (-I to the clash26.h wanted); the mask is printed in
// the flat deploy layout (wait, then 4 slots x GRID_CELLS), unpacking v4's packed mask.
#include "clash26.h"

#ifndef MASK_SIZE
#define MASK_SIZE NUM_ACTIONS
#endif
// Flat deploy action count: wait + 4 slots x cells (v4.4 adds an ability action we never take).
#define FLAT_N (1 + HAND_N * (NUM_ACTIONS > 1 + HAND_N * 300 ? GRID_CELLS : (NUM_ACTIONS - 1) / HAND_N))

// v4.6: our own plays this match, in order (card ids), for the own-cycle tail.
static int PLAYS[64];
static int N_PLAYS = 0;

#ifdef OBS_TAIL
// The deck rotation and played_mask of play_card(), without spawning anything.
static void cycle_play(Clash26* env, int slot) {
    Side* me = &env->sides[0];
    int cid = me->deck[slot];
    me->deck[slot] = me->deck[4];
    me->deck[4] = me->deck[5];
    me->deck[5] = me->deck[6];
    me->deck[6] = me->deck[7];
    me->deck[7] = (int8_t)cid;
    me->played_mask[cid] = 1;
    PLAYS[N_PLAYS++] = cid;
}
#endif

static void emit(Clash26* env, int last) {
    obs_t obs[OBS_SIZE];
    unsigned char sim_mask[MASK_SIZE];
    unsigned char mask[FLAT_N];
    compute_obs_for_side(env, 0, obs);
    compute_action_mask(env, 0, sim_mask);
#if NUM_ATNS == 2
    mask[0] = sim_mask[0];
    for (int s = 0; s < HAND_N; s++) {
        for (int c = 0; c < GRID_CELLS; c++) {
            mask[1 + s * GRID_CELLS + c] =
                (sim_mask[1 + s] && (sim_mask[CARD_ACT_N + c] & (1u << s))) ? 1 : 0;
        }
    }
#else
    memcpy(mask, sim_mask, NUM_ACTIONS);
#endif
    Side* me = &env->sides[0];
    Side* op = &env->sides[1];
    const Tower* t[6] = {&me->towers[TOWER_LEFT], &me->towers[TOWER_RIGHT],
        &me->towers[TOWER_KING], &op->towers[TOWER_LEFT], &op->towers[TOWER_RIGHT],
        &op->towers[TOWER_KING]};
    printf("{\"match_time\": %.6f, \"elixir\": %.6f, \"deck_id\": %d, \"belief\": %.6f, "
        "\"overflow\": %.6f, \"p0_level\": %d, \"p1_level\": %d, \"tower_levels\": [%d, %d], "
        "\"hand\": [%d, %d, %d, %d], \"next\": %d, \"hp\": [",
        env->match_time, me->elixir, me->deck_id, me->belief_elixir_hi, me->overflow_timer,
        env->p0_level, env->p1_level, me->tower_level, op->tower_level,
        me->deck[0], me->deck[1], me->deck[2], me->deck[3], me->deck[4]);
    for (int i = 0; i < 6; i++) printf("%s%.6f", i ? ", " : "", t[i]->hp / t[i]->max_hp);
    printf("], \"plays\": [");
    for (int i = 0; i < N_PLAYS; i++) printf("%s%d", i ? ", " : "", PLAYS[i]);
    printf("], \"alive\": [");
    for (int i = 0; i < 6; i++) printf("%s%d", i ? ", " : "", t[i]->alive);
    printf("], \"obs\": [");
    for (int i = 0; i < OBS_SIZE; i++) printf("%s%.7g", i ? ", " : "", obs[i]);
    printf("], \"mask\": [");
    for (int i = 0; i < FLAT_N; i++) printf("%s%d", i ? ", " : "", mask[i]);
    printf("]}%s\n", last ? "" : ",");
}

static void kill_tower(Tower* t) {
    t->hp = 0.0f;
    t->alive = 0;
}

int main(void) {
    obs_t obs[2][OBS_SIZE];
    unsigned char mask[2][MASK_SIZE];
    float act[2][NUM_ATNS] = {{0}}, rew[2] = {0, 0}, term[2] = {0, 0};
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", DECK_HOG26);
    dict_set(&kw, "p1_deck", DECK_LAVALOON);
    Env env;
    memset(&env, 0, sizeof(env));
    env.rng = 7;
    puf_init(&env, &kw);
    for (int i = 0; i < 2; i++) {
        env.agents[i].observations = obs[i];
        env.agents[i].actions = act[i];
        env.agents[i].rewards = &rew[i];
        env.agents[i].terminals = &term[i];
        env.agents[i].action_mask = mask[i];
    }
    printf("[\n");
    // 1. Fresh match.
    puf_reset(&env);
    emit(&env, 0);
    // 2. Mid match: damaged towers, 3.4 elixir, double elixir.
    puf_reset(&env);
    env.match_time = 130.0f;
    env.sides[0].elixir = 3.4f;
    env.sides[0].towers[TOWER_LEFT].hp *= 0.55f;
    env.sides[1].towers[TOWER_RIGHT].hp *= 0.3f;
    emit(&env, 0);
    // 3. Enemy left princess down (left pocket open, king active), full elixir, overtime.
    puf_reset(&env);
    env.match_time = 200.0f;
    env.sides[0].elixir = 10.0f;
    kill_tower(&env.sides[1].towers[TOWER_LEFT]);
    env.sides[1].towers[TOWER_KING].active = 1;
    env.sides[0].crowns = 1;
    emit(&env, 0);
    // 4. Both enemy princesses down, our right princess down, 7 elixir, triple elixir.
    puf_reset(&env);
    env.match_time = 250.0f;
    env.sides[0].elixir = 7.0f;
    kill_tower(&env.sides[1].towers[TOWER_LEFT]);
    kill_tower(&env.sides[1].towers[TOWER_RIGHT]);
    kill_tower(&env.sides[0].towers[TOWER_RIGHT]);
    env.sides[1].towers[TOWER_KING].active = 1;
    env.sides[0].towers[TOWER_KING].active = 1;
    env.sides[0].crowns = 2;
    env.sides[1].crowns = 1;
    emit(&env, 0);
    // 5. Deploy deck (GIANTBEAT), mid match, 5.2 elixir.
    env.p0_deck = DECK_GIANTBEAT;
    puf_reset(&env);
    env.match_time = 60.0f;
    env.sides[0].elixir = 5.2f;
    emit(&env, 0);
    // 6. Deploy deck with card levels: our "custom low-level" profile vs a Lv 5 opponent,
    //    our left princess damaged.
    env.p0_level = -1;
    env.p1_level = 5;
    puf_reset(&env);
    env.match_time = 95.0f;
    env.sides[0].elixir = 7.5f;
    env.sides[0].towers[TOWER_LEFT].hp *= 0.4f;
    env.sides[1].towers[TOWER_RIGHT].hp *= 0.7f;
#ifdef OBS_TAIL
    emit(&env, 0);
    // 7. v4.6 own cycle: 2 plays (one card of the 3 after next still unknown), then 5 more
    //    (all known, one card played twice).
    puf_reset(&env);
    env.match_time = 40.0f;
    env.sides[0].elixir = 6.0f;
    N_PLAYS = 0;
    cycle_play(&env, 1);
    cycle_play(&env, 3);
    emit(&env, 0);
    for (int k = 0; k < 5; k++) {
        cycle_play(&env, k % HAND_N);
    }
    emit(&env, 1);
#else
    emit(&env, 1);
#endif
    printf("]\n");
    return 0;
}
