// Dump the clash26 card specs, card semantic features, meta decks and level tables as
// JSON, so the Python observation builder uses the exact numbers the policy trained on.
// Built and run by gen_specs.sh -> deploy/clash26/specs.json.
#include "clash26.h"

static void print_floats(const char* name, const float* v, int n, int last) {
    printf("  \"%s\": [", name);
    for (int i = 0; i < n; i++) {
        printf("%s%.9g", i ? ", " : "", v[i]);
    }
    printf("]%s\n", last ? "" : ",");
}

int main(void) {
    c26_init_tables();  // semantic tables are built lazily since the header switched to them
    printf("{\n  \"num_cards\": %d,\n  \"num_decks\": %d,\n  \"num_unit_types\": %d,\n",
        NUM_CARDS, NUM_DECKS, NUM_UNIT_TYPES);
#ifdef CARD_ACT_ABILITY
    // v4.4: 21 globals (3 champion features), entity ids keep the v4 numbering (obs_uid).
    static Env env;
    for (int s = 0; s < 2; s++) {
        env.sides[s].elixir = 100.0f;
        env.sides[s].last_card = -1;
        env.sides[s].champ_unit = -1;
        for (int c = 0; c < NUM_UNIT_TYPES; c++) {
            env.sides[s].card_scale[c] = 1.0f;
        }
    }
#ifdef OBS_TAIL
    const char* lay = "v46";
#else
    const char* lay = "v44";
#endif
    printf("  \"layout\": \"%s\",\n  \"obs_global\": %d,\n  \"obs_size\": %d,\n",
        lay, OBS_GLOBAL, OBS_SIZE);
    printf("  \"obs_uid\": [");
    for (int t = 0; t < NUM_UNIT_TYPES; t++) {
        printf("%s%.9g", t ? ", " : "", c26_obs_uid(t));
    }
    printf("],\n  \"unit_names\": [");
    for (int t = 0; t < NUM_UNIT_TYPES; t++) {
        printf("%s\"%s\"", t ? ", " : "", CARDS[t].name);
    }
    printf("],\n");
#else
    printf("  \"layout\": \"v4\",\n  \"obs_global\": 18,\n");
#endif
    // compute_obs_for_side() sorts the entity list (allies front-to-back, enemies
    // closest-first) since the 45-card version.
    printf("  \"entity_sorted\": 1,\n");
    // Level tables: index = level (1..15); index 0 is the level-11 default.
    print_floats("level_scale", CARD_LVL_SCALE, 16, 0);
    print_floats("tower_princess_hp", TOWER_PRINCESS_HP, 16, 0);
    print_floats("tower_king_hp", TOWER_KING_HP, 16, 0);
    printf("  \"cards\": [\n");
    for (int c = 0; c < NUM_CARDS; c++) {
        const CardSpec* cs = &CARDS[c];
        float sem[CARD_SEM_FEAT];
#ifdef CARD_ACT_ABILITY
        obs_t semo[CARD_SEM_FEAT];
        write_card_sem_features(semo, &env, 0, c);       // affordable, level 11; Python rescales
        for (int i = 0; i < CARD_SEM_FEAT; i++) {
            sem[i] = (float)semo[i];
        }
#else
        write_card_sem_features(sem, c, 100.0f, 1.0f);  // affordable, level 11; Python rescales
#endif
        float dps = (cs->hit_speed > 0.01f) ? (cs->dmg / cs->hit_speed) : cs->dmg;
        printf("    {\"id\": %d, \"cost\": %g, \"flags\": %d, \"footprint\": %g, "
            "\"hp\": %.9g, \"dps\": %.9g, \"sem\": [",
            c, cs->cost, cs->flags, cs->footprint, cs->hp, dps);
        for (int i = 0; i < CARD_SEM_FEAT; i++) {
            printf("%s%.9g", i ? ", " : "", sem[i]);
        }
        printf("]}%s\n", c + 1 < NUM_CARDS ? "," : "");
    }
    printf("  ],\n  \"decks\": [\n");
    for (int d = 0; d < NUM_DECKS; d++) {
        printf("    {\"id\": %d, \"name\": \"%s\", \"cards\": [", d, DECK_NAMES[d]);
        for (int i = 0; i < DECK_N; i++) {
            printf("%s%d", i ? ", " : "", META_DECKS[d][i]);
        }
        printf("]}%s\n", d + 1 < NUM_DECKS ? "," : "");
    }
    printf("  ]\n}\n");
    return 0;
}
