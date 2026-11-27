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
    printf("{\n  \"num_cards\": %d,\n  \"num_decks\": %d,\n", NUM_CARDS, NUM_DECKS);
    // Level tables: index = level (1..15); index 0 is the level-11 default.
    print_floats("level_scale", CARD_LVL_SCALE, 16, 0);
    print_floats("tower_princess_hp", TOWER_PRINCESS_HP, 16, 0);
    print_floats("tower_king_hp", TOWER_KING_HP, 16, 0);
    printf("  \"cards\": [\n");
    for (int c = 0; c < NUM_CARDS; c++) {
        const CardSpec* cs = &CARDS[c];
        float sem[CARD_SEM_FEAT];
        write_card_sem_features(sem, c, 100.0f, 1.0f);  // affordable, level 11; Python rescales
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
