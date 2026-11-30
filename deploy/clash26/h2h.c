// Head-to-head evaluation of v4.4 checkpoints in the 109-card sim (CPU net of puffercpu.c).
// Each candidate plays OUR deck (GIANTBEAT at the user's levels) against the 8 Trainer Gary
// decks recorded in Training Camp (cards and towers level 4), with a common opponent:
//   opp = "bot"     the sim's META-PRO scripted bot, or
//   opp = <ckpt>    a fixed v4.4 checkpoint playing Gary's side.
//
//   cc -O3 -fopenmp -DPUFFER_CLASH26 -Iocean/clash26 -Isrc -Iraylib-5.5_macos/include \
//      deploy/clash26/h2h.c raylib-5.5_macos/lib/libraylib.a <frameworks> -lm -o /tmp/h2h
//   /tmp/h2h <games> <opp: bot|ckpt> <cand1.bin> [cand2.bin ...]
// Prints per candidate: win / draw / loss %, mean crowns for / against, a 95% interval, and
// the elixir trade (our side's elixir-equity gain over the match: elixir in the bank plus
// what is alive on the board, minus the opponent's).
// H2H_SCEN=k starts every match from scenario k with our side as the one it is about:
//   H2H_SCEN=1  a push at the bridge against us (we defend: side 1 attacks)
//   H2H_SCEN=7  our counterpush after a defence
// H2H_DRILL=n (v4.6 sims): n interaction drills per threat card, our side defending against the
// threat (attacker: Gary's deck + the threat, played by the opponent policy or bot). Prints
// per threat the defence score (0.5 = even; elixir traded minus tower HP lost, sigmoid), the
// princess tower HP lost (fraction of a tower), the elixir traded and the elixir the defender
// spent (over-defending shows as high spend for a cheap threat).
// H2H_WAVE2=1 gives every drill a second wave (half the time in the other lane).
// H2H_ATTACK=1 with H2H_SCEN=1: our side pushes and the opponent defends.
// H2H_MIRROR=1: the opponent plays our GIANTBEAT at our levels instead of the Gary decks.
// Full matches also print our play metrics: damage spells per game and the share cast as a
// double (<= 1.5 s after another of ours within 4 tiles), elixir per game in offensive pushes,
// the share of it in pushes that never damaged a tower, and how much of that was added after
// the push's first card (h2h_play_metrics).
// H2H_ONLY="Royal Giant,Goblin Giant" runs only those threats (card names as printed).
// H2H_SPLIT=1 adds two rows per threat: the threat spawned before mid-bridge (ego y < 16 of
// the attacker) and from mid-bridge on (16-18.5, already over the river).
#include "clash26.h"
#include "puffercpu.c"

#define N_GARY 10   // 8 Trainer Gary + 2 Trainer Paul decks seen in Training Camp
static const int GARY[N_GARY][DECK_N] = {
    {CARD_MUSK, CARD_MPEKKA, CARD_SPEAR_GOBLINS, CARD_FIREBALL, CARD_SKEL, CARD_ARCHERS, CARD_GOBLINS, CARD_GIANT},
    {CARD_MUSK, CARD_ARCHERS, CARD_SPEAR_GOBLINS, CARD_FIREBALL, CARD_BOMBER, CARD_GOBLINS, CARD_MPEKKA, CARD_GIANT},
    {CARD_MUSK, CARD_ARCHERS, CARD_BOMBER, CARD_SPEAR_GOBLINS, CARD_GIANT, CARD_GOBLIN_CAGE, CARD_ARROWS, CARD_SKEL},
    {CARD_MPEKKA, CARD_MUSK, CARD_GIANT, CARD_GOBLINS, CARD_ARCHERS, CARD_TOMB, CARD_SPEAR_GOBLINS, CARD_FIREBALL},
    {CARD_MUSK, CARD_GOBLINS, CARD_ARCHERS, CARD_FIREBALL, CARD_GIANT, CARD_MPEKKA, CARD_ARROWS, CARD_LOG},
    {CARD_GIANT, CARD_MUSK, CARD_MPEKKA, CARD_GOBLINS, CARD_CANNON, CARD_ARCHERS, CARD_ARROWS, CARD_SPEAR_GOBLINS},
    {CARD_MPEKKA, CARD_BOMBER, CARD_ARCHERS, CARD_SPEAR_GOBLINS, CARD_ARROWS, CARD_FIREBALL, CARD_GOBLINS, CARD_GIANT},
    {CARD_ARCHERS, CARD_GIANT, CARD_GOBLINS, CARD_SPEAR_GOBLINS, CARD_BOMBER, CARD_FIREBALL, CARD_MPEKKA, CARD_MUSK},
    {CARD_ARCHERS, CARD_SKEL, CARD_MUSK, CARD_FIREBALL, CARD_MMINION, CARD_BARBS, CARD_CANNON, CARD_MPEKKA},
    {CARD_CANNON, CARD_BARBS, CARD_ARCHERS, CARD_SKEL, CARD_FIREBALL, CARD_MUSK, CARD_MMINION, CARD_LOG},
};

// Our side: GIANTBEAT at the user's levels (Giant 4, Musk 5, Skel 2, Arrows 6, Archers 4,
// Valk 5, Minions 1, Fireball 4, towers 4). Gary: every card and tower level 4.
// General strength: both sides random decks (15 fixed + procedural over the 109 cards),
// every card and tower at level 11. Deck choice depends only on the game seed, so the
// reversed job (B on side 0) replays the same deck pairs with the roles swapped.
static void setup_general(Env* env, unsigned int* rng) {
    for (int s = 0; s < 2; s++) {
        int d = (int)(rand_r(rng) % (unsigned)(NUM_DECKS + 1));   // NUM_DECKS = procedural
        unsigned int keep = env->rng;
        env->rng = *rng + 31u * (unsigned)s;
        init_side_level(env, s, d, 11);
        env->rng = keep;
    }
    env->side_delay[0] = env->side_delay[1] = 1.0f;
    env->last_potential[0] = state_potential(env, 0);
    env->last_potential[1] = state_potential(env, 1);
    sync_obs_and_masks(env);
}

static void setup_match(Env* env, int gary, unsigned int* rng) {
    if (getenv("H2H_MODE") && strcmp(getenv("H2H_MODE"), "general") == 0) {
        setup_general(env, rng);
        return;
    }
    init_side_level(env, 0, DECK_GIANTBEAT, -1);
    env->sides[0].card_scale[CARD_ARROWS] = CARD_LVL_SCALE[6];
    if (getenv("H2H_MIRROR") && atoi(getenv("H2H_MIRROR")) > 0) {
        // Mirror: the opponent plays our deck at our levels too (policy vs policy, same cards).
        init_side_level(env, 1, DECK_GIANTBEAT, -1);
        env->sides[1].card_scale[CARD_ARROWS] = CARD_LVL_SCALE[6];
        env->side_delay[0] = env->side_delay[1] = 1.0f;
        env->last_potential[0] = state_potential(env, 0);
        env->last_potential[1] = state_potential(env, 1);
        sync_obs_and_masks(env);
        return;
    }
    init_side_level(env, 1, DECK_GIANTBEAT, 4);
    Side* s = &env->sides[1];
    for (int i = 0; i < DECK_N; i++) {
        s->deck[i] = (int8_t)GARY[gary][i];
    }
    for (int i = DECK_N - 1; i > 0; i--) {
        int j = (int)(rand_r(rng) % (unsigned)(i + 1));
        int8_t t = s->deck[i];
        s->deck[i] = s->deck[j];
        s->deck[j] = t;
    }
    s->deck_id = DECK_PROC;
    env->side_delay[0] = env->side_delay[1] = 1.0f;
    env->last_potential[0] = state_potential(env, 0);
    env->last_potential[1] = state_potential(env, 1);
    sync_obs_and_masks(env);
}

typedef struct {
    int win, draw, loss;
    double crowns_for, crowns_against, trade;
    double spells, doubles;                    // our damage spells; a 2nd one soon after, same spot
    double push_elx, failed_elx, failed_more;  // elixir in pushes; in ones that never hit a tower;
                                               // and after the push's first card in those
} Res;

// Play metrics for our side (0), from the plays it makes in a full match:
// - double spell: a damage spell cast <= 1.5 s after another of ours, within 4 tiles of it;
// - push: our offensive plays (a troop at ego y >= 12 or a building-targeter anywhere, a spell
//   on the enemy half, y >= 16) grouped while < 8 s apart. A push fails when no enemy tower
//   loses HP from its first card to 12 s after its last. "More" is the elixir it kept adding
//   after its first card: what was spent on an attack that was already not getting through.
#define H2H_MAXP 256
typedef struct { float t, x, y, cost; int spell, off; } H2HPlay;

static void h2h_play_metrics(const H2HPlay* pl, int np, const float* dmg_t, int nd, Res* r) {
    for (int i = 0; i < np; i++) {
        if (!pl[i].spell) {
            continue;
        }
        r->spells += 1.0;
        for (int j = i - 1; j >= 0; j--) {
            if (pl[i].t - pl[j].t > 1.5f) {
                break;
            }
            if (pl[j].spell && hypotf(pl[i].x - pl[j].x, pl[i].y - pl[j].y) <= 4.0f) {
                r->doubles += 1.0;
                break;
            }
        }
    }
    for (int i = 0; i < np;) {
        if (!pl[i].off) {
            i++;
            continue;
        }
        int j = i, last = i;
        double elx = 0.0, more = 0.0;
        while (j < np && pl[j].t - pl[last].t < 8.0f) {
            if (pl[j].off) {
                elx += pl[j].cost;
                more += (j != i) ? pl[j].cost : 0.0;
                last = j;
            }
            j++;
        }
        int hit = 0;
        for (int k = 0; k < nd && !hit; k++) {
            hit = dmg_t[k] >= pl[i].t && dmg_t[k] <= pl[last].t + 12.0f;
        }
        r->push_elx += elx;
        if (!hit) {
            r->failed_elx += elx;
            r->failed_more += more;
        }
        i = last + 1;
    }
}

// H2H_SCEN: start from a scenario. In the push scenario the side it is "about" attacks, so
// our side (0) defends when it is about side 1; in the counterpush it is about us.
static void apply_h2h_scenario(Env* env) {
    const char* e = getenv("H2H_SCEN");
    int k = e ? atoi(e) : 0;
    if (k <= 0) {
        return;
    }
    env->scen_force = k;
    // H2H_ATTACK=1: in the push scenario our side is the one pushing (side 1 defends).
    int attack = getenv("H2H_ATTACK") && atoi(getenv("H2H_ATTACK")) > 0;
    env->scen_side = (k == C26_SCEN_PUSH && !attack) ? 1 : 0;
    c26_apply_scenario(env);
    env->scen_force = 0;
    env->last_potential[0] = state_potential(env, 0);
    env->last_potential[1] = state_potential(env, 1);
    sync_obs_and_masks(env);
}

static Res run(const char* cand, const char* opp, int games, unsigned int seed) {
    int win = 0, draw = 0, loss = 0;
    double cf = 0.0, ca = 0.0, tr = 0.0;
    double m_sp = 0.0, m_db = 0.0, m_pe = 0.0, m_fe = 0.0, m_fm = 0.0;
    int bot = strcmp(opp, "bot") == 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:win, draw, loss, cf, ca, tr, m_sp, m_db, m_pe, m_fe, m_fm)
    for (int g = 0; g < games; g++) {
        obs_t (*obs)[OBS_SIZE] = malloc(2 * sizeof(*obs));
        unsigned char mask[2][MASK_SIZE];
        float act[2][NUM_ATNS] = {{0, 0}, {0, 0}};
        float rew[2] = {0, 0}, term[2] = {0, 0}, zero[1] = {0};
        Dict kw = {0};
        dict_set(&kw, "num_agents", bot ? 1 : 2);
        dict_set(&kw, "num_bots", bot ? 1 : 0);
        dict_set(&kw, "bot_policy", 3);
        dict_set(&kw, "deploy_delay", 1.0f);
        dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
        dict_set(&kw, "p1_deck", DECK_GIANTBEAT);
        dict_set(&kw, "trade_value_scale", 1e-6f);   // only to log the trade
        Env* env = calloc(1, sizeof(Env));
        env->rng = seed + 7919u * (unsigned)g;
        puf_init(env, &kw);
        for (int i = 0; i < 2; i++) {
            env->agents[i].observations = obs[i];
            env->agents[i].actions = act[i];
            env->agents[i].rewards = &rew[i];
            env->agents[i].terminals = &term[i];
            env->agents[i].action_mask = mask[i];
        }
        puf_reset(env);
        unsigned int rng = env->rng;
        setup_match(env, g % N_GARY, &rng);
        apply_h2h_scenario(env);
        env->last_trade = c26_trade_potential(env);
        env->trade_sum0 = 0.0f;
        Weights* wa = load_weights(cand);
        Clash26Net* na = init_clash26_net(wa, 1, 512, 2);
        na->hard = 0;
        Clash26Net* nb = NULL;
        Weights* wb = NULL;
        if (!bot) {
            wb = load_weights(opp);
            nb = init_clash26_net(wb, 1, 512, 2);
            nb->hard = 0;
        }
        float p0 = env->log.policy_0_score, c0 = env->log.crowns_0, c1 = env->log.crowns_1;
        float n0 = env->log.n, t0 = env->log.trade_0;
        srand(seed + (unsigned)g);
        H2HPlay* pl = calloc(H2H_MAXP, sizeof(H2HPlay));
        float* dmg_t = calloc(4096, sizeof(float));
        int np = 0, nd = 0;
        for (int t = 0; t < 2000; t++) {
            forward_clash26(na, (const float*)obs[0], zero, act[0], mask[0]);
            if (nb) {
                forward_clash26(nb, (const float*)obs[1], zero, act[1], mask[1]);
            }
            int slot = (int)act[0][0] - 1, cid = -1, tile = (int)act[0][1];
            if (slot >= 0 && slot < HAND_N) {
                cid = env->sides[0].deck[slot];
            }
            float tw0 = 0.0f;
            for (int q = 0; q < 3; q++) {
                tw0 += env->sides[1].towers[q].hp;
            }
            float tnow = env->match_time;
            puf_step(env);
            if (cid >= 0 && env->sides[0].deck[slot] != cid && np < H2H_MAXP) {
                // The card left the hand: it was played on `tile` (ego cell of side 0).
                H2HPlay* p = &pl[np++];
                p->t = tnow;
                p->x = (float)(tile % GRID_X) + 0.5f;
                p->y = (float)(tile / GRID_X) + 0.5f;
                p->cost = CARDS[cid].cost;
                p->spell = c26_spell_valued(cid);
                p->off = p->spell ? (p->y >= 16.0f)
                    : ((CARDS[cid].flags & F_SPELL) == 0
                        && (p->y >= 12.0f || (CARDS[cid].flags & F_TGT_BLDG)));
            }
            float tw1 = 0.0f;
            for (int q = 0; q < 3; q++) {
                tw1 += env->sides[1].towers[q].hp;
            }
            if (tw1 < tw0 - 1e-3f && nd < 4096) {
                dmg_t[nd++] = tnow;
            }
            if (env->log.n > n0) {
                break;
            }
        }
        Res pm = {0};
        h2h_play_metrics(pl, np, dmg_t, nd, &pm);
        m_sp += pm.spells;
        m_db += pm.doubles;
        m_pe += pm.push_elx;
        m_fe += pm.failed_elx;
        m_fm += pm.failed_more;
        free(pl);
        free(dmg_t);
        float k = (float)env->num_agents;
        float s0 = (env->log.policy_0_score - p0) / k;
        win += s0 > 0.75f;
        loss += s0 < 0.25f;
        draw += s0 >= 0.25f && s0 <= 0.75f;
        cf += (env->log.crowns_0 - c0) / k;
        ca += (env->log.crowns_1 - c1) / k;
        tr += (env->log.trade_0 - t0) / k;
        free_clash26_net(na);
        free(wa);
        if (nb) {
            free_clash26_net(nb);
            free(wb);
        }
        free(env);
        free(obs);
    }
    Res r = {win, draw, loss, cf, ca, tr, m_sp, m_db, m_pe, m_fe, m_fm};
    return r;
}

#ifdef OBS_TAIL
static const int THREATS[] = {
    CARD_HOG, CARD_BARBS, CARD_BALLOON, CARD_GIANT, CARD_MPEKKA, CARD_PEKKA, CARD_GOLEM,
    CARD_RG, CARD_ELITE_BARBARIANS, CARD_MINION_HORDE, CARD_MINIONS, CARD_SKARMY, CARD_BATS,
    CARD_LAVA, CARD_PRINCE, CARD_DPRINCE, CARD_KNIGHT, CARD_VALK, CARD_MUSK, CARD_WIZARD,
    CARD_BABYDRAG, CARD_MEGA_KNIGHT, CARD_ROYAL_HOGS, CARD_BANDIT, CARD_RAM_RIDER,
    CARD_GOBLIN_GIANT, CARD_ELECTRO_GIANT, CARD_GIANT_SKELETON, CARD_GOBLINS, CARD_SPEAR_GOBLINS,
};
#define N_THREATS ((int)(sizeof(THREATS) / sizeof(THREATS[0])))

// Clear the board left by puf_reset, then start a drill on the decks setup_match chose.
static void start_drill(Env* env, int threat) {
    memset(env->units, 0, sizeof(env->units));
    env->units_hi = 0;
    env->n_projs = env->n_logs = env->n_zones = env->n_pending = 0;
    env->drill_force = threat;
    env->drill_side = 0;
    c26_apply_drill(env);
    env->last_potential[0] = state_potential(env, 0);
    env->last_potential[1] = state_potential(env, 1);
    env->last_trade = c26_trade_potential(env);
    sync_obs_and_masks(env);
}

static void run_drills(const char* cand, const char* opp, int games, unsigned int seed) {
    int bot = strcmp(opp, "bot") == 0;
    double tot_s = 0.0, tot_d = 0.0, tot_e = 0.0, tot_p = 0.0;
    int wave2 = getenv("H2H_WAVE2") && atoi(getenv("H2H_WAVE2")) > 0;
    const char* only = getenv("H2H_ONLY");
    int split = getenv("H2H_SPLIT") && atoi(getenv("H2H_SPLIT")) > 0;
    int n_run = 0;
    printf("%s\n  %-20s %7s %9s %8s %7s\n", cand, "threat", "score", "tower", "elixir", "spent");
    for (int k = 0; k < N_THREATS; k++) {
        if (only) {     // exact names: ",Royal Giant," must appear in ",<H2H_ONLY>,"
            char list[512], key[96];
            snprintf(list, sizeof(list), ",%s,", only);
            snprintf(key, sizeof(key), ",%s,", CARDS[THREATS[k]].name);
            if (!strstr(list, key)) {
                continue;
            }
        }
        n_run++;
        double ss = 0.0, sd = 0.0, se = 0.0, sp = 0.0;
        double fn = 0.0, fs = 0.0, fd = 0.0, fe = 0.0, fp = 0.0;   // spawned from mid-bridge on
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:ss, sd, se, sp, fn, fs, fd, fe, fp)
        for (int g = 0; g < games; g++) {
            obs_t (*obs)[OBS_SIZE] = malloc(2 * sizeof(*obs));
            unsigned char mask[2][MASK_SIZE];
            float act[2][NUM_ATNS] = {{0, 0}, {0, 0}};
            float rew[2] = {0, 0}, term[2] = {0, 0}, zero[1] = {0};
            Dict kw = {0};
            dict_set(&kw, "num_agents", bot ? 1 : 2);
            dict_set(&kw, "num_bots", bot ? 1 : 0);
            dict_set(&kw, "bot_policy", 3);
            dict_set(&kw, "deploy_delay", 1.0f);
            dict_set(&kw, "p0_deck", DECK_GIANTBEAT);
            dict_set(&kw, "p1_deck", DECK_GIANTBEAT);
            Env* env = calloc(1, sizeof(Env));
            env->rng = seed + 7919u * (unsigned)g + 104729u * (unsigned)k;
            puf_init(env, &kw);
            env->drill_wave2 = wave2 ? 1.0f : 0.0f;
            for (int i = 0; i < 2; i++) {
                env->agents[i].observations = obs[i];
                env->agents[i].actions = act[i];
                env->agents[i].rewards = &rew[i];
                env->agents[i].terminals = &term[i];
                env->agents[i].action_mask = mask[i];
            }
            puf_reset(env);
            unsigned int rng = env->rng;
            setup_match(env, g % N_GARY, &rng);
            start_drill(env, THREATS[k]);
            // The threat is the attacker's first unit (the board was cleared before the drill).
            float spawn_y = 0.0f;
            for (int u = 0; u < env->units_hi; u++) {
                const Unit* un = &env->units[u];
                if (un->alive && un->owner == 1 - env->drill_def) {
                    float ex;
                    world_to_ego(un->owner, un->x, un->y, &ex, &spawn_y);
                    break;
                }
            }
            int far = spawn_y >= 16.0f;
            Weights* wa = load_weights(cand);
            Clash26Net* na = init_clash26_net(wa, 1, 512, 2);
            na->hard = 0;
            Clash26Net* nb = NULL;
            Weights* wb = NULL;
            if (!bot) {
                wb = load_weights(opp);
                nb = init_clash26_net(wb, 1, 512, 2);
                nb->hard = 0;
            }
            srand(seed + (unsigned)g);
            int done0 = env->drills_done;
            for (int t = 0; t < 600 && env->drills_done == done0; t++) {
                forward_clash26(na, (const float*)obs[0], zero, act[0], mask[0]);
                if (nb) {
                    forward_clash26(nb, (const float*)obs[1], zero, act[1], mask[1]);
                }
                puf_step(env);
            }
            ss += env->last_drill_s;
            sd += env->last_drill_dmg;
            se += env->last_drill_eq;
            sp += env->last_drill_spent;
            if (far) {
                fn += 1.0;
                fs += env->last_drill_s;
                fd += env->last_drill_dmg;
                fe += env->last_drill_eq;
                fp += env->last_drill_spent;
            }
            free_clash26_net(na);
            free(wa);
            if (nb) {
                free_clash26_net(nb);
                free(wb);
            }
            free(env);
            free(obs);
        }
        printf("  %-20s %7.3f %8.1f%% %+8.2f %7.2f\n", CARDS[THREATS[k]].name, ss / games,
            100.0 * sd / games, se / games, sp / games);
        if (split) {
            double nn = games - fn;
            if (nn > 0) {
                printf("    y<16  (n=%3.0f)     %7.3f %8.1f%% %+8.2f %7.2f\n", nn, (ss - fs) / nn,
                    100.0 * (sd - fd) / nn, (se - fe) / nn, (sp - fp) / nn);
            }
            if (fn > 0) {
                printf("    y>=16 (n=%3.0f)     %7.3f %8.1f%% %+8.2f %7.2f\n", fn, fs / fn,
                    100.0 * fd / fn, fe / fn, fp / fn);
            }
        }
        fflush(stdout);
        tot_s += ss / games;
        tot_d += sd / games;
        tot_e += se / games;
        tot_p += sp / games;
    }
    n_run = n_run > 0 ? n_run : 1;
    printf("  %-20s %7.3f %8.1f%% %+8.2f %7.2f\n", "MEAN", tot_s / n_run,
        100.0 * tot_d / n_run, tot_e / n_run, tot_p / n_run);
}
#endif

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: h2h <games> <bot|opp.bin> <cand.bin>...\n");
        return 1;
    }
    int games = atoi(argv[1]);
#ifdef OBS_TAIL
    if (getenv("H2H_DRILL")) {
        unsigned int seed = getenv("H2H_SEED") ? (unsigned int)atoi(getenv("H2H_SEED")) : 12345u;
        printf("drills: our GIANTBEAT (user levels) defends, attacker %s with Gary decks (Lv 4), "
            "%d per threat\n", argv[2], games);
        for (int c = 3; c < argc; c++) {
            run_drills(argv[c], argv[2], games, seed);
        }
        return 0;
    }
#endif
    printf("our GIANTBEAT (user levels, Arrows 6) vs %s, opponent: %s, %d games each%s%s\n",
        getenv("H2H_MIRROR") ? "the same deck (mirror)" : "8 Trainer Gary decks (Lv 4)", argv[2], games, getenv("H2H_SCEN") ? ", scenario " : "", getenv("H2H_SCEN") ? getenv("H2H_SCEN") : "");
    for (int c = 3; c < argc; c++) {
        unsigned int seed = getenv("H2H_SEED") ? (unsigned int)atoi(getenv("H2H_SEED")) : 12345u;
        Res r = run(argv[c], argv[2], games, seed);
        double n = (double)games;
        double p = (r.win + 0.5 * r.draw) / n;
        double ci = 1.96 * sqrt(p * (1.0 - p) / n);
        printf("%-70s win %5.1f%%  draw %4.1f%%  loss %5.1f%%  score %.3f +- %.3f  crowns %.2f-%.2f  trade %+.2f\n",
            argv[c], 100.0 * r.win / n, 100.0 * r.draw / n, 100.0 * r.loss / n, p, ci,
            r.crowns_for / n, r.crowns_against / n, r.trade / n);
        printf("%-70s spells/game %.1f  double %.1f%%  push elixir/game %.1f  failed %.1f%% "
            "(%.1f/game, %.1f of it after the first card)\n", "",
            r.spells / n, 100.0 * r.doubles / fmax(1.0, r.spells), r.push_elx / n,
            100.0 * r.failed_elx / fmax(1.0, r.push_elx), r.failed_elx / n, r.failed_more / n);
        fflush(stdout);
    }
    return 0;
}
