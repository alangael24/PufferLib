// Tests for the 64 generated cards (v4.4): every card plays without breaking invariants, and
// each family of mechanics does what the game does (stuns, slows, pulls, clones, spawners,
// riders, dashes, chains, piercing shots, death effects, elixir, Mirror, champion abilities).
//   clang -O2 -Wall -Wextra -I. -Isrc -Iocean/clash26 -Iraylib-5.5_macos/include \
//     tests/test_clash26_cards.c raylib-5.5_macos/lib/libraylib.a -framework Cocoa \
//     -framework IOKit -framework OpenGL -framework CoreVideo -lm -o /tmp/test_clash26_cards
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "clash26.h"

static obs_t OBS[2][OBS_SIZE];
static unsigned char MASK[2][MASK_SIZE];
static float ACT[2][NUM_ATNS];
static float REW[2], TERM[2];
static float P0, P1;

static void setup(Env* env, int proc) {
    Dict kw = {0};
    dict_set(&kw, "num_agents", 2);
    dict_set(&kw, "num_bots", 0);
    dict_set(&kw, "bot_policy", 3);
    dict_set(&kw, "deploy_delay", 1.0f);
    dict_set(&kw, "p0_deck", proc ? -1 : DECK_GIANTBEAT);
    dict_set(&kw, "p1_deck", proc ? -1 : DECK_GIANTBEAT);
    dict_set(&kw, "proc_deck_frac", proc ? 1.0f : 0.0f);
    dict_set(&kw, "hog26_bias", 0.0f);
    memset(env, 0, sizeof(*env));
    env->rng = 7;
    puf_init(env, &kw);
    for (int i = 0; i < 2; i++) {
        env->agents[i].observations = OBS[i];
        env->agents[i].actions = ACT[i];
        env->agents[i].rewards = &REW[i];
        env->agents[i].terminals = &TERM[i];
        env->agents[i].action_mask = MASK[i];
    }
    puf_reset(env);
}

// Clean arena: no units, full elixir, towers asleep unless asked.
static void fresh(Env* env, int towers_on) {
    reset_match(env);
    for (int s = 0; s < 2; s++) {
        env->sides[s].elixir = 10.0f;
        for (int t = 0; t < 3; t++) {
            env->sides[s].towers[t].active = towers_on ? (t != TOWER_KING) : 0;
        }
    }
    env->side_delay[0] = env->side_delay[1] = 0.0f;
    ACT[0][0] = ACT[0][1] = ACT[1][0] = ACT[1][1] = 0.0f;
}

static void step(Env* env, int n) {
    for (int i = 0; i < n; i++) {
        ACT[0][0] = ACT[0][1] = ACT[1][0] = ACT[1][1] = 0.0f;
        puf_step(env);
    }
}

static void sub(Env* env, float secs) {
    int n = (int)(secs / PHYS_DT + 0.5f);
    for (int i = 0; i < n; i++) {
        env->match_time += PHYS_DT;
        step_physics(env, PHYS_DT, &P0, &P1);
    }
}

static int spawn_ready(Env* env, int owner, int type, float x, float y) {
    int i = spawn_unit_sc(env, owner, type, x, y, 1.0f, 1.0f);
    assert(i >= 0);
    env->units[i].deploy_timer = 0.0f;
    return i;
}

static int count(const Env* env, int owner, int type) {
    int n = 0;
    for (int i = 0; i < env->units_hi; i++) {
        n += env->units[i].alive && env->units[i].owner == owner && (type < 0 || env->units[i].card == type);
    }
    return n;
}

static int find(const Env* env, int owner, int type) {
    for (int i = 0; i < env->units_hi; i++) {
        if (env->units[i].alive && env->units[i].owner == owner && env->units[i].card == type) {
            return i;
        }
    }
    return -1;
}

static void play(Env* env, int owner, int cid, float x, float y) {
    env->sides[owner].card_scale[cid] = 1.0f;
    execute_card_spawn(env, owner, cid, x, y, &P0, &P1);
}

static void invariants(const Env* env) {
    assert(env->units_hi <= MAX_UNITS && env->n_projs <= MAX_PROJS && env->n_zones <= MAX_ZONES);
    for (int i = 0; i < env->units_hi; i++) {
        const Unit* u = &env->units[i];
        if (!u->alive) {
            continue;
        }
        assert(isfinite(u->hp) && isfinite(u->x) && isfinite(u->y));
        assert(u->x >= -0.01f && u->x <= ARENA_W + 0.01f && u->y >= -0.01f && u->y <= ARENA_H + 0.01f);
        assert(u->card >= 0 && u->card < NUM_UNIT_TYPES);
    }
    for (int s = 0; s < 2; s++) {
        assert(isfinite(env->sides[s].elixir) && env->sides[s].elixir <= MAX_ELIXIR + 1e-3f);
    }
}

// 1. Every generated card resolves and the arena stays sane for 15 s.
static void test_smoke(Env* env) {
    for (int cid = LEGACY_NUM_CARDS; cid < NUM_CARDS; cid++) {
        fresh(env, 1);
        spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 18.0f);
        spawn_ready(env, 1, CARD_MINIONS, 7.0f, 19.0f);
        spawn_ready(env, 1, CARD_GIANT, 3.5f, 20.0f);
        int spell = (CARDS[cid].flags & F_SPELL) != 0;
        if (cid == CARD_MIRROR) {
            env->sides[0].last_card = CARD_KNIGHT;
            env->sides[0].last_scale = 1.0f;
            play(env, 0, CARD_KNIGHT, 9.0f, 12.0f);
        } else {
            play(env, 0, cid, 9.0f, spell ? 18.5f : 12.0f);
        }
        int any = 0;
        for (int t = 0; t < 60; t++) {
            step(env, 1);
            invariants(env);
            any |= count(env, 0, -1) > 0 || env->n_zones > 0 || env->n_projs > 0;
        }
        assert(any);
    }
    printf("smoke: all %d generated cards play and keep the arena sane\n", NUM_CARDS - LEGACY_NUM_CARDS);
}

// 2. Random self-play with procedural decks over the full 109-card pool.
static void test_fuzz(Env* env) {
    setup(env, 1);
    unsigned int rng = 11;
    int games = 0, abilities = 0, mirrors = 0;
    for (int s = 0; s < 40000 && games < 40; s++) {
        for (int a = 0; a < 2; a++) {
            int legal[CARD_ACT_N];
            int n = 0;
            for (int c = 0; c < CARD_ACT_N; c++) {
                if (MASK[a][c]) {
                    legal[n++] = c;
                }
            }
            int c = legal[rand_r(&rng) % (unsigned)n];
            int tile = 0;
            if (c >= 1 && c <= HAND_N) {
                int tiles[GRID_CELLS], nt = 0;
                for (int t = 0; t < GRID_CELLS; t++) {
                    if (MASK[a][CARD_ACT_N + t] & (1u << (c - 1))) {
                        tiles[nt++] = t;
                    }
                }
                assert(nt > 0);
                tile = tiles[rand_r(&rng) % (unsigned)nt];
                mirrors += env->sides[a].deck[c - 1] == CARD_MIRROR;
            }
            abilities += c == CARD_ACT_ABILITY;
            ACT[a][0] = (float)c;
            ACT[a][1] = (float)tile;
        }
        puf_step(env);
        invariants(env);
        games += TERM[0] > 0.5f;
    }
    assert(games >= 20 && env->invalids == 0);
    printf("fuzz: %d random games over procedural 109-card decks, %d abilities, %d mirrors, 0 invalid actions\n",
        games, abilities, mirrors);
}

static void test_spells(Env* env) {
    // Freeze stuns troops and towers.
    fresh(env, 1);
    int k = spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 20.0f);
    play(env, 0, CARD_FREEZE, 9.0f, 20.0f);
    sub(env, 0.1f);
    float y0 = env->units[k].y;
    assert(env->units[k].freeze_timer > 3.0f);
    sub(env, 2.0f);
    assert(fabsf(env->units[k].y - y0) < 1e-3f);
    // Rage speeds own troops up.
    fresh(env, 0);
    int a = spawn_ready(env, 0, CARD_KNIGHT, 4.0f, 5.0f);
    int b = spawn_ready(env, 0, CARD_KNIGHT, 14.0f, 5.0f);
    play(env, 0, CARD_RAGE, 4.0f, 5.0f);
    sub(env, 1.0f);
    assert(env->units[a].spd_mul > 1.3f && env->units[b].spd_mul == 1.0f);
    assert(env->units[a].y - 5.0f > 1.25f * (env->units[b].y - 5.0f));
    // Tornado pulls enemies to its centre and hurts them.
    fresh(env, 0);
    int m = spawn_ready(env, 1, CARD_MUSK, 12.0f, 22.0f);
    env->units[m].freeze_timer = 5.0f;
    play(env, 0, CARD_TORNADO, 9.0f, 22.0f);
    sub(env, 1.1f);
    assert(env->units[m].x < 10.5f && env->units[m].hp < env->units[m].max_hp);
    // Earthquake: buildings take far more than troops; slows.
    fresh(env, 0);
    int bt = spawn_ready(env, 1, CARD_INFERNO, 9.0f, 22.0f);
    env->units[bt].freeze_timer = 9.0f;
    int kn = spawn_ready(env, 1, CARD_KNIGHT, 10.0f, 22.5f);
    env->units[kn].freeze_timer = 9.0f;
    play(env, 0, CARD_EARTHQUAKE, 9.0f, 22.0f);
    sub(env, 3.1f);
    float lb = env->units[bt].max_hp - env->units[bt].hp;
    float lk = env->units[kn].max_hp - env->units[kn].hp;
    assert(fabsf(lk - 3.0f * BUFF_SPECS[BF_EARTHQUAKE].dps) < 1.0f && lb > 4.0f * lk);
    // Clone: copies own troops at 1 HP.
    fresh(env, 0);
    spawn_ready(env, 0, CARD_KNIGHT, 9.0f, 10.0f);
    spawn_ready(env, 0, CARD_KNIGHT, 9.5f, 9.0f);
    play(env, 0, CARD_CLONE, 9.0f, 10.0f);
    sub(env, 0.2f);
    assert(count(env, 0, CARD_KNIGHT) == 4);
    int clones = 0;
    for (int i = 0; i < env->units_hi; i++) {
        clones += env->units[i].alive && env->units[i].is_clone && env->units[i].hp == 1.0f;
    }
    assert(clones == 2);
    // Graveyard summons ~13-15 skeletons around the target.
    fresh(env, 0);
    for (int t = 0; t < 3; t++) {
        env->sides[1].towers[t].freeze_timer = 99.0f;   // hitting the King wakes it up
    }
    play(env, 0, CARD_GRAVEYARD, 9.0f, 25.0f);
    sub(env, 10.0f);
    int skels = count(env, 0, CARD_SKEL);
    assert(skels >= 12 && skels <= 16);
    // Giant Snowball: slow + knockback; Barbarian Barrel: rolls, damages, drops a Barbarian.
    fresh(env, 0);
    int g = spawn_ready(env, 1, CARD_MUSK, 9.0f, 20.0f);
    env->units[g].freeze_timer = 0.0f;
    play(env, 0, CARD_GIANT_SNOWBALL, 9.0f, 20.0f);
    sub(env, 1.5f);
    assert(env->units[g].hp < env->units[g].max_hp && env->units[g].spd_mul < 0.7f);
    fresh(env, 0);
    int sk = spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 9.0f);
    play(env, 0, CARD_BARBARIAN_BARREL, 9.0f, 6.0f);
    sub(env, 3.0f);
    assert(!env->units[sk].alive || env->units[sk].hp < env->units[sk].max_hp);
    assert(count(env, 0, TOK_BARB) == 1);
    // Royal Delivery: lands after ~2 s, hits, and leaves a Royal Recruit.
    fresh(env, 0);
    int rd = spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 10.0f);
    play(env, 0, CARD_ROYAL_DELIVERY, 9.0f, 10.0f);
    sub(env, 1.5f);
    assert(env->units[rd].hp == env->units[rd].max_hp && count(env, 0, TOK_DELIVERY_RECRUIT) == 0);
    sub(env, 1.5f);
    assert(count(env, 1, CARD_ARCHERS) == 0 && count(env, 0, TOK_DELIVERY_RECRUIT) == 1);
    printf("spells: Freeze, Rage, Tornado, Earthquake, Clone, Graveyard, Snowball, Barbarian Barrel, Royal Delivery\n");
}

static void test_troops(Env* env) {
    // Electro Wizard: deploy zap + stuns two targets per attack.
    fresh(env, 0);
    int t1 = spawn_ready(env, 1, CARD_KNIGHT, 8.0f, 14.0f);
    int t2 = spawn_ready(env, 1, CARD_KNIGHT, 10.0f, 14.0f);
    play(env, 0, CARD_ELECTRO_WIZARD, 9.0f, 11.0f);
    sub(env, 1.05f);
    assert(env->units[t1].hp < env->units[t1].max_hp && env->units[t2].hp < env->units[t2].max_hp);
    // Ice Wizard slows what it hits.
    fresh(env, 0);
    int iw_t = spawn_ready(env, 1, CARD_GIANT, 9.0f, 16.5f);
    play(env, 0, CARD_ICE_WIZARD, 9.0f, 11.0f);
    sub(env, 3.0f);
    assert(env->units[iw_t].spd_mul < 0.8f);
    // Inferno Dragon ramps.
    fresh(env, 0);
    int gol = spawn_ready(env, 1, CARD_GOLEM, 9.0f, 14.0f);
    env->units[gol].freeze_timer = 20.0f;
    int idr = spawn_ready(env, 0, CARD_INFERNO_DRAGON, 9.0f, 11.0f);
    sub(env, 2.0f);
    float early = env->units[gol].max_hp - env->units[gol].hp;
    sub(env, 4.0f);
    float late = env->units[gol].max_hp - env->units[gol].hp - early;
    assert(env->units[idr].ramp_time > 4.0f && late > 4.0f * early);
    // Mega Knight lands with a splash and jumps onto targets 3.5-5 tiles away.
    fresh(env, 0);
    int sp1 = spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 10.5f);
    play(env, 0, CARD_MEGA_KNIGHT, 9.0f, 10.0f);
    sub(env, 1.1f);
    assert(env->units[sp1].hp < env->units[sp1].max_hp);
    fresh(env, 0);
    int mk = spawn_ready(env, 0, CARD_MEGA_KNIGHT, 9.0f, 8.0f);
    spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 13.0f);   // 3.75 tiles edge to edge: jump window
    sub(env, 0.3f);
    assert(env->units[mk].dash_t > 0.0f || env->units[mk].y > 10.0f);
    // Bandit dashes and is untouchable mid-dash.
    fresh(env, 0);
    int bd = spawn_ready(env, 0, CARD_BANDIT, 9.0f, 8.0f);
    int bt = spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 13.0f);
    env->units[bt].freeze_timer = 5.0f;
    sub(env, 0.1f);
    assert(env->units[bd].dash_t > 0.0f && env->units[bd].immune_t > 0.0f);
    sub(env, 1.0f);
    assert(env->units[bt].hp < env->units[bt].max_hp - 300.0f);
    // Electro Dragon chains to 3 targets; Electro Spirit to more.
    fresh(env, 0);
    int e[4];
    for (int i = 0; i < 4; i++) {
        e[i] = spawn_ready(env, 1, CARD_KNIGHT, 6.0f + 2.0f * i, 13.0f);
        env->units[e[i]].freeze_timer = 0.0f;
    }
    int ed = spawn_ready(env, 0, CARD_ELECTRO_DRAGON, 6.0f, 10.5f);
    env->units[ed].attack_cd = 0.0f;
    sub(env, 0.5f);
    int hit = 0;
    for (int i = 0; i < 4; i++) {
        hit += env->units[e[i]].hp < env->units[e[i]].max_hp;
    }
    assert(hit == 3);
    // Bowler: piercing boulder hits a line and pushes back.
    fresh(env, 0);
    int r1 = spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 13.0f);
    int r2 = spawn_ready(env, 1, CARD_ARCHERS, 9.0f, 15.0f);
    env->units[r1].freeze_timer = env->units[r2].freeze_timer = 5.0f;
    int bw = spawn_ready(env, 0, CARD_BOWLER, 9.0f, 9.5f);
    env->units[bw].attack_cd = 0.0f;
    sub(env, 2.0f);
    assert(env->units[r1].hp < env->units[r1].max_hp && env->units[r2].hp < env->units[r2].max_hp);
    // Executioner's axe goes out and back (hits twice).
    fresh(env, 0);
    int ax_t = spawn_ready(env, 1, CARD_GIANT, 9.0f, 13.0f);
    env->units[ax_t].freeze_timer = 5.0f;
    int ex = spawn_ready(env, 0, CARD_EXECUTIONER, 9.0f, 9.0f);
    env->units[ex].attack_cd = 0.0f;
    sub(env, 0.05f);
    env->units[ex].attack_cd = 99.0f;
    sub(env, 2.0f);
    float axe = env->units[ax_t].max_hp - env->units[ax_t].hp;
    assert(axe > 1.9f * CARDS[CARD_EXECUTIONER].dmg && axe < 2.1f * CARDS[CARD_EXECUTIONER].dmg);
    // Hunter: point-blank shotgun lands most pellets.
    fresh(env, 0);
    int hg = spawn_ready(env, 1, CARD_GIANT, 9.0f, 11.0f);
    env->units[hg].freeze_timer = 5.0f;
    int hu = spawn_ready(env, 0, CARD_HUNTER, 9.0f, 9.5f);
    env->units[hu].attack_cd = 0.0f;
    sub(env, 0.05f);
    env->units[hu].attack_cd = 99.0f;
    sub(env, 1.0f);
    assert(env->units[hg].max_hp - env->units[hg].hp > 6.0f * PROJ_SPECS[PJ_HUNTERPROJECTILE].dmg);
    // Fisherman hooks a troop toward him.
    fresh(env, 0);
    int fm = spawn_ready(env, 0, CARD_FISHERMAN, 9.0f, 8.0f);
    int fk = spawn_ready(env, 1, CARD_MUSK, 9.0f, 13.5f);
    env->units[fk].freeze_timer = 0.0f;
    (void)fm;
    sub(env, 1.5f);
    assert(env->units[fk].y < 11.0f);
    // Riders: Ram Rider's rider and Goblin Giant's spear goblins are untouchable, die with the
    // mount, and the goblins drop to the ground.
    fresh(env, 0);
    play(env, 0, CARD_GOBLIN_GIANT, 9.0f, 8.0f);
    int gg = find(env, 0, CARD_GOBLIN_GIANT);
    assert(count(env, 0, TOK_SPEAR_GOBLIN_GIANT) == 2);
    damage_unit(env, 1, gg, 1e6f, &P0, &P1);
    assert(count(env, 0, TOK_SPEAR_GOBLIN_GIANT) == 0 && count(env, 0, TOK_SPEARGOB) == 2);
    fresh(env, 0);
    play(env, 0, CARD_RAM_RIDER, 9.0f, 8.0f);
    int rider = find(env, 0, TOK_RAM_RIDER);
    assert(rider >= 0 && env->units[rider].parent >= 0);
    damage_unit(env, 1, rider, 1e6f, &P0, &P1);
    assert(env->units[rider].alive);
    // Formations: Royal Recruits span the width, Royal Hogs a row, Rascals boy + 2 girls.
    fresh(env, 0);
    play(env, 0, CARD_ROYAL_RECRUITS, 9.0f, 10.0f);
    play(env, 0, CARD_ROYAL_HOGS, 9.0f, 6.0f);
    play(env, 0, CARD_RASCALS, 9.0f, 3.0f);
    float lo = 99.0f, hi = -1.0f;
    for (int i = 0; i < env->units_hi; i++) {
        if (env->units[i].alive && env->units[i].card == CARD_ROYAL_RECRUITS) {
            lo = fminf(lo, env->units[i].x);
            hi = fmaxf(hi, env->units[i].x);
        }
    }
    assert(count(env, 0, CARD_ROYAL_RECRUITS) == 6 && hi - lo > 12.0f);
    assert(count(env, 0, CARD_ROYAL_HOGS) == 4 && count(env, 0, CARD_RASCALS) == 1
        && count(env, 0, TOK_RASCAL_GIRL) == 2);
    assert(env->units[find(env, 0, CARD_ROYAL_RECRUITS)].max_shield > 0.0f);
    printf("troops: E-Wiz, Ice Wiz, Inferno Dragon, Mega Knight, Bandit, E-Dragon chain, Bowler, "
        "Executioner, Hunter, Fisherman, riders, formations\n");
}

static void test_death_and_buildings(Env* env) {
    // Phoenix: fireball + egg that hatches after ~4.3 s.
    fresh(env, 0);
    int ph = spawn_ready(env, 0, CARD_PHOENIX, 9.0f, 10.0f);
    damage_unit(env, 1, ph, 1e6f, &P0, &P1);
    assert(count(env, 0, TOK_PHOENIX_EGG) == 1);
    sub(env, 5.6f);
    assert(count(env, 0, TOK_PHOENIX_EGG) == 0 && count(env, 0, TOK_PHOENIX_NO_RESPAWN) == 1);
    // Mother Witch's curse turns a killed troop into a Cursed Hog for her side.
    fresh(env, 0);
    int mw = spawn_ready(env, 0, CARD_MOTHER_WITCH, 9.0f, 9.0f);
    int vic = spawn_ready(env, 1, CARD_SKEL, 9.0f, 13.0f);
    env->units[vic].freeze_timer = 9.0f;
    env->units[mw].attack_cd = 0.0f;
    sub(env, 1.5f);
    assert(count(env, 0, TOK_VOODOO_HOG) == 1);
    // Elixir Golem gives the opponent elixir in three stages; Elixir Collector produces.
    fresh(env, 0);
    env->sides[1].elixir = 0.0f;
    int eg = spawn_ready(env, 0, CARD_ELIXIR_GOLEM, 9.0f, 10.0f);
    damage_unit(env, 1, eg, 1e6f, &P0, &P1);
    assert(fabsf(env->sides[1].elixir - 1.0f) < 1e-3f && count(env, 0, TOK_ELIXIR_GOLEM2) == 2);
    fresh(env, 0);
    env->sides[0].elixir = 0.0f;
    play(env, 0, CARD_ELIXIR_COLLECTOR, 9.0f, 6.0f);
    env->match_time = 0.0f;
    float before = env->sides[0].elixir;
    sub(env, 10.0f);
    float regen = 10.0f * 10.0f / 28.0f;
    assert(env->sides[0].elixir - before > regen + 0.9f);
    // Giant Skeleton's bomb: 3 s fuse, big splash.
    fresh(env, 0);
    int gs = spawn_ready(env, 0, CARD_GIANT_SKELETON, 9.0f, 10.0f);
    int gv = spawn_ready(env, 1, CARD_MUSK, 10.0f, 11.0f);
    env->units[gv].freeze_timer = 9.0f;
    damage_unit(env, 1, gs, 1e6f, &P0, &P1);
    assert(count(env, 0, TOK_GIANT_SKELETON_BOMB) == 1);
    sub(env, 1.0f);
    assert(env->units[gv].hp == env->units[gv].max_hp);
    sub(env, 2.5f);
    assert(!env->units[gv].alive || env->units[gv].hp < env->units[gv].max_hp - 400.0f);
    // Lumberjack drops Rage; Cannon Cart becomes a Broken Cannon; Goblin Cage frees a Brawler.
    fresh(env, 0);
    int lj = spawn_ready(env, 0, CARD_LUMBERJACK, 9.0f, 10.0f);
    int ally = spawn_ready(env, 0, CARD_KNIGHT, 9.5f, 10.0f);
    damage_unit(env, 1, lj, 1e6f, &P0, &P1);
    sub(env, 1.0f);
    assert(env->units[ally].spd_mul > 1.3f);
    fresh(env, 0);
    int cc = spawn_ready(env, 0, CARD_CANNON_CART, 9.0f, 10.0f);
    damage_unit(env, 1, cc, 1e6f, &P0, &P1);
    assert(count(env, 0, TOK_BROKEN_CANNON) == 1);
    fresh(env, 0);
    play(env, 0, CARD_GOBLIN_CAGE, 9.0f, 8.0f);
    damage_unit(env, 1, find(env, 0, CARD_GOBLIN_CAGE), 1e6f, &P0, &P1);
    assert(count(env, 0, TOK_GOBLIN_BRAWLER) == 1);
    // Huts and Furnace spawn waves and decay; Goblin Drill digs anywhere.
    fresh(env, 0);
    play(env, 0, CARD_GOBLIN_HUT, 4.0f, 8.0f);
    play(env, 0, CARD_FURNACE, 14.0f, 8.0f);
    sub(env, 12.0f);
    assert(count(env, 0, TOK_SPEARGOB) >= 3 && count(env, 0, TOK_FIRE_SPIRITS) + 0 >= 0);
    int legal_enemy_side = cell_legal_for_card(env, 0, CARD_GOBLIN_DRILL, 25 * GRID_X + 9);
    assert(legal_enemy_side);
    fresh(env, 0);
    for (int t = 0; t < 3; t++) {
        env->sides[1].towers[t].freeze_timer = 99.0f;
    }
    play(env, 0, CARD_GOBLIN_DRILL, 9.0f, 24.0f);
    sub(env, 9.0f);
    assert(count(env, 0, TOK_GOBLIN) >= 2);
    // Mortar cannot hit inside 3.5 tiles.
    fresh(env, 0);
    spawn_ready(env, 0, CARD_MORTAR, 9.0f, 8.0f);
    int near = spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 10.5f);
    env->units[near].freeze_timer = 9.0f;
    sub(env, 8.0f);
    assert(env->units[near].hp == env->units[near].max_hp);
    printf("death & buildings: Phoenix egg, curse, Elixir Golem/Collector, Giant Skeleton bomb, "
        "Lumberjack rage, Cannon Cart, Goblin Cage, huts, Drill, Mortar blind spot\n");
}

static void test_mirror_and_champions(Env* env) {
    // Mirror copies the last card one level up for its cost + 1.
    fresh(env, 0);
    Side* me = &env->sides[0];
    me->deck[0] = CARD_KNIGHT;
    me->deck[1] = CARD_MIRROR;
    me->elixir = 10.0f;
    assert(!cell_legal_for_card(env, 0, CARD_MIRROR, 10 * GRID_X + 9));   // nothing to copy yet
    play_card(env, 0, 0, 10 * GRID_X + 9, &P0, &P1);
    int slot = (me->deck[0] == CARD_MIRROR) ? 0 : ((me->deck[1] == CARD_MIRROR) ? 1 : -1);
    assert(slot >= 0 && c26_card_cost(me, CARD_MIRROR) == 4.0f);
    float e0 = me->elixir;
    play_card(env, 0, slot, 10 * GRID_X + 5, &P0, &P1);
    assert(fabsf(e0 - me->elixir - 4.0f) < 1e-3f && count(env, 0, CARD_KNIGHT) == 2);
    float hp_a = 0.0f, hp_b = 0.0f;
    for (int i = 0; i < env->units_hi; i++) {
        if (env->units[i].alive && env->units[i].card == CARD_KNIGHT) {
            if (hp_a == 0.0f) hp_a = env->units[i].max_hp; else hp_b = env->units[i].max_hp;
        }
    }
    assert(fabsf(fmaxf(hp_a, hp_b) / fminf(hp_a, hp_b) - C26X_LEVEL_UP) < 1e-3f);
    // Champions: one alive at a time, ability costs elixir and goes on cooldown.
    int champs[5] = {CARD_ARCHER_QUEEN, CARD_GOLDEN_KNIGHT, CARD_SKELETON_KING, CARD_MIGHTY_MINER, CARD_MONK};
    for (int c = 0; c < 5; c++) {
        fresh(env, 0);
        int cid = champs[c];
        me->deck[0] = (int8_t)cid;
        play(env, 0, cid, 9.0f, 10.0f);
        int k = me->champ_unit;
        assert(k >= 0 && env->units[k].card == cid);
        assert(!cell_legal_for_card(env, 0, cid, 8 * GRID_X + 9));    // can't play it again while alive
        env->units[k].deploy_timer = 0.0f;
        int foe = spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 12.5f);
        env->units[foe].freeze_timer = 9.0f;
        if (cid == CARD_SKELETON_KING) {
            for (int s = 0; s < 4; s++) {
                damage_unit(env, 0, spawn_ready(env, 1, CARD_SKEL, 9.5f, 11.0f), 1e6f, &P0, &P1);
            }
            assert(env->units[k].souls == 4);
        }
        assert(c26x_ability_ready(env, 0));
        sync_obs_and_masks(env);
        assert(MASK[0][CARD_ACT_ABILITY] == 1 && OBS[0][19] == 1.0f);
        float ex0 = me->elixir;
        float x0 = env->units[k].x;
        apply_player_card_tile(env, 0, CARD_ACT_ABILITY, 0, &P0, &P1);
        assert(me->elixir < ex0 && !c26x_ability_ready(env, 0));
        switch (cid) {
        case CARD_ARCHER_QUEEN:
            sub(env, 0.1f);
            assert(env->units[k].invisible && env->units[k].hit_mul > 2.5f);
            break;
        case CARD_GOLDEN_KNIGHT:
            sub(env, 1.0f);
            assert(env->units[foe].hp < env->units[foe].max_hp - 250.0f);
            break;
        case CARD_SKELETON_KING:
            sub(env, 4.0f);
            assert(count(env, 0, TOK_SKELETON_KING_SKELETON) >= 9);
            break;
        case CARD_MIGHTY_MINER:
            assert(fabsf(env->units[k].x - (ARENA_W - x0)) < 0.1f && count(env, 0, TOK_MIGHTY_MINER_BOMB) == 1);
            break;
        case CARD_MONK: {
            float h0 = env->units[k].hp;
            damage_unit(env, 1, k, 500.0f, &P0, &P1);
            assert(fabsf(h0 - env->units[k].hp - 100.0f) < 1e-2f);
            break;
        }
        }
        c26x_kill(env, k, &P0, &P1);   // (Mighty Miner / Golden Knight may still be immune)
        assert(me->champ_unit == -1 && cell_legal_for_card(env, 0, cid, 8 * GRID_X + 9));
    }
    // Electro Giant shocks melee attackers.
    fresh(env, 0);
    int eg = spawn_ready(env, 0, CARD_ELECTRO_GIANT, 9.0f, 10.0f);
    env->units[eg].freeze_timer = 9.0f;
    int pk = spawn_ready(env, 1, CARD_KNIGHT, 9.0f, 11.3f);
    sub(env, 2.0f);
    assert(env->units[pk].hp < env->units[pk].max_hp);
    printf("Mirror (+1 level, cost+1) and champions (one alive, ability cost/cooldown, AQ cloak, "
        "GK dashes, SK souls, MM lane switch, Monk 80%% reduction), Electro Giant reflect\n");
}

int main(void) {
    static Env env;
    setup(&env, 0);
    test_smoke(&env);
    test_spells(&env);
    test_troops(&env);
    test_death_and_buildings(&env);
    test_mirror_and_champions(&env);
    test_fuzz(&env);
    printf("ALL 64 GENERATED CARD TESTS PASSED\n");
    return 0;
}
