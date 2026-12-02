// Clash Royale Multi-Deck Competitive Engine for PufferLib 5.0 (Hog 2.6 vs 9 Meta Decks).
// Native C/C++17 engine calibrated to Clash Royale v15.535.13 competitive catalogs
// (from FirstLight_CR, Apache-2.0):
// - 40 playable competitive cards + 5 token units across 9 iconic meta decks:
//   0: Hog 2.6 Cycle       1: Classic Log Bait    2: X-Bow 3.0 Cycle
//   3: Lavaloon Beatdown   4: Golem Beatdown      5: P.E.K.K.A. Bridge Spam
//   6: Royal Giant Cycle   7: Giant Double Prince 8: Miner Wall Breakers
//   9: Giant Beatdown (deploy deck: Giant, Musketeer, Minions, Valkyrie, Archers,
//      Skeletons, Fireball, Arrows; all owned on the MuMu account)
// - Authentic mechanics: Air vs Ground targeting, 20 Hz physics, 1.0s server deploy delay,
//   6.0 starting elixir, 180s + 120s OT (1x/2x/3x), LoadTime first-hit, Mass-weighted
//   collisions & Fireball knockback (Mass<=5), universal Log pushback, Charge 2x,
//   Shield HP (Dark Prince), Inferno Tower 3-tier ramp + stun reset, hidden Tesla,
//   Tombstone spawner, Death Bombs (Balloon/Bomb Tower), Death Spawns (Golem/Lava/Ram/Tomb),
//   Poison 8s DoT zone, Lightning top-3 HP strike, Goblin Barrel flight, deploy-anywhere Miner.
// - Supports both General+focus-deck symmetric self-play (p0_deck=-1, p1_deck=-1,
//   hog26_bias=0.5, focus_deck=0 for Hog 2.6 or 9 for the deploy deck)
//   and locked Hog 2.6 Specialist evaluation/fine-tuning (p0_deck=0, p1_deck=-1).
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "raylib.h"
#if defined(__CUDACC__) && !defined(PRECISION_FLOAT)
typedef __nv_bfloat16 obs_t;
static inline obs_t c26_obs(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    uint16_t b = (uint16_t)(u >> 16);
    obs_t out;
    memcpy(&out, &b, sizeof(out));
    return out;
}
static inline float c26_obs_to_f(obs_t v) {
    uint16_t b;
    memcpy(&b, &v, sizeof(b));
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
#else
typedef float obs_t;
static inline obs_t c26_obs(float x) { return x; }
static inline float c26_obs_to_f(obs_t v) { return v; }
#endif
static inline void c26_obs_add(obs_t* dst, float delta) {
    *dst = c26_obs(c26_obs_to_f(*dst) + delta);
}
#define PUF_HAS_BOT_POLICY
#include "pufferenv.h"

#define ARENA_W 18.0f
#define ARENA_H 32.0f
#define RIVER_Y0 15.0f
#define RIVER_Y1 17.0f
#define BRIDGE_L_X 3.5f
#define BRIDGE_R_X 14.5f
#define BRIDGE_HALF_W 1.15f

#define GRID_X 18
#define GRID_Y 32
#define GRID_CELLS (GRID_X * GRID_Y)
#define HAND_N 4
#define DECK_N 8
#define CARD_ACT_ABILITY (1 + HAND_N)   // card head: 0 wait, 1..4 hand slot, 5 champion ability
#define CARD_ACT_N (2 + HAND_N)
#define MASK_SIZE (CARD_ACT_N + GRID_CELLS)
#define NUM_ACTIONS (2 + HAND_N * GRID_CELLS)   // flat: 0 wait, 1 + slot*576 + cell, last = ability
#define FLAT_ABILITY (1 + HAND_N * GRID_CELLS)
#define ACT_SIZES {CARD_ACT_N, GRID_CELLS}
#define NUM_ATNS 2

// Native Clash Royale timing: 20 Hz physics, 5 ticks (0.25s) per policy step.
#define STEP_DT 0.25f
#define SUBSTEPS 5
#define PHYS_DT (STEP_DT / (float)SUBSTEPS)
#define PUF_STEPS_PER_SEC 4

// Exact Default battle_timelines.csv schedule.
#define STARTING_ELIXIR 6.0f
#define DOUBLE_ELIXIR_TIME 120.0f
#define REG_TIME 180.0f
#define TRIPLE_ELIXIR_TIME 240.0f
#define MAX_MATCH_TIME 300.0f
#define MAX_ELIXIR 10.0f

#define MAX_UNITS 128
#define C26_KILL_DMG_CORE 1.0e9f
#define C26X_LEVEL_UP 1.1f          // Mirror: one level up (~+10% per level)
// Scenario starts (scenario_frac): 0 normal, 1 a push already at the bridge, 2 damaged or
// fallen towers, 3 the last 30 s of regulation, 4 overtime, 5 lopsided elixir, 6 a clump of
// enemy troops with a damage spell in hand, 7 a counterpush (troops left over from a
// defence, the tank in hand, the opponent short on elixir), 8 bait / counter out-of-cycle
// punish (rival just spent its counter spell/building, punisher holds threat + elixir),
// 9 heavy overcommit / elixir-advantage punish (rival dropped expensive unit in back at low
// elixir while punisher sits at 7.5-10 elixir).
#define C26_N_SCEN 10
#define C26_SCEN_PUSH 1
#define C26_SCEN_COUNTER 7
#define C26_SCEN_BAIT 8
#define C26_SCEN_PUNISH 9
#define C26_UNIT_BUFFS 3
#define MAX_PROJS 96
#define MAX_LOGS 8
#define MAX_ZONES 24
#define MAX_PENDING 10
#define ENTITY_SLOTS 16
#define ENTITY_FEAT 14
#define GRID_CH 8

#include "clash26_ext_types.h"
#include "clash26_cards_gen.h"
#define NUM_CARDS C26_NUM_CARDS            // 45 hand-tuned + 64 generated (gen_cards.py)
#define NUM_UNIT_TYPES C26_NUM_UNIT_TYPES  // cards + spawned token units
#define LEGACY_NUM_CARDS 45                 // obs id normalisation of the v4 checkpoints
#define LEGACY_NUM_UNIT_TYPES 50
#define NUM_DECKS 15

// Global(21) + Towers(12) + Hand(4*16=64) + Next(16) + OppTrack(109)
// + Grid(576*8=4608) + Entities(2*16*14=448) = 5278 floats (exact 1x1 tile 18x32!).
// v4.4: +3 globals (champion alive / ability ready / ability active) and the opponent
// tracker grows 45 -> 109 cards; both are appended so v4.3 weights map by insertion.
#define OBS_GLOBAL 21
#define OBS_GLOBAL_LEGACY 18
#define OBS_TOWERS 12
#define CARD_SEM_FEAT 16
#define OBS_HAND (HAND_N * CARD_SEM_FEAT)
#define OBS_NEXT CARD_SEM_FEAT
#define OBS_OPP_TRACK NUM_CARDS
#define OBS_GRID (GRID_CELLS * GRID_CH)
#define OBS_ENTS (2 * ENTITY_SLOTS * ENTITY_FEAT)
// v4.6 tail (after the entities, so the grid offset and the v4.4 layout stay put): our own
// cycle after the next card (3 x 16 semantic features, the order the cards come back; a card
// not played yet this match is unknown, zeros) and the time left in an interaction drill.
#define OBS_CYCLE (3 * CARD_SEM_FEAT)
#define OBS_DRILL 1
#define OBS_TAIL (OBS_CYCLE + OBS_DRILL)
#define OBS_TAIL_OFF (OBS_GLOBAL + OBS_TOWERS + OBS_HAND + OBS_NEXT + OBS_OPP_TRACK + OBS_GRID + OBS_ENTS)
#define OBS_BASE_SIZE (OBS_TAIL_OFF + OBS_TAIL)
#ifdef CLASH26_V6
// Asymmetric Privileged Critic tail (84 floats: true opponent elixir/overflow/pending + 5 true hand/next cards).
// NEVER read by the Actor encoder, MinGRU, or policy heads — ONLY by the training value head!
#define OBS_PRIV (4 + 5 * CARD_SEM_FEAT)
#define OBS_SIZE (OBS_BASE_SIZE + OBS_PRIV)
#else
#define OBS_PRIV 0
#define OBS_SIZE OBS_BASE_SIZE
#endif

enum {
    // 0..7: Hog 2.6 Cycle
    CARD_HOG = 0,
    CARD_MUSK = 1,
    CARD_IGOLEM = 2,
    CARD_CANNON = 3,
    CARD_SKEL = 4,
    CARD_ISPIRIT = 5,
    CARD_FIREBALL = 6,
    CARD_LOG = 7,
    // 8..11: X-Bow 3.0 & shared
    CARD_KNIGHT = 8,
    CARD_ARCHERS = 9,
    CARD_TESLA = 10,
    CARD_XBOW = 11,
    // 12..16: Log Bait
    CARD_GBARREL = 12,
    CARD_PRINCESS = 13,
    CARD_GGANG = 14,
    CARD_INFERNO = 15,
    CARD_ROCKET = 16,
    // 17..22: Lavaloon
    CARD_LAVA = 17,
    CARD_BALLOON = 18,
    CARD_MMINION = 19,
    CARD_MINIONS = 20,
    CARD_TOMB = 21,
    CARD_ZAP = 22,
    // 23..26: Golem Beatdown
    CARD_GOLEM = 23,
    CARD_BABYDRAG = 24,
    CARD_MPEKKA = 25,
    CARD_LIGHTNING = 26,
    // 27..31: P.E.K.K.A. Bridge Spam & Double Prince
    CARD_PEKKA = 27,
    CARD_BRAM = 28,
    CARD_DPRINCE = 29,
    CARD_PRINCE = 30,
    CARD_POISON = 31,
    // 32..35: Royal Giant & Giant Beatdown
    CARD_RG = 32,
    CARD_VALK = 33,
    CARD_GIANT = 34,
    CARD_ARROWS = 35,
    // 36..39: Miner Wall Breakers
    CARD_MINER = 36,
    CARD_WBREAK = 37,
    CARD_BATS = 38,
    CARD_BTOWER = 39,
    // 40..44: Classic Early/Mid-Arena Ladder Cards
    CARD_BARBS = 40,
    CARD_SKARMY = 41,
    CARD_BOMBER = 42,
    CARD_WIZARD = 43,
    CARD_WITCH = 44,
    // 45..108: generated cards; tokens (TOK_GOLEMITE.. and new ones) follow NUM_CARDS
    // (enum in clash26_cards_gen.h).
};

enum {
    DECK_HOG26 = 0,
    DECK_LOGBAIT = 1,
    DECK_XBOW30 = 2,
    DECK_LAVALOON = 3,
    DECK_GOLEM = 4,
    DECK_PEKKABS = 5,
    DECK_RG = 6,
    DECK_GIANTDP = 7,
    DECK_MINERWB = 8,
    DECK_GIANTBEAT = 9,
    DECK_ARENA_BEAT = 10,
    DECK_ARENA_BAIT = 11,
    DECK_ARENA_BARBS = 12,
    DECK_ARENA_WITCH = 13,
    DECK_ARENA_HOGWIZ = 14,
};

enum {
    BOT_RANDOM = 0,
    BOT_BRIDGE_SPAM = 1,
    BOT_DEFENSIVE = 2,
    BOT_META_PRO = 3,
    NUM_BOT_POLICIES = 4,
};

enum {
    TOWER_LEFT = 0,
    TOWER_RIGHT = 1,
    TOWER_KING = 2,
};

// Special flags bitmask
#define F_BUILDING      (1 << 0)
#define F_SPELL         (1 << 1)
#define F_AIR           (1 << 2)
#define F_ATK_AIR       (1 << 3)
#define F_ATK_GND       (1 << 4)
#define F_TGT_BLDG      (1 << 5)
#define F_JUMP_RIVER    (1 << 6)
#define F_RANGED        (1 << 7)
#define F_ANYWHERE      (1 << 8)
#define F_KAMIKAZE      (1 << 9)
#define F_CHARGE        (1 << 10)
#define F_INFERNO       (1 << 11)
#define F_HIDE_IDLE     (1 << 12)
#define F_SPAWNER       (1 << 13)
#define F_STUN_KB       (1 << 14)
#define F_DEATH_FX      (1 << 15)

typedef struct {
    const char* name;
    const char* tag;
    float cost;
    float hp;
    float shield;
    float dmg;
    float tower_dmg_mul; // 1.0 normally, 0.25 Fireball/Zap/Lightning, 0.23 Rocket/Poison, 0.20 Arrows/Miner, 0.13 Log
    float hit_speed;
    float first_hit;
    float range;
    float sight;
    float speed;         // tiles/sec (troops: Speed/60, spells: proj_speed/50)
    float proj_speed;    // tiles/sec for ranged projectiles
    float radius;        // combat CollisionRadius in tiles
    float splash_rad;    // AoE radius (>0 for splash attacks/spells)
    float footprint;     // 3.0 for buildings (2.0 for Tesla), 0 for troops/spells
    float mass;          // native Mass (<= 5 knocked back by Fireball)
    float deploy_time;
    float lifetime;
    int count;
    int flags;
    float death_dmg;
    float death_rad;
    int death_spawn_type;
    int death_spawn_cnt;
} CardSpec;

// Exact Clash Royale v15.535.13 Tournament Standard Level 11 stats (base * 256 / 100).
static const CardSpec CARDS[NUM_UNIT_TYPES] = {
    // 0: Hog Rider
    {"Hog Rider", "HOG", 4.f, 1697.f, 0.f, 317.f, 1.00f, 1.6f, 0.6f, 0.80f, 9.5f, 2.00f,  0.f, 0.60f, 0.0f, 0.f,  4.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_JUMP_RIVER, 0.f, 0.f, -1, 0},
    // 1: Musketeer
    {"Musketeer", "MSK", 4.f,  722.f, 0.f, 218.f, 1.00f, 1.0f, 0.7f, 6.00f, 6.0f, 1.00f, 20.f, 0.50f, 0.0f, 0.f,  5.f, 1.0f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 2: Ice Golem
    {"Ice Golem", "IG",  2.f, 1316.f, 0.f,  84.f, 1.00f, 2.5f, 1.0f, 0.75f, 7.0f, 0.75f,  0.f, 0.70f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_DEATH_FX, 84.f, 2.0f, -1, 0},
    // 3: Cannon
    {"Cannon",    "CAN", 3.f,  824.f, 0.f, 202.f, 1.00f, 1.0f, 0.9f, 5.50f, 5.5f, 0.00f, 20.f, 0.60f, 0.0f, 3.f, 99.f, 1.0f, 30.f, 1,
     F_BUILDING|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 4: Skeletons
    {"Skeletons", "SKL", 1.f,   81.f, 0.f,  81.f, 1.00f, 1.1f, 0.5f, 0.50f, 5.5f, 1.50f,  0.f, 0.50f, 0.0f, 0.f,  1.f, 1.0f,  0.f, 3,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 5: Ice Spirit
    {"Ice Spirit","ISP", 1.f,  215.f, 0.f, 110.f, 1.00f, 0.3f, 0.2f, 2.50f, 5.5f, 2.00f,  8.f, 0.40f, 1.5f, 0.f,  1.f, 1.0f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_KAMIKAZE|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 6: Fireball
    {"Fireball",  "FB",  4.f,    0.f, 0.f, 688.f, 0.25f, 0.0f, 0.0f, 2.50f, 0.0f, 12.0f, 12.f, 2.50f, 2.5f, 0.f,  0.f, 0.0f,  0.f, 1,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 7: The Log
    {"The Log",   "LOG", 2.f,    0.f, 0.f, 268.f, 0.13f, 0.0f, 0.0f, 10.1f, 0.0f,  4.0f,  4.f, 1.95f, 1.95f,0.f,  0.f, 0.0f,  0.f, 1,
     F_SPELL|F_ATK_GND|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 8: Knight
    {"Knight",    "KNT", 3.f, 1766.f, 0.f, 202.f, 1.00f, 1.2f, 0.5f, 1.20f, 5.5f, 1.00f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 9: Archers (x2)
    {"Archers",   "ARC", 3.f,  305.f, 0.f, 113.f, 1.00f, 0.9f, 0.5f, 5.00f, 5.5f, 1.00f, 12.f, 0.50f, 0.0f, 0.f,  3.f, 1.0f,  0.f, 2,
     F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 10: Tesla (2x2, hides when idle!)
    {"Tesla",     "TSL", 4.f, 1183.f, 0.f, 220.f, 1.00f, 1.1f, 0.4f, 5.50f, 5.5f, 0.00f, 24.f, 0.50f, 0.0f, 2.f, 99.f, 1.0f, 25.f, 1,
     F_BUILDING|F_ATK_AIR|F_ATK_GND|F_RANGED|F_HIDE_IDLE, 0.f, 0.f, -1, 0},
    // 11: X-Bow (11.5 range siege!)
    {"X-Bow",     "XBW", 6.f, 1600.f, 0.f,  59.f, 1.00f, 0.4f, 0.4f, 11.5f,11.5f, 0.00f, 32.f, 0.60f, 0.0f, 3.f, 99.f, 3.5f, 30.f, 1,
     F_BUILDING|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 12: Goblin Barrel (flies from King to anywhere, spawns 3 Goblins)
    {"Gob Barrel","GBL", 3.f,    0.f, 0.f,   0.f, 1.00f, 0.0f, 0.0f, 1.50f, 0.0f,  8.0f,  8.f, 1.50f, 1.5f, 0.f,  0.f, 0.0f,  0.f, 3,
     F_SPELL|F_ATK_GND|F_ANYWHERE, 0.f, 0.f, TOK_GOBLIN, 3},
    // 13: Princess (9.0 range splash!)
    {"Princess",  "PRN", 3.f,  261.f, 0.f, 169.f, 1.00f, 3.0f, 0.3f, 9.00f, 9.5f, 1.00f, 12.f, 0.50f, 2.5f, 0.f,  3.f, 1.0f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 14: Goblin Gang (3 Goblins + 3 Spear Goblins)
    {"Gob Gang",  "GG",  3.f,  202.f, 0.f, 125.f, 1.00f, 1.1f, 0.6f, 0.50f, 5.5f, 2.00f,  0.f, 0.50f, 0.0f, 0.f,  2.f, 1.0f,  0.f, 6,
     F_ATK_AIR|F_ATK_GND, 0.f, 0.f, -1, 0},
    // 15: Inferno Tower (3-tier ramping beam!)
    {"Inferno T", "INF", 5.f, 1748.f, 0.f,  44.f, 1.00f, 0.4f, 0.4f, 6.00f, 6.0f, 0.00f, 28.f, 0.60f, 0.0f, 3.f, 99.f, 1.0f, 30.f, 1,
     F_BUILDING|F_ATK_AIR|F_ATK_GND|F_RANGED|F_INFERNO, 0.f, 0.f, -1, 0},
    // 16: Rocket (1485 dmg, 23% tower = 342)
    {"Rocket",    "RKT", 6.f,    0.f, 0.f,1485.f, 0.23f, 0.0f, 0.0f, 2.00f, 0.0f,  7.0f,  7.f, 2.00f, 2.0f, 0.f,  0.f, 0.0f,  0.f, 1,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 17: Lava Hound (air tank, spawns 6 Lava Pups on death!)
    {"Lava Hound","LAV", 7.f, 3581.f, 0.f,  54.f, 1.00f, 1.3f, 1.0f, 3.50f, 5.5f, 0.75f,  8.f, 0.75f, 0.0f, 0.f,  5.f, 1.0f,  0.f, 1,
     F_AIR|F_ATK_GND|F_TGT_BLDG|F_RANGED|F_DEATH_FX, 0.f, 0.f, TOK_LAVAPUP, 6},
    // 18: Balloon (air building bomber + Death Bomb!)
    {"Balloon",   "BLN", 5.f, 1677.f, 0.f, 640.f, 1.00f, 2.0f, 0.2f, 0.50f, 7.7f, 1.00f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_AIR|F_ATK_GND|F_TGT_BLDG|F_DEATH_FX, 240.f, 3.0f, -1, 0},
    // 19: Mega Minion (air high DPS)
    {"Mega Minion","MM", 3.f,  837.f, 0.f, 312.f, 1.00f, 1.5f, 0.4f, 1.60f, 5.5f, 1.00f, 20.f, 0.60f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_AIR|F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 20: Minions (x3 air)
    {"Minions",   "MIN", 3.f,  230.f, 0.f, 108.f, 1.00f, 1.2f, 0.5f, 2.50f, 5.5f, 1.50f, 20.f, 0.50f, 0.0f, 0.f,  2.f, 1.0f,  0.f, 3,
     F_AIR|F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 21: Tombstone (spawns 2 Skels every 3.5s + 4 on death!)
    {"Tombstone", "TMB", 3.f,  530.f, 0.f,   0.f, 1.00f, 3.5f, 1.0f, 0.00f, 0.0f, 0.00f,  0.f, 1.00f, 0.0f, 3.f, 99.f, 1.0f, 30.f, 1,
     F_BUILDING|F_SPAWNER|F_DEATH_FX, 0.f, 0.f, CARD_SKEL, 4},
    // 22: Zap (instant 2.5 rad + 0.5s stun!)
    {"Zap",       "ZAP", 2.f,    0.f, 0.f, 192.f, 0.25f, 0.0f, 0.0f, 2.50f, 0.0f,  0.0f,  0.f, 2.50f, 2.5f, 0.f,  0.f, 0.0f,  0.f, 1,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 23: Golem (5120 HP, Death Nova + 2 Golemites!)
    {"Golem",     "GLM", 8.f, 5120.f, 0.f, 312.f, 1.00f, 2.5f, 1.0f, 0.75f, 7.0f, 0.75f,  0.f, 0.75f, 0.0f, 0.f, 20.f, 3.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_DEATH_FX, 225.f, 2.0f, TOK_GOLEMITE, 2},
    // 24: Baby Dragon (air splash!)
    {"Baby Dragon","BDR",4.f, 1152.f, 0.f, 169.f, 1.00f, 1.5f, 0.3f, 3.50f, 5.5f, 1.50f, 10.f, 0.50f, 1.5f, 0.f,  5.f, 1.0f,  0.f, 1,
     F_AIR|F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 25: Mini P.E.K.K.A.
    {"Mini PEKKA","MPK", 4.f, 1390.f, 0.f, 755.f, 1.00f, 1.6f, 0.5f, 0.80f, 5.5f, 1.50f,  0.f, 0.45f, 0.0f, 0.f,  4.f, 1.0f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 26: Lightning (top 3 highest-HP targets in 3.5 rad + 0.5s stun!)
    {"Lightning", "LTG", 6.f,    0.f, 0.f,1057.f, 0.25f, 0.0f, 0.0f, 3.50f, 0.0f,  0.0f,  0.f, 3.50f, 3.5f, 0.f,  0.f, 0.0f,  0.f, 3,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE|F_STUN_KB, 0.f, 0.f, -1, 0},
    // 27: P.E.K.K.A.
    {"P.E.K.K.A.","PEK", 7.f, 3761.f, 0.f, 842.f, 1.00f, 1.8f, 0.5f, 1.20f, 5.0f, 0.75f,  0.f, 0.75f, 0.0f, 0.f, 18.f, 1.0f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 28: Battle Ram (charges 2x dmg + spawns 2 Barbarians!)
    {"Battle Ram","RAM", 4.f,  968.f, 0.f, 287.f, 1.00f, 0.4f, 0.1f, 0.50f, 5.5f, 1.00f,  0.f, 0.75f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_KAMIKAZE|F_CHARGE|F_DEATH_FX, 0.f, 0.f, TOK_BARB, 2},
    // 29: Dark Prince (shield 241 + charge 2x + 1.1 splash!)
    {"Dark Prince","DPR",4.f, 1201.f,241.f,266.f, 1.00f, 1.4f, 0.4f, 1.20f, 5.5f, 1.00f,  0.f, 0.60f, 1.1f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_CHARGE, 0.f, 0.f, -1, 0},
    // 30: Prince (charge 2x!)
    {"Prince",    "PRC", 5.f, 1920.f, 0.f, 392.f, 1.00f, 1.4f, 0.5f, 1.60f, 5.5f, 1.00f,  0.f, 0.60f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_CHARGE, 0.f, 0.f, -1, 0},
    // 31: Poison (8s DoT zone, 92 DPS, 23% tower = 21 DPS, 3.5 rad)
    {"Poison",    "PSN", 4.f,    0.f, 0.f,  92.f, 0.23f, 1.0f, 0.0f, 3.50f, 0.0f,  0.0f,  0.f, 3.50f, 3.5f, 0.f,  0.f, 0.0f,  8.f, 1,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE, 0.f, 0.f, -1, 0},
    // 32: Royal Giant (ranged 5.0 building targeter!)
    {"Royal Giant","RG", 6.f, 3164.f, 0.f, 307.f, 1.00f, 1.8f, 0.9f, 5.00f, 7.5f, 0.75f, 20.f, 0.75f, 0.0f, 0.f, 18.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_RANGED, 0.f, 0.f, -1, 0},
    // 33: Valkyrie (360° 2.0-tile ground splash!)
    {"Valkyrie",  "VLK", 4.f, 1907.f, 0.f, 266.f, 1.00f, 1.5f, 0.1f, 1.20f, 5.5f, 1.00f,  0.f, 0.50f, 2.0f, 0.f,  5.f, 1.0f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 34: Giant
    {"Giant",     "GNT", 5.f, 3968.f, 0.f, 253.f, 1.00f, 1.5f, 0.5f, 1.20f, 7.5f, 0.75f,  0.f, 0.75f, 0.0f, 0.f, 18.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG, 0.f, 0.f, -1, 0},
    // 35: Arrows (huge 4.0-tile AoE, 369 dmg, 20% tower = 74)
    {"Arrows",    "ARW", 3.f,    0.f, 0.f, 369.f, 0.20f, 0.0f, 0.0f, 4.00f, 0.0f, 22.0f, 22.f, 4.00f, 4.0f, 0.f,  0.f, 0.0f,  0.f, 1,
     F_SPELL|F_ATK_AIR|F_ATK_GND|F_ANYWHERE, 0.f, 0.f, -1, 0},
    // 36: Miner (deploy ANYWHERE, 20% crown tower dmg!)
    {"Miner",     "MNR", 3.f, 1211.f, 0.f, 195.f, 0.20f, 1.3f, 0.5f, 1.20f, 5.5f, 1.50f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_ANYWHERE, 0.f, 0.f, -1, 0},
    // 37: Wall Breakers (x2 fast kamikaze building bombers!)
    {"Wall Break","WB",  2.f,  330.f, 0.f, 282.f, 1.00f, 1.2f, 0.2f, 0.50f, 7.0f, 2.00f,  0.f, 0.40f, 1.5f, 0.f,  4.f, 1.0f,  0.f, 2,
     F_ATK_GND|F_TGT_BLDG|F_KAMIKAZE, 0.f, 0.f, -1, 0},
    // 38: Bats (x5 fast air swarm!)
    {"Bats",      "BAT", 2.f,   82.f, 0.f,  82.f, 1.00f, 1.2f, 0.6f, 1.20f, 5.5f, 2.00f,  0.f, 0.50f, 0.0f, 0.f,  1.f, 1.0f,  0.f, 5,
     F_AIR|F_ATK_AIR|F_ATK_GND, 0.f, 0.f, -1, 0},
    // 39: Bomb Tower (splash building + Death Bomb!)
    {"Bomb Tower","BT",  4.f, 1357.f, 0.f, 223.f, 1.00f, 1.8f, 0.5f, 6.00f, 6.0f, 0.00f, 10.f, 0.60f, 1.5f, 3.f, 99.f, 1.0f, 30.f, 1,
     F_BUILDING|F_ATK_GND|F_RANGED|F_DEATH_FX, 223.f, 3.0f, -1, 0},

    // 40: Barbarians (x5 tanky ground melee; equal-level Fireball 688 > 670 one-shots!)
    {"Barbarians","BRB", 5.f,  670.f, 0.f, 192.f, 1.00f, 1.3f, 0.4f, 0.70f, 5.5f, 1.00f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 1.0f,  0.f, 5,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 41: Skeleton Army (x15 fast ground swarm!)
    {"Skel Army", "SKA", 3.f,   81.f, 0.f,  81.f, 1.00f, 1.1f, 0.5f, 0.50f, 5.5f, 1.50f,  0.f, 0.40f, 0.0f, 0.f,  1.f, 1.0f,  0.f, 15,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 42: Bomber (2-elixir ground splash ranged; dies to Arrows 369 > 332!)
    {"Bomber",    "BMB", 2.f,  332.f, 0.f, 222.f, 1.00f, 1.8f, 0.2f, 4.50f, 5.5f, 1.00f, 10.f, 0.50f, 1.5f, 0.f,  3.f, 1.0f,  0.f, 1,
     F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 43: Wizard (5-elixir air+ground splash ranged!)
    {"Wizard",    "WIZ", 5.f,  720.f, 0.f, 281.f, 1.00f, 1.4f, 0.4f, 5.50f, 5.5f, 1.00f, 18.f, 0.50f, 1.5f, 0.f,  4.f, 1.0f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 44: Witch (5-elixir air+ground splash + spawns 4 Skeletons every 7.0s!)
    {"Witch",     "WTC", 5.f,  838.f, 0.f, 134.f, 1.00f, 1.1f, 0.7f, 5.50f, 5.5f, 1.00f, 18.f, 0.50f, 1.0f, 0.f,  4.f, 1.0f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_RANGED|F_SPAWNER, 0.f, 0.f, -1, 0},

    // 45..108: generated cards (gen_cards.py, Level 11 from the game's CSV tables).
#define C26_GEN_CARD_ROWS
#include "clash26_cards_gen.h"
#undef C26_GEN_CARD_ROWS

    // --- Spawned Token Unit Types (NUM_CARDS + 0..4, then generated tokens) ---
    // Golemite
    {"Golemite",  "GLm", 0.f, 1039.f, 0.f,  84.f, 1.00f, 2.5f, 1.0f, 0.50f, 7.0f, 0.75f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 0.3f,  0.f, 1,
     F_ATK_GND|F_TGT_BLDG|F_DEATH_FX, 100.f, 2.0f, -1, 0},
    // 46: Lava Pup
    {"Lava Pup",  "PUP", 0.f,  215.f, 0.f,  82.f, 1.00f, 1.7f, 1.0f, 1.60f, 5.5f, 1.00f, 10.f, 0.45f, 0.0f, 0.f,  5.f, 0.3f,  0.f, 1,
     F_AIR|F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
    // 47: Barbarian (Battle Ram death spawn)
    {"Barbarian", "BRb", 0.f,  670.f, 0.f, 192.f, 1.00f, 1.3f, 0.4f, 0.70f, 5.5f, 1.00f,  0.f, 0.50f, 0.0f, 0.f,  6.f, 0.3f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 48: Goblin
    {"Goblin",    "GOB", 0.f,  202.f, 0.f, 125.f, 1.00f, 1.1f, 0.4f, 0.50f, 5.5f, 2.00f,  0.f, 0.50f, 0.0f, 0.f,  2.f, 0.5f,  0.f, 1,
     F_ATK_GND, 0.f, 0.f, -1, 0},
    // 49: Spear Goblin
    {"Spear Gob", "SGB", 0.f,  133.f, 0.f,  82.f, 1.00f, 1.6f, 0.5f, 5.00f, 5.5f, 2.00f, 10.f, 0.50f, 0.0f, 0.f,  1.f, 0.5f,  0.f, 1,
     F_ATK_AIR|F_ATK_GND|F_RANGED, 0.f, 0.f, -1, 0},
#define C26_GEN_TOKEN_ROWS
#include "clash26_cards_gen.h"
#undef C26_GEN_TOKEN_ROWS
};

#define C26_GEN_EXT_TABLES
#include "clash26_cards_gen.h"
#undef C26_GEN_EXT_TABLES

// 9 Competitive Clash Royale Meta Decks + GIANTBEAT + 5 Classic Early/Mid-Arena Decks (all 45 cards!).
static const char* DECK_NAMES[NUM_DECKS] = {
    "HOG26", "LOGBAIT", "XBOW30", "LAVALOON", "GOLEM",
    "PEKKABS", "RG", "GIANTDP", "MINERWB", "GIANTBEAT",
    "ARENABEAT", "ARENABAIT", "ARENABARBS", "ARENAWITCH", "ARENAHOGWIZ"
};

static const int META_DECKS[NUM_DECKS][DECK_N] = {
    {CARD_HOG, CARD_MUSK, CARD_IGOLEM, CARD_CANNON, CARD_SKEL, CARD_ISPIRIT, CARD_FIREBALL, CARD_LOG},
    {CARD_GBARREL, CARD_PRINCESS, CARD_GGANG, CARD_KNIGHT, CARD_INFERNO, CARD_ROCKET, CARD_ISPIRIT, CARD_LOG},
    {CARD_XBOW, CARD_TESLA, CARD_ARCHERS, CARD_KNIGHT, CARD_SKEL, CARD_ISPIRIT, CARD_FIREBALL, CARD_LOG},
    {CARD_LAVA, CARD_BALLOON, CARD_MMINION, CARD_MINIONS, CARD_TOMB, CARD_VALK, CARD_FIREBALL, CARD_ZAP},
    {CARD_GOLEM, CARD_BABYDRAG, CARD_MPEKKA, CARD_MMINION, CARD_SKEL, CARD_TOMB, CARD_LIGHTNING, CARD_ZAP},
    {CARD_PEKKA, CARD_BRAM, CARD_DPRINCE, CARD_MUSK, CARD_MINIONS, CARD_POISON, CARD_ZAP, CARD_ARROWS},
    {CARD_RG, CARD_VALK, CARD_MMINION, CARD_ISPIRIT, CARD_SKEL, CARD_CANNON, CARD_FIREBALL, CARD_LOG},
    {CARD_GIANT, CARD_PRINCE, CARD_DPRINCE, CARD_MMINION, CARD_MINIONS, CARD_ARROWS, CARD_ZAP, CARD_FIREBALL},
    {CARD_MINER, CARD_WBREAK, CARD_VALK, CARD_BATS, CARD_BTOWER, CARD_GGANG, CARD_POISON, CARD_LOG},
    // GIANTBEAT (deck 9): Giant, Musketeer, Minions, Valkyrie, Archers, Skeletons, Fireball, Arrows
    {CARD_GIANT, CARD_MUSK, CARD_MINIONS, CARD_VALK, CARD_ARCHERS, CARD_SKEL, CARD_FIREBALL, CARD_ARROWS},
    // Early-Arena Beatdown (deck 10): Giant, Mini PEKKA, Baby Dragon, Prince, Archers, Skeletons, Fireball, Arrows
    {CARD_GIANT, CARD_MPEKKA, CARD_BABYDRAG, CARD_PRINCE, CARD_ARCHERS, CARD_SKEL, CARD_FIREBALL, CARD_ARROWS},
    // Early-Arena Bait/Control (deck 11): Goblin Barrel, Knight, Valkyrie, Mini PEKKA, Tombstone, Minions, Arrows, Fireball
    {CARD_GBARREL, CARD_KNIGHT, CARD_VALK, CARD_MPEKKA, CARD_TOMB, CARD_MINIONS, CARD_ARROWS, CARD_FIREBALL},
    // Arena Barbarians Beatdown (deck 12): Giant, Barbarians, Wizard, Bomber, Skarmy, Archers, Fireball, Arrows
    {CARD_GIANT, CARD_BARBS, CARD_WIZARD, CARD_BOMBER, CARD_SKARMY, CARD_ARCHERS, CARD_FIREBALL, CARD_ARROWS},
    // Arena Giant Witch Swarm (deck 13): Giant, Witch, Mini PEKKA, Skarmy, Baby Dragon, Bomber, Arrows, Fireball
    {CARD_GIANT, CARD_WITCH, CARD_MPEKKA, CARD_SKARMY, CARD_BABYDRAG, CARD_BOMBER, CARD_ARROWS, CARD_FIREBALL},
    // Arena Hog Wizard Barbs (deck 14): Hog Rider, Barbarians, Wizard, Witch, Valkyrie, Skarmy, Zap, Fireball
    {CARD_HOG, CARD_BARBS, CARD_WIZARD, CARD_WITCH, CARD_VALK, CARD_SKARMY, CARD_ZAP, CARD_FIREBALL},
};

// Official Clash Royale card stat multiplier table relative to Level 11 (256/100 base).
static const float CARD_LVL_SCALE[16] = {
    1.0f,
    100.0f / 256.0f, // Lv 1  (0.3906)
    110.0f / 256.0f, // Lv 2  (0.4297)
    121.0f / 256.0f, // Lv 3  (0.4727)
    133.0f / 256.0f, // Lv 4  (0.5195)
    146.0f / 256.0f, // Lv 5  (0.5703)
    160.0f / 256.0f, // Lv 6  (0.6250)
    176.0f / 256.0f, // Lv 7  (0.6875)
    193.0f / 256.0f, // Lv 8  (0.7539)
    212.0f / 256.0f, // Lv 9  (0.8281)
    233.0f / 256.0f, // Lv 10 (0.9102)
    256.0f / 256.0f, // Lv 11 (1.0000 - Tournament Standard)
    281.0f / 256.0f, // Lv 12 (1.0977)
    309.0f / 256.0f, // Lv 13 (1.2070)
    340.0f / 256.0f, // Lv 14 (1.3281)
    374.0f / 256.0f, // Lv 15 (1.4609)
};

// Official Clash Royale Princess & King Tower HP/DMG tables (Levels 1..15; Lv 11 = 3052/109 & 4824/109).
static const float TOWER_PRINCESS_HP[16] = {
    3052.f, 1400.f, 1512.f, 1624.f, 1750.f, 1890.f, 2030.f, 2184.f,
    2352.f, 2534.f, 2786.f, 3052.f, 3346.f, 3668.f, 4032.f, 4424.f
};
static const float TOWER_PRINCESS_DMG[16] = {
    109.f, 50.f, 54.f, 58.f, 62.f, 67.f, 72.f, 78.f,
    84.f, 90.f, 99.f, 109.f, 119.f, 131.f, 144.f, 158.f
};
static const float TOWER_KING_HP[16] = {
    4824.f, 2400.f, 2568.f, 2736.f, 2904.f, 3096.f, 3312.f, 3528.f,
    3768.f, 4008.f, 4392.f, 4824.f, 5304.f, 5832.f, 6408.f, 7032.f
};
static const float TOWER_KING_DMG[16] = {
    109.f, 50.f, 54.f, 58.f, 62.f, 67.f, 72.f, 78.f,
    84.f, 90.f, 99.f, 109.f, 119.f, 131.f, 144.f, 158.f
};

// Native Tower Lv11 stats & geometry.
#define PRINCESS_HP 3052.0f
#define PRINCESS_DMG 109.0f
#define PRINCESS_CD 0.8f
#define PRINCESS_FIRST_HIT 0.4f
#define PRINCESS_RANGE 7.5f
#define PRINCESS_RAD 1.0f
#define PRINCESS_PROJ_SPEED 12.0f

#define KING_HP 4824.0f
#define KING_DMG 109.0f
#define KING_CD 1.0f
#define KING_FIRST_HIT 0.5f
#define KING_RANGE 7.0f
#define KING_RAD 1.4f
#define KING_PROJ_SPEED 20.0f

#define FIREBALL_TOWER_DMG 172.0f
#define FIREBALL_PUSHBACK 1.0f
#define ROCKET_PUSHBACK 1.8f
#define LOG_TOWER_DMG 35.0f
#define LOG_PUSHBACK 0.7f
#define LOG_RAD_Y 0.6f
#define IGOLEM_DEATH_DMG 84.0f
#define IGOLEM_DEATH_RAD 2.0f
#define IGOLEM_SLOW_DUR 2.0f
#define IGOLEM_SLOW_MULT 0.70f
#define ISPIRIT_SPLASH_RAD 1.5f
#define ISPIRIT_FREEZE_DUR 1.1f
#define ISPIRIT_LEAP_SPEED 8.0f
#define HOG_JUMP_SPEED 2.667f
#define ZAP_STUN_DUR 0.5f
#define INFERNO_DMG_T1 44.0f
#define INFERNO_DMG_T2 159.0f
#define INFERNO_DMG_T3 847.0f
#define BOMB_FUSE_SEC 3.0f
#define CHARGE_DIST_REQ 3.0f
#define WITCH_SPAWN_CD 7.0f
#define WITCH_FIRST_SPAWN 1.0f

// Reward shaping parameters (zero-sum Tower PBRS + Combat-Trade shaping + gentle spell-whiff).
#define PBRS_BETA 0.08f
#define PBRS_GAMMA 0.9997f
#define TRADE_REWARD_SCALE 0.003f
#define OVERFLOW_GRACE_SEC 2.0f
#define OVERFLOW_PENALTY_STEP 0.002f
#define SPELL_KING_PENALTY 0.15f
#define SPELL_WHIFF_PENALTY 0.015f

typedef struct {
    float x;
    float y;
    float hp;
    float max_hp;
    float cd;
    float range;
    float radius;
    float footprint;
    float dmg;
    float hit_speed;
    float first_hit;
    float proj_speed;
    float freeze_timer;
    float slow_timer;
    int target_unit;
    int alive;
    int active;
} Tower;

typedef struct {
    float x;
    float y;
    float vx;
    float vy;
    float hp;
    float max_hp;
    float shield;
    float max_shield;
    float deploy_timer;
    float attack_cd;
    float life_timer;
    float freeze_timer;
    float slow_timer;
    float charge_dist;  // distance run uninterrupted (for Prince/DarkPrince/BattleRam)
    float ramp_time;    // Inferno Tower continuous lock time (0..4s)
    float spawn_timer;  // Tombstone / Witch periodic skeleton spawn timer
    float eq_value;     // Elixir equity attributed to this unit (0 for free spawns)
    uint16_t hit_log_id;
    int8_t alive;
    int8_t owner;
    int16_t card;
    int8_t hidden;      // Tesla hidden underground when idle
    int8_t target_kind; // 0=none, 1=unit, 2=tower
    int16_t target_idx;
    // --- v4.4 generated-card mechanics (appended: designated initializers stay in order) ---
    float scale;        // level multiplier captured at spawn (Mirror +1 level, clones)
    float buff_t[C26_UNIT_BUFFS];     // remaining time of each active buff
    float buff_tick[C26_UNIT_BUFFS];  // DPS / heal tick timer
    float buff_scale[C26_UNIT_BUFFS]; // caster level multiplier
    int16_t buff_id[C26_UNIT_BUFFS];  // BuffSpec id, -1 = free slot
    int8_t buff_src[C26_UNIT_BUFFS];  // owner of the caster
    float spd_mul;      // movement multiplier from buffs (0 = stunned)
    float hit_mul;      // attack-speed multiplier from buffs
    float dash_cd;      // Bandit / Mega Knight / Golden Knight dash cooldown
    float dash_t;       // > 0 while dashing / jumping
    float dash_tx, dash_ty;
    float immune_t;     // dash invulnerability
    float idle_t;       // time since last attack (Royal Ghost, Battle Healer)
    float mana_t;       // Elixir Collector production timer
    float abil_cd;      // champion ability cooldown
    float abil_t;       // champion ability remaining time
    float special_cd;   // Fisherman hook cooldown
    float fuse;         // > 0: zero-HP bomb / bottle counting down to its death effect
    int16_t spawn_left; // units left in the current spawn wave
    int16_t spawned;    // total units spawned (Phoenix Egg limit)
    int16_t parent;     // attached to this unit (Ram Rider, Goblin Giant's spear goblins)
    int16_t chain_left; // Golden Knight ability dashes left
    int16_t dash_last;  // last unit hit by a dash (the chain skips it)
    int16_t souls;      // Skeleton King souls
    int8_t invisible;   // Royal Ghost / Archer Queen cloak: untargetable by troops & towers
    int8_t combo;       // Monk 3-hit combo counter
    int8_t cursed_by;   // Mother Witch curse: owner that gets a Cursed Hog, -1 none
    int8_t is_clone;
} Unit;

typedef struct {
    float x;
    float y;
    float tx;
    float ty;
    float speed;
    float dmg;
    float tower_dmg;
    float radius;
    float pushback;
    int8_t alive;
    int8_t owner;
    int8_t kind;        // 0=single, 1=spell_aoe, 2=ice_spirit_leap, 3=unit_splash, 4=goblin_barrel
    int16_t src_card;
    int8_t hits_air;
    int16_t target_unit; // >=0 unit index, -1..-3 enemy tower, -10 ground AoE
    // v4.4 generated projectiles (kind 5 = ProjSpec homing / splash, 6 = piercing line,
    // 7 = chain lightning, 8 = Fisherman hook; the axe is a returning line).
    int16_t spec;       // ProjSpec id (-1 legacy)
    int16_t src_unit;   // shooter (boomerang return, hook, reflect), -1 none
    float dir_x, dir_y; // unit direction for piercing / line projectiles
    float dist_left;    // remaining travel for line projectiles
    float scale;        // shooter level multiplier
    uint32_t hit_mask[MAX_UNITS / 32]; // units already hit by a piercing projectile
    uint8_t hit_tower_mask;
    int16_t chain_left;
    int8_t returning;   // boomerang on its way back
    float spell_val;    // elixir value this spell projectile has dealt (spell reward)
} Projectile;

typedef struct {
    float x;
    float y;
    float dir;
    float dist_left;
    uint16_t id;
    int8_t alive;
    int8_t owner;
    uint8_t hit_tower_mask;
    uint8_t hit_any;
    float spell_val;    // elixir value dealt so far (spell reward)
} LogWave;

typedef struct {
    float x;
    float y;
    float radius;
    float dmg;          // DPS for poison, burst dmg for death bomb
    float tower_dmg;
    float timer;        // remaining duration or fuse
    float tick_cd;      // poison tick timer
    int8_t active;
    int8_t owner;
    int8_t kind;        // 0=poison_dot, 1=death_bomb, 2=area effect, 4=delayed projectile impact
    uint8_t hit_any;
    // v4.4 kind 2: generated area effect (Rage, Freeze, Tornado, Graveyard, Earthquake, ...)
    float life;         // total lifetime
    float age;          // time since the effect started (after its start delay)
    float hit_cd;       // time to the next periodic application
    float spawn_cd;     // Graveyard / Skeleton King spawn timer
    float scale;        // caster level multiplier
    int16_t spec;       // AreaSpec id (ProjSpec id for kind 4)
    int16_t follow;     // unit the zone follows (Monk deflect, Skeleton King souls), -1 none
    int16_t spawn_left; // units still to spawn
    int16_t src_card;   // spell card that made it (spell reward), -1 for unit effects
    float spell_val;
} AreaZone;

typedef struct {
    float wx;
    float wy;
    float timer;
    int8_t active;
    int8_t owner;
    int16_t card;       // card that resolves (Mirror: the copied card)
    float scale;        // level multiplier (Mirror: +1 level)
    int16_t shown;      // card the opponent sees played (Mirror)
    float cost;         // elixir paid
} PendingPlay;

typedef struct {
    int deck_id;
    int tower_level;
    float card_scale[NUM_UNIT_TYPES];
    float elixir;
    int8_t deck[DECK_N]; // [0..3] hand, [4..7] cycle queue (values in 0..NUM_CARDS-1)
    Tower towers[3];
    int crowns;
    int cards_played;
    float damage_dealt;
    float combat_trade;
    float overflow_timer;
    int king_spell_penalized;
    // FAIR public belief about opponent (updated ONLY on public spawns/casts).
    float belief_elixir_lo;
    float belief_elixir_hi;
    uint8_t opp_revealed[NUM_CARDS];
    uint8_t opp_cycle_dist[NUM_CARDS];
    int opp_rev_cnt;
    // v4.4
    int last_card;      // last card played (Mirror copies it at +1 level), -1 none
    float last_scale;   // its level multiplier
    int champ_unit;     // live champion unit index, -1 none
    int abilities_used;
    // v4.6
    uint8_t played_mask[NUM_CARDS]; // cards this side has played this match (cycle order known)
} Side;

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float policy_0_score;
    float policy_1_score;
    float draw_rate;
    float crowns_0;
    float crowns_1;
    float cards_played;
    float invalids;
    float trade_0;      // side 0's elixir-equity gain over the match (trade_value_scale > 0)
    float scen_push;    // EMA score in the push-at-the-bridge scenario
    float scen_counter; // EMA score in the counterpush scenario
    float drill_def;    // mean EMA defence score over drill threats (focus side)
    float spell_casts;  // avg valued damage spells cast per match by side 0
    float spell_whiffs; // avg 0-hit spells per match by side 0 (whiff% = spell_whiffs / spell_casts)
    float spell_net;    // avg sum(value - cost) of spells per match by side 0
    float drill_s;      // live EMA (0.95/0.05) of focus-side drill score
    float drill_spent;  // live EMA (0.95/0.05) of defender elixir spent per drill
    float n;
};

typedef struct Client {
    int win_w;
    int win_h;
    float tile_px;
    int arena_x;
    int arena_y;
    int selected_slot;
    int human_mode;
    int pending_action;
    float fx_x[16];
    float fx_y[16];
    float fx_r[16];
    float fx_t[16];
    int fx_kind[16];    // 1=fire, 2=frost, 3=freeze, 4=zap/lightning, 5=arrows
} Client;

struct Env {
    Log log;
    Agent agents[2];
    int tag;
    int boundary_reached;
    int num_agents;
    int num_bots;
    int bot_policy;        // -1 = mixed curriculum (RND/SPAM/DEF/META-PRO), 0..3 = fixed
    int active_bot_policy; // effective bot rung for current episode (0..3)
    int bot_pref_lane;     // randomized 0=left / 1=right lane tie-breaker per episode
    int p0_deck;        // -1 = random meta deck, 0..11 = fixed deck (0 = Hog 2.6, 9 = GIANTBEAT)
    int p1_deck;        // -1 = random meta deck, 0..11 = fixed deck
    int p0_level;       // 1..15 fixed, -1 = custom low-level profile (G4/M5/S2/Arw4/Arc4/V5/Min1/FB4, Tw4), -2 = overleveled rand [4..8], -3 = symmetrized self-play
    int p1_level;       // 1..15 fixed, -1 = custom low-level profile, -2 = overleveled rand [4..8] (Tw [4..7]), -3 = symmetrized self-play
    float hog26_bias;   // when both decks -1: prob that one random side plays focus_deck
    int focus_deck;     // deck favoured by hog26_bias (default Hog 2.6)
    int focus_side;     // side that gets focus_deck: -1 random, 0 or 1 (exploiter training)
    int focus_opp_level; // level mode of the non-focus side under -3 (default -2; -4 = DR)
    float proc_deck_frac; // prob that a randomly drawn deck is a procedural one (DECK_PROC)
    int opp_mix;          // 1: the focus deck meets mirror / counter / random / meta decks
    float scenario_frac;  // prob that a match starts from a generated scenario (c26_scenario)
    int scen_type;        // scenario of the current match (0 = normal start)
    float scen_score[C26_N_SCEN];  // EMA of the focus side's score per scenario (adaptive mix)
    float spell_value_scale;   // reward per elixir of spell value above its cost (zero-sum)
    float spell_whiff_penalty; // penalty for a 0-hit spell (default SPELL_WHIFF_PENALTY)
    float trade_value_scale;   // reward per elixir of equity traded (zero-sum potential shaping)
    float combat_trade_scale; // legacy non-PBRS non-tank combat-trade scale (0 = pure PBRS!)
    float overflow_grace_sec; // seconds allowed at 10 elixir before overflow penalty ticks
    int mirror_aug;           // 1 = random per-side left-right mirror augmentation each match
    int mirror_x[2];          // active horizontal mirror bit per side (0 or 1)
    float pbrs_gamma;        // discount of the potential-based shaping: must equal train.gamma
    float last_trade;        // side 0's equity lead at the previous step
    float trade_sum0;        // side 0's equity gain this match (log)
    int scen_force;          // > 0: every match starts from this scenario (evaluation)
    int scen_side;           // side the scenario is about (-1: random)
    // v4.6 interaction drills (c26_apply_drill): short episodes, a threat at the bridge
    float drill_frac;        // prob that an episode is a drill
    int drill_force;         // evaluation: >= 0 forces every episode to drill this card
    int drill_side;          // evaluation: defending side (-1: focus-biased random)
    float drill_end;         // match_time when the current drill ends (0: not a drill)
    int drill_def;           // defending side of the current drill
    int drill_threat;        // its main threat card
    float drill_hp0[3];      // defender tower HP at the start
    float drill_eq0;         // defender's equity lead at the start (elixir)
    float drill_score[NUM_CARDS]; // EMA of the focus side's defence score per threat card
    int drills_done;         // evaluation: drills finished
    float last_drill_s, last_drill_dmg, last_drill_eq;
    float drill_wave2;       // prob that a drill gets a second wave (over-defending costs)
    float drill_board;       // drill score: board equity counts this much of banked elixir
    float drill_covered_frac;// prob a drill starts with a friendly defender already on lane
    float drill_wave2_t;     // match_time of the pending second wave (0: none)
    float drill_spent;       // elixir the defender played during the drill
    float last_drill_spent;
    float drill_s_ema;       // live EMA of focus-side drill score
    float drill_spent_ema;   // live EMA of defender elixir spent per drill
    int s0_spell_casts;      // side 0 valued spells settled this match
    int s0_spell_whiffs;     // side 0 0-hit spells this match
    float s0_spell_net;      // side 0 sum(value - cost) of spells this match
    float deploy_delay;
    float deploy_delay_min, deploy_delay_max; // per side, per match (default deploy_delay)
    float side_delay[2];
    unsigned int rng;

    Side sides[2];
    int units_hi;       // 1 + highest live unit index (avoids scanning dead tail slots)
    int n_projs;        // dense swap-remove projectile count
    int n_logs;         // dense swap-remove log wave count
    int n_zones;        // dense swap-remove zone count
    int n_pending;      // dense swap-remove pending play count
    uint16_t next_log_id;
    float match_time;
    int tick;
    float last_potential[2];
    float episode_return[2];
    int invalids;

    Unit units[MAX_UNITS];
    Projectile projs[MAX_PROJS];
    LogWave logs[MAX_LOGS];
    AreaZone zones[MAX_ZONES];
    PendingPlay pending[MAX_PENDING];

    int cur_src;        // unit currently attacking (projectile owner for reflect / deflect)
    float* spell_acc;   // value accumulator of the spell being resolved (NULL: none)
    int spell_owner;    // its caster
    Client* client;
};
typedef Env Clash26;

// v4.4 hooks into clash26_mech.h (defined after the core helpers).
static inline float c26_card_cost(const Side* s, int cid);
static inline int c26_card_blocked(const Clash26* env, int owner, int cid);
static inline int c26_placement_card(const Side* s, int cid);
static inline float c26x_dmg_taken_mul(const Unit* u);
static void c26x_on_spawn(Clash26* env, int ui, float scale);
static void c26x_on_death(Clash26* env, int ui, float* p0, float* p1);
static int c26x_execute_card(Clash26* env, int owner, int cid, float wx, float wy, float scale,
    float* p0, float* p1);
static int c26x_ability_ready(const Clash26* env, int owner);
static void c26x_use_ability(Clash26* env, int owner, float* p0, float* p1);
static inline int c26x_gen(int t);

static inline void puf_set_bot_policy(Env* env, int bot_policy) {
    env->bot_policy = bot_policy;
    env->active_bot_policy = (bot_policy >= 0 && bot_policy < NUM_BOT_POLICIES)
        ? bot_policy : BOT_META_PRO;
}

static inline float c26_clamp(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static inline float c26_dist2(float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    return dx * dx + dy * dy;
}

static inline void cell_to_ego_xy(int cell, float* ox, float* oy) {
    int gx = cell % GRID_X;
    int gy = cell / GRID_X;
    *ox = ((float)gx + 0.5f) * (ARENA_W / (float)GRID_X);
    *oy = ((float)gy + 0.5f) * (ARENA_H / (float)GRID_Y);
}

static inline void ego_to_world(int owner, float ex, float ey, float* wx, float* wy) {
    if (owner == 0) {
        *wx = ex;
        *wy = ey;
    } else {
        *wx = ARENA_W - ex;
        *wy = ARENA_H - ey;
    }
}

static inline void world_to_ego(int owner, float wx, float wy, float* ex, float* ey) {
    ego_to_world(owner, wx, wy, ex, ey);
}

static inline int c26_mirror_cell(int cell, int mx) {
    if (!mx) return cell;
    int gx = cell % GRID_X;
    int gy = cell / GRID_X;
    return gy * GRID_X + (GRID_X - 1 - gx);
}

static inline int world_to_ego_cell(int owner, float wx, float wy) {
    float ex, ey;
    world_to_ego(owner, wx, wy, &ex, &ey);
    int gx = (int)(ex / (ARENA_W / (float)GRID_X));
    int gy = (int)(ey / (ARENA_H / (float)GRID_Y));
    if (gx < 0) {
        gx = 0;
    }
    if (gx >= GRID_X) {
        gx = GRID_X - 1;
    }
    if (gy < 0) {
        gy = 0;
    }
    if (gy >= GRID_Y) {
        gy = GRID_Y - 1;
    }
    return gy * GRID_X + gx;
}

static inline float elixir_rate_at(float t) {
    if (t >= TRIPLE_ELIXIR_TIME) {
        return 10.0f / 9.3f;
    }
    if (t >= DOUBLE_ELIXIR_TIME) {
        return 10.0f / 14.0f;
    }
    return 10.0f / 28.0f;
}

static inline int ego_pocket_left_open(const Clash26* env, int owner) {
    int opp = 1 - owner;
    int ti = (owner == 0) ? TOWER_LEFT : TOWER_RIGHT;
    return !env->sides[opp].towers[ti].alive;
}

static inline int ego_pocket_right_open(const Clash26* env, int owner) {
    int opp = 1 - owner;
    int ti = (owner == 0) ? TOWER_RIGHT : TOWER_LEFT;
    return !env->sides[opp].towers[ti].alive;
}

static inline int rect_overlaps(float x0, float y0, float s0, float x1, float y1, float s1) {
    float half = 0.5f * (s0 + s1) - 1e-3f;
    return fabsf(x0 - x1) < half && fabsf(y0 - y1) < half;
}

static inline int unit_can_hit(const CardSpec* atk, const Unit* target) {
    if (target->hidden || target->invisible || target->parent >= 0 || target->fuse > 0.0f) {
        return 0;
    }
    const CardSpec* ts = &CARDS[target->card];
    if ((atk->flags & F_TGT_BLDG) && !(ts->flags & F_BUILDING)) {
        return 0;
    }
    if (ts->flags & F_AIR) {
        return (atk->flags & F_ATK_AIR) != 0;
    }
    return (atk->flags & F_ATK_GND) != 0;
}

// Check if ego cell (0..143) is legal for deploying card_id for player `owner`.
static int cell_legal_for_card(const Clash26* env, int owner, int card_id, int cell) {
    if (c26_card_blocked(env, owner, card_id)) {
        return 0;
    }
    card_id = c26_placement_card(&env->sides[owner], card_id);
    const CardSpec* cs = &CARDS[card_id];
    float ex, ey;
    cell_to_ego_xy(cell, &ex, &ey);

    // Deploy-anywhere spells (Fireball, Rocket, Zap, Lightning, Poison, Arrows, Goblin Barrel).
    if ((cs->flags & F_ANYWHERE) && (cs->flags & F_SPELL)) {
        return 1;
    }

    float wx, wy;
    ego_to_world(owner, ex, ey, &wx, &wy);

    // Deploy-anywhere troop (Miner): anywhere except inside alive towers.
    if (cs->flags & F_ANYWHERE) {
        for (int p = 0; p < 2; p++) {
            for (int t = 0; t < 3; t++) {
                const Tower* tw = &env->sides[p].towers[t];
                if (tw->alive && rect_overlaps(wx, wy, 1.0f, tw->x, tw->y, tw->footprint)) {
                    return 0;
                }
            }
        }
        return 1;
    }

    // Territory check (exact 1x1 tile 18x32): own side (ey < 15.0 -> gy 0..14)
    // or unlocked pocket (17.0 <= ey <= 22.0 -> gy 17..21; NEVER inside river 15..17!).
    int in_territory = 0;
    if (ey < RIVER_Y0) {
        in_territory = 1;
    } else if (ey >= RIVER_Y1 && ey <= 22.0f) {
        if (ex <= ARENA_W * 0.5f && ego_pocket_left_open(env, owner)) {
            in_territory = 1;
        }
        if (ex >= ARENA_W * 0.5f && ego_pocket_right_open(env, owner)) {
            in_territory = 1;
        }
    }
    if (!in_territory) {
        return 0;
    }

    if (card_id == CARD_LOG) {
        return 1;
    }

    int is_bld = (cs->flags & F_BUILDING) != 0;
    float my_fp = is_bld ? cs->footprint : 1.0f;
    if (is_bld) {
        float half = 0.5f * my_fp - 0.01f;
        if (ey < half || ey > ARENA_H - half || ex < half || ex > ARENA_W - half) {
            return 0;
        }
        if (ey + half > RIVER_Y0 && ey - half < RIVER_Y1) {
            return 0;
        }
    }

    for (int p = 0; p < 2; p++) {
        for (int t = 0; t < 3; t++) {
            const Tower* tw = &env->sides[p].towers[t];
            if (tw->alive && rect_overlaps(wx, wy, my_fp, tw->x, tw->y, tw->footprint)) {
                return 0;
            }
        }
    }

    if (is_bld) {
        for (int i = 0; i < env->units_hi; i++) {
            const Unit* u = &env->units[i];
            if (u->alive && (CARDS[u->card].flags & F_BUILDING)
                    && rect_overlaps(wx, wy, my_fp, u->x, u->y, CARDS[u->card].footprint)) {
                return 0;
            }
        }
        // Check own pending buildings only (FAIR visibility).
        for (int i = 0; i < env->n_pending; i++) {
            const PendingPlay* pp = &env->pending[i];
            if (pp->owner == owner && (CARDS[pp->card].flags & F_BUILDING)
                    && rect_overlaps(wx, wy, my_fp, pp->wx, pp->wy, CARDS[pp->card].footprint)) {
                return 0;
            }
        }
    }
    return 1;
}

// Precomputed static LUTs (initialized once in puf_init before worker threads launch).
// Ego tower coordinates are identical for both owners and indexed by 6-bit alive mask (0..63).
static unsigned char C26_TROOP_LUT[64][GRID_CELLS];
static unsigned char C26_MINER_LUT[64][GRID_CELLS];
static unsigned char C26_LOG_LUT[4][GRID_CELLS];
static unsigned char C26_BLD2_LUT[64][GRID_CELLS];
static unsigned char C26_BLD3_LUT[64][GRID_CELLS];
static obs_t C26_CARD_SEM[NUM_CARDS][CARD_SEM_FEAT];
static int C26_TABLES_READY = 0;

static void c26_init_tables(void) {
    if (C26_TABLES_READY) {
        return;
    }
    static const float TW_EX[6] = {3.5f, 14.5f, 9.0f, 3.5f, 14.5f, 9.0f};
    static const float TW_EY[6] = {6.5f, 6.5f, 3.0f, 25.5f, 25.5f, 29.0f};
    static const float TW_FP[6] = {3.0f, 3.0f, 4.0f, 3.0f, 3.0f, 4.0f};

    for (int pok = 0; pok < 4; pok++) {
        int pok_l = pok & 1;
        int pok_r = (pok >> 1) & 1;
        memset(C26_LOG_LUT[pok], 0, GRID_CELLS);
        for (int c = 0; c < GRID_CELLS; c++) {
            float ex, ey;
            cell_to_ego_xy(c, &ex, &ey);
            if (ey < RIVER_Y0) {
                C26_LOG_LUT[pok][c] = 1;
            } else if (ey >= RIVER_Y1 && ey <= 22.0f) {
                if ((ex <= ARENA_W * 0.5f && pok_l)
                        || (ex >= ARENA_W * 0.5f && pok_r)) {
                    C26_LOG_LUT[pok][c] = 1;
                }
            }
        }
    }

    for (int m = 0; m < 64; m++) {
        int pok_l = ((m & 8) == 0);
        int pok_r = ((m & 16) == 0);
        int pok = pok_l | (pok_r << 1);
        for (int c = 0; c < GRID_CELLS; c++) {
            float ex, ey;
            cell_to_ego_xy(c, &ex, &ey);
            int ok_m = 1, ok_b2 = 1, ok_b3 = 1;
            for (int k = 0; k < 6; k++) {
                if (!(m & (1 << k))) {
                    continue;
                }
                if (rect_overlaps(ex, ey, 1.0f, TW_EX[k], TW_EY[k], TW_FP[k])) {
                    ok_m = 0;
                }
                if (rect_overlaps(ex, ey, 2.0f, TW_EX[k], TW_EY[k], TW_FP[k])) {
                    ok_b2 = 0;
                }
                if (rect_overlaps(ex, ey, 3.0f, TW_EX[k], TW_EY[k], TW_FP[k])) {
                    ok_b3 = 0;
                }
            }
            int in_terr = C26_LOG_LUT[pok][c];
            C26_MINER_LUT[m][c] = (unsigned char)ok_m;
            C26_TROOP_LUT[m][c] = (unsigned char)(in_terr && ok_m);

            float h2 = 0.5f * 2.0f - 0.01f;
            int b2_geom = in_terr && !(ey < h2 || ey > ARENA_H - h2 || ex < h2 || ex > ARENA_W - h2)
                && !(ey + h2 > RIVER_Y0 && ey - h2 < RIVER_Y1);
            C26_BLD2_LUT[m][c] = (unsigned char)(b2_geom && ok_b2);

            float h3 = 0.5f * 3.0f - 0.01f;
            int b3_geom = in_terr && !(ey < h3 || ey > ARENA_H - h3 || ex < h3 || ex > ARENA_W - h3)
                && !(ey + h3 > RIVER_Y0 && ey - h3 < RIVER_Y1);
            C26_BLD3_LUT[m][c] = (unsigned char)(b3_geom && ok_b3);
        }
    }

    for (int cid = 0; cid < NUM_CARDS; cid++) {
        const CardSpec* cs = &CARDS[cid];
        float dps = (cs->hit_speed > 0.01f) ? (cs->dmg / cs->hit_speed) : cs->dmg;
        // Id feature keeps the v4 normalisation (legacy cards unchanged, new ones > 1).
        C26_CARD_SEM[cid][0] = c26_obs((float)(cid + 1) / (float)LEGACY_NUM_CARDS);
        C26_CARD_SEM[cid][1] = c26_obs(cs->cost / 8.0f);
        C26_CARD_SEM[cid][2] = c26_obs(0.0f);
        C26_CARD_SEM[cid][3] = c26_obs(cs->hp / 5200.0f);
        C26_CARD_SEM[cid][4] = c26_obs(c26_clamp(dps / 600.0f, 0.0f, 2.5f));
        C26_CARD_SEM[cid][5] = c26_obs((cs->flags & F_BUILDING) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][6] = c26_obs((cs->flags & F_SPELL) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][7] = c26_obs((cs->flags & F_AIR) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][8] = c26_obs((cs->flags & F_ATK_AIR) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][9] = c26_obs((cs->flags & F_TGT_BLDG) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][10] = c26_obs((cs->splash_rad > 0.0f) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][11] = c26_obs((cs->flags & F_ANYWHERE) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][12] = c26_obs((cs->flags & F_STUN_KB) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][13] = c26_obs((cs->flags & (F_DEATH_FX | F_CHARGE | F_INFERNO | F_SPAWNER)) ? 1.0f : 0.0f);
        C26_CARD_SEM[cid][14] = c26_obs(c26_clamp((float)cs->count / 6.0f, 0.0f, 2.5f));
        C26_CARD_SEM[cid][15] = c26_obs(cs->range / 12.0f);
    }
    C26_TABLES_READY = 1;
}

static inline int ego_tower_mask(const Clash26* env, int owner) {
    const Side* me = &env->sides[owner];
    const Side* op = &env->sides[1 - owner];
    int ml = (owner == 0) ? TOWER_LEFT : TOWER_RIGHT;
    int mr = (owner == 0) ? TOWER_RIGHT : TOWER_LEFT;
    return (me->towers[ml].alive ? 1 : 0)
         | (me->towers[mr].alive ? 2 : 0)
         | (me->towers[TOWER_KING].alive ? 4 : 0)
         | (op->towers[ml].alive ? 8 : 0)
         | (op->towers[mr].alive ? 16 : 0)
         | (op->towers[TOWER_KING].alive ? 32 : 0);
}

// Autoregressive 1x1-tile action mask (MASK_SIZE = 5 + 576 = 581 bytes):
//   mask[0]       = 1 (WAIT is always legal)
//   mask[1 + s]   = 1 iff hand slot s is affordable AND has >= 1 legal 1x1 tile
//   mask[5 + c]   = 4-bit bitmask over hand slots s=0..3: bit (1<<s) is 1 iff slot s is legal at 1x1 tile c.
//                   Exact integer 0..15 in both uint8_t and bf16 (zero precision loss!).
static void compute_action_mask(const Clash26* env, int owner, unsigned char* mask) {
    if (!mask) {
        return;
    }
    if (!C26_TABLES_READY) {
        c26_init_tables();
    }
    memset(mask, 0, MASK_SIZE);
    mask[0] = 1;
    const Side* me = &env->sides[owner];
    int tmask = ego_tower_mask(env, owner);
    int pok = (((tmask & 8) == 0) ? 1 : 0) | (((tmask & 16) == 0) ? 2 : 0);

    // Lazily cached existing/own-pending building footprints (only if a building is affordable).
    float bl_ex[16], bl_ey[16], bl_fp[16];
    int n_bl = -1;
    unsigned char tmp[GRID_CELLS];

    mask[CARD_ACT_ABILITY] = (unsigned char)c26x_ability_ready(env, owner);
    for (int s = 0; s < HAND_N; s++) {
        int hcid = me->deck[s];
        if (me->elixir + 1e-4f < c26_card_cost(me, hcid) || c26_card_blocked(env, owner, hcid)) {
            continue;
        }
        int cid = c26_placement_card(me, hcid);
        const CardSpec* cs = &CARDS[cid];
        unsigned char bit = (unsigned char)(1u << s);
        const unsigned char* src = NULL;

        // 1. Deploy-anywhere spells (Fireball, Arrows, Zap, Rocket, Lightning, Poison, Barrel).
        if ((cs->flags & F_ANYWHERE) && (cs->flags & F_SPELL)) {
            mask[1 + s] = 1;
            unsigned char* tdst = mask + CARD_ACT_N;
            for (int c = 0; c < GRID_CELLS; c++) {
                tdst[c] |= bit;
            }
            continue;
        }
        // 2. Deploy-anywhere troop (Miner): single O(1) LUT!
        if (cs->flags & F_ANYWHERE) {
            src = C26_MINER_LUT[tmask];
        } else if (cid == CARD_LOG) {
            // 3. The Log: single O(1) LUT!
            src = C26_LOG_LUT[pok];
        } else if (!(cs->flags & F_BUILDING)) {
            // 4. Standard troops (non-building): single O(1) LUT!
            src = C26_TROOP_LUT[tmask];
        } else {
            // 5. Buildings: start from O(1) LUT, then clear tight bbox of active buildings!
            float my_fp = cs->footprint;
            memcpy(tmp, (my_fp < 2.5f) ? C26_BLD2_LUT[tmask] : C26_BLD3_LUT[tmask], GRID_CELLS);
            if (n_bl < 0) {
                n_bl = 0;
                for (int i = 0; i < env->units_hi && n_bl < 16; i++) {
                    const Unit* u = &env->units[i];
                    if (u->alive && (CARDS[u->card].flags & F_BUILDING)) {
                        world_to_ego(owner, u->x, u->y, &bl_ex[n_bl], &bl_ey[n_bl]);
                        bl_fp[n_bl] = CARDS[u->card].footprint;
                        n_bl++;
                    }
                }
                for (int i = 0; i < env->n_pending && n_bl < 16; i++) {
                    const PendingPlay* pp = &env->pending[i];
                    if (pp->owner == owner && (CARDS[pp->card].flags & F_BUILDING)) {
                        world_to_ego(owner, pp->wx, pp->wy, &bl_ex[n_bl], &bl_ey[n_bl]);
                        bl_fp[n_bl] = CARDS[pp->card].footprint;
                        n_bl++;
                    }
                }
            }
            for (int k = 0; k < n_bl; k++) {
                float rad = 0.5f * (my_fp + bl_fp[k]);
                int gx0 = (int)((bl_ex[k] - rad) * ((float)GRID_X / ARENA_W)) - 1;
                int gx1 = (int)((bl_ex[k] + rad) * ((float)GRID_X / ARENA_W)) + 1;
                int gy0 = (int)((bl_ey[k] - rad) * ((float)GRID_Y / ARENA_H)) - 1;
                int gy1 = (int)((bl_ey[k] + rad) * ((float)GRID_Y / ARENA_H)) + 1;
                if (gx0 < 0) gx0 = 0;
                if (gx1 >= GRID_X) gx1 = GRID_X - 1;
                if (gy0 < 0) gy0 = 0;
                if (gy1 >= GRID_Y) gy1 = GRID_Y - 1;
                for (int gy = gy0; gy <= gy1; gy++) {
                    float ey = ((float)gy + 0.5f) * (ARENA_H / (float)GRID_Y);
                    for (int gx = gx0; gx <= gx1; gx++) {
                        int idx = gy * GRID_X + gx;
                        if (!tmp[idx]) {
                            continue;
                        }
                        float ex = ((float)gx + 0.5f) * (ARENA_W / (float)GRID_X);
                        if (rect_overlaps(ex, ey, my_fp, bl_ex[k], bl_ey[k], bl_fp[k])) {
                            tmp[idx] = 0;
                        }
                    }
                }
            }
            src = tmp;
        }
        unsigned char* tdst = mask + CARD_ACT_N;
        int any = 0;
        for (int c = 0; c < GRID_CELLS; c++) {
            if (src[c]) {
                tdst[c] |= bit;
                any = 1;
            }
        }
        mask[1 + s] = (unsigned char)any;
    }
    if (env->mirror_x[owner]) {
        unsigned char* tdst = mask + CARD_ACT_N;
        for (int gy = 0; gy < GRID_Y; gy++) {
            unsigned char* row = tdst + gy * GRID_X;
            for (int gx = 0; gx < GRID_X / 2; gx++) {
                unsigned char tmp_b = row[gx];
                row[gx] = row[GRID_X - 1 - gx];
                row[GRID_X - 1 - gx] = tmp_b;
            }
        }
    }
}

static void add_fx(Clash26* env, float x, float y, float r, int kind) {
    if (!env->client) {
        return;
    }
    Client* cl = env->client;
    for (int i = 0; i < 16; i++) {
        if (cl->fx_t[i] <= 0.0f) {
            cl->fx_x[i] = x;
            cl->fx_y[i] = y;
            cl->fx_r[i] = r;
            cl->fx_t[i] = 0.45f;
            cl->fx_kind[i] = kind;
            return;
        }
    }
}

// Procedural decks (domain randomization over the 45 cards). A valid deck has 1 win
// condition, 1-2 spells, an anti-air unit, a mini-tank or building, a cheap cycle card, and
// fills the rest with non-spell cards (a second win condition only 25% of the time), so the
// policy has to read cards by their properties instead of memorising the 15 meta decks.
#define DECK_PROC NUM_DECKS   // deck_id of a procedural deck (obs deck feature = 1.0)
static const int C26_WINCONS[] = {CARD_HOG, CARD_XBOW, CARD_GBARREL, CARD_LAVA, CARD_BALLOON,
    CARD_GOLEM, CARD_BRAM, CARD_RG, CARD_GIANT, CARD_MINER, CARD_WBREAK,
    CARD_RAM_RIDER, CARD_ROYAL_HOGS, CARD_GOBLIN_GIANT, CARD_ELECTRO_GIANT, CARD_ELIXIR_GOLEM,
    CARD_SKELETON_BARREL, CARD_GRAVEYARD, CARD_GOBLIN_DRILL, CARD_MORTAR, CARD_THREE_MUSKETEERS,
    CARD_GIANT_SKELETON, CARD_GOBLIN_HUT, CARD_BARBARIAN_HUT};
static const int C26_TANKISH[] = {CARD_KNIGHT, CARD_VALK, CARD_IGOLEM, CARD_MPEKKA, CARD_DPRINCE,
    CARD_PRINCE, CARD_PEKKA, CARD_BARBS, CARD_CANNON, CARD_TESLA, CARD_INFERNO, CARD_TOMB,
    CARD_BTOWER, CARD_MEGA_KNIGHT, CARD_ELITE_BARBARIANS, CARD_LUMBERJACK, CARD_BANDIT,
    CARD_GOBLIN_CAGE, CARD_BOWLER, CARD_EXECUTIONER, CARD_ROYAL_GHOST, CARD_FISHERMAN,
    CARD_GOLDEN_KNIGHT, CARD_MONK, CARD_SKELETON_KING, CARD_MIGHTY_MINER, CARD_GUARDS,
    CARD_CANNON_CART, CARD_DART_GOBLIN, CARD_BATTLE_HEALER, CARD_FURNACE};
#define C26_N_WINCONS ((int)(sizeof(C26_WINCONS) / sizeof(int)))
#define C26_N_TANKISH ((int)(sizeof(C26_TANKISH) / sizeof(int)))

static int c26_is_wincon(int c) {
    for (int i = 0; i < C26_N_WINCONS; i++) {
        if (C26_WINCONS[i] == c) return 1;
    }
    return 0;
}

static int c26_in_deck(const int8_t* deck, int n, int c) {
    for (int i = 0; i < n; i++) {
        if (deck[i] == c) return 1;
    }
    return 0;
}

// Pick a card with pred() true that is not in deck[0..n); -1 if none.
static int c26_pick(Clash26* env, const int8_t* deck, int n, int kind) {
    int cand[NUM_CARDS];
    int nc = 0;
    int has_champ = 0;
    for (int i = 0; i < n; i++) {
        has_champ |= CARD_EXT[deck[i]].champion;
    }
    for (int c = 0; c < NUM_CARDS; c++) {
        if (c26_in_deck(deck, n, c)) continue;
        if (has_champ && CARD_EXT[c].champion) continue;   // one champion per deck
        uint32_t f = CARDS[c].flags;
        int spell = (f & F_SPELL) && !c26_is_wincon(c);
        int ok = 0;
        if (kind == 0) ok = c26_is_wincon(c);
        else if (kind == 1) ok = spell;
        else if (kind == 2) ok = !spell && !c26_is_wincon(c) && (f & F_ATK_AIR);
        else if (kind == 3) {
            for (int i = 0; i < C26_N_TANKISH; i++) ok |= (C26_TANKISH[i] == c);
        } else if (kind == 4) ok = !spell && !c26_is_wincon(c) && CARDS[c].cost <= 2.0f;
        else ok = !spell;   // filler: any non-spell card
        if (ok) cand[nc++] = c;
    }
    return nc ? cand[rand_r(&env->rng) % (unsigned int)nc] : -1;
}

static void gen_proc_deck(Clash26* env, int8_t* deck) {
    int n = 0;
    int kinds[6] = {0, 1, 2, 3, 4, -1};
    for (int k = 0; k < 5; k++) {
        int c = c26_pick(env, deck, n, kinds[k]);
        if (c >= 0) deck[n++] = (int8_t)c;
    }
    if (rand_r(&env->rng) & 1u) {       // second spell half the time
        int c = c26_pick(env, deck, n, 1);
        if (c >= 0) deck[n++] = (int8_t)c;
    }
    int wins = 1;
    while (n < DECK_N) {
        int c = c26_pick(env, deck, n, 5);
        if (c < 0) break;
        if (c26_is_wincon(c)) {
            // a second win condition 25% of the time, never a third
            if (wins >= 2 || (rand_r(&env->rng) % 4u) != 0u) continue;
            wins++;
        }
        deck[n++] = (int8_t)c;
    }
}

// Cards that punish a Giant beatdown push: tank killers, swarms, buildings that pull or
// melt the Giant, and splash / air answers to its support (opp_mix "counter" decks).
static const int C26_GIANT_COUNTERS[] = {CARD_INFERNO, CARD_INFERNO_DRAGON, CARD_MPEKKA, CARD_PEKKA,
    CARD_BARBS, CARD_ELITE_BARBARIANS, CARD_SKARMY, CARD_GGANG, CARD_GUARDS, CARD_GOBLINS,
    CARD_CANNON, CARD_TESLA, CARD_BTOWER, CARD_TOMB, CARD_GOBLIN_CAGE, CARD_MEGA_KNIGHT,
    CARD_MINION_HORDE, CARD_HUNTER, CARD_FISHERMAN, CARD_BANDIT, CARD_LUMBERJACK,
    CARD_MIGHTY_MINER, CARD_PRINCE, CARD_DPRINCE, CARD_KNIGHT, CARD_VALK, CARD_EXECUTIONER,
    CARD_BOWLER, CARD_WIZARD, CARD_BABYDRAG, CARD_ELECTRO_WIZARD, CARD_TORNADO, CARD_ARROWS,
    CARD_FIREBALL, CARD_POISON};
#define C26_N_GIANT_COUNTERS ((int)(sizeof(C26_GIANT_COUNTERS) / sizeof(int)))
#define DECK_COUNTER (NUM_DECKS + 1)   // procedural deck seeded with Giant counters

// A procedural deck where 2-3 slots that are not its win condition hold Giant counters.
static void gen_counter_deck(Clash26* env, int8_t* deck) {
    gen_proc_deck(env, deck);
    int want = 2 + (int)(rand_r(&env->rng) % 2u);
    for (int tries = 0; want > 0 && tries < 40; tries++) {
        int c = C26_GIANT_COUNTERS[rand_r(&env->rng) % (unsigned)C26_N_GIANT_COUNTERS];
        if (c26_in_deck(deck, DECK_N, c)) {
            continue;
        }
        if (CARD_EXT[c].champion) {
            int champs = 0;
            for (int i = 0; i < DECK_N; i++) {
                champs += CARD_EXT[deck[i]].champion;
            }
            if (champs) {
                continue;
            }
        }
        // Replace a slot that is neither the first win condition nor the only spell.
        int spells = 0;
        for (int i = 0; i < DECK_N; i++) {
            spells += (CARDS[deck[i]].flags & F_SPELL) != 0;
        }
        int slot = 1 + (int)(rand_r(&env->rng) % (unsigned)(DECK_N - 1));
        if ((CARDS[deck[slot]].flags & F_SPELL) && spells <= 1 && !(CARDS[c].flags & F_SPELL)) {
            continue;
        }
        if (c26_is_wincon(deck[slot]) && slot == 0) {
            continue;
        }
        deck[slot] = (int8_t)c;
        want--;
    }
}

static void init_side_level(Clash26* env, int owner, int deck_id, int lmode) {
    Side* s = &env->sides[owner];
    memset(s, 0, sizeof(*s));
    s->deck_id = deck_id;
    s->elixir = STARTING_ELIXIR;
    s->belief_elixir_lo = STARTING_ELIXIR;
    s->belief_elixir_hi = STARTING_ELIXIR;
    if (deck_id == DECK_PROC) {
        gen_proc_deck(env, s->deck);
    } else if (deck_id == DECK_COUNTER) {
        gen_counter_deck(env, s->deck);
        s->deck_id = DECK_PROC;          // the policy sees an unknown (procedural) deck
    } else {
        for (int i = 0; i < DECK_N; i++) {
            s->deck[i] = (int8_t)META_DECKS[deck_id][i];
        }
    }
    // Fisher-Yates shuffle of starting 8-card cycle.
    for (int i = DECK_N - 1; i > 0; i--) {
        int j = (int)(rand_r(&env->rng) % (unsigned int)(i + 1));
        int8_t tmp = s->deck[i];
        s->deck[i] = s->deck[j];
        s->deck[j] = tmp;
    }

    // Configure authentic Clash Royale card & tower levels (default 11 = Tournament Standard).
    int tlvl = 11;
    if (lmode == -1) {
        // Custom user profile (2026-12-01): Giant 7, Musk 5, Skel 5, Arrows 6, Archers 4,
        // Valk 5, Minions 5, Fireball 4 (Tower 4).
        tlvl = 4;
        for (int c = 0; c < NUM_UNIT_TYPES; c++) {
            s->card_scale[c] = CARD_LVL_SCALE[4];
        }
        s->card_scale[CARD_GIANT]    = CARD_LVL_SCALE[7];
        s->card_scale[CARD_MUSK]     = CARD_LVL_SCALE[5];
        s->card_scale[CARD_SKEL]     = CARD_LVL_SCALE[5];
        s->card_scale[CARD_ARROWS]   = CARD_LVL_SCALE[6];
        s->card_scale[CARD_ARCHERS]  = CARD_LVL_SCALE[4];
        s->card_scale[CARD_VALK]     = CARD_LVL_SCALE[5];
        s->card_scale[CARD_MINIONS]  = CARD_LVL_SCALE[5];
        s->card_scale[CARD_FIREBALL] = CARD_LVL_SCALE[4];
    } else if (lmode == -4) {
        // Domain-randomized levels around the user's: tower Lv 3..6, each card Lv 2..7.
        tlvl = 3 + (int)(rand_r(&env->rng) % 4u);
        for (int c = 0; c < NUM_CARDS; c++) {
            int clvl = 2 + (int)(rand_r(&env->rng) % 6u);
            s->card_scale[c] = CARD_LVL_SCALE[clvl];
        }
        s->card_scale[TOK_GOLEMITE] = s->card_scale[CARD_GOLEM];
        s->card_scale[TOK_LAVAPUP]  = s->card_scale[CARD_LAVA];
        s->card_scale[TOK_BARB]     = s->card_scale[CARD_BRAM];
        s->card_scale[TOK_GOBLIN]   = s->card_scale[CARD_GBARREL];
        s->card_scale[TOK_SPEARGOB] = s->card_scale[CARD_GGANG];
    } else if (lmode == -2) {
        // Randomized overleveled ladder opponent: Tower Lv 4..7, each card Lv 4..8!
        tlvl = 4 + (int)(rand_r(&env->rng) % 4u);
        for (int c = 0; c < NUM_CARDS; c++) {
            int clvl = 4 + (int)(rand_r(&env->rng) % 5u);
            s->card_scale[c] = CARD_LVL_SCALE[clvl];
        }
        s->card_scale[TOK_GOLEMITE] = s->card_scale[CARD_GOLEM];
        s->card_scale[TOK_LAVAPUP]  = s->card_scale[CARD_LAVA];
        s->card_scale[TOK_BARB]     = s->card_scale[CARD_BRAM];
        s->card_scale[TOK_GOBLIN]   = s->card_scale[CARD_GBARREL];
        s->card_scale[TOK_SPEARGOB] = s->card_scale[CARD_GGANG];
    } else {
        tlvl = (lmode >= 1 && lmode <= 15) ? lmode : 11;
        float sc = CARD_LVL_SCALE[tlvl];
        for (int c = 0; c < NUM_UNIT_TYPES; c++) {
            s->card_scale[c] = sc;
        }
    }
    s->tower_level = tlvl;
    // Units of generated tokens take their spawner's level at spawn; this is only a fallback.
    for (int c = NUM_CARDS; c < NUM_UNIT_TYPES; c++) {
        if (s->card_scale[c] <= 0.0f) {
            s->card_scale[c] = CARD_LVL_SCALE[tlvl];
        }
    }
    s->last_card = -1;
    s->last_scale = 1.0f;
    s->champ_unit = -1;
    s->abilities_used = 0;

    float php = TOWER_PRINCESS_HP[tlvl];
    float pdmg = TOWER_PRINCESS_DMG[tlvl];
    float khp = TOWER_KING_HP[tlvl];
    float kdmg = TOWER_KING_DMG[tlvl];

    float py = (owner == 0) ? 6.5f : (ARENA_H - 6.5f);
    float ky = (owner == 0) ? 3.0f : (ARENA_H - 3.0f);
    s->towers[TOWER_LEFT] = (Tower){
        .x = 3.5f, .y = py, .hp = php, .max_hp = php,
        .cd = PRINCESS_FIRST_HIT, .range = PRINCESS_RANGE, .radius = PRINCESS_RAD,
        .footprint = 3.0f, .dmg = pdmg, .hit_speed = PRINCESS_CD,
        .first_hit = PRINCESS_FIRST_HIT, .proj_speed = PRINCESS_PROJ_SPEED,
        .freeze_timer = 0.0f, .slow_timer = 0.0f, .target_unit = -1,
        .alive = 1, .active = 1,
    };
    s->towers[TOWER_RIGHT] = (Tower){
        .x = 14.5f, .y = py, .hp = php, .max_hp = php,
        .cd = PRINCESS_FIRST_HIT, .range = PRINCESS_RANGE, .radius = PRINCESS_RAD,
        .footprint = 3.0f, .dmg = pdmg, .hit_speed = PRINCESS_CD,
        .first_hit = PRINCESS_FIRST_HIT, .proj_speed = PRINCESS_PROJ_SPEED,
        .freeze_timer = 0.0f, .slow_timer = 0.0f, .target_unit = -1,
        .alive = 1, .active = 1,
    };
    s->towers[TOWER_KING] = (Tower){
        .x = 9.0f, .y = ky, .hp = khp, .max_hp = khp,
        .cd = KING_FIRST_HIT, .range = KING_RANGE, .radius = KING_RAD,
        .footprint = 4.0f, .dmg = kdmg, .hit_speed = KING_CD,
        .first_hit = KING_FIRST_HIT, .proj_speed = KING_PROJ_SPEED,
        .freeze_timer = 0.0f, .slow_timer = 0.0f, .target_unit = -1,
        .alive = 1, .active = 0,
    };
}

static inline void init_side(Clash26* env, int owner, int deck_id) {
    int lmode = (owner == 0) ? env->p0_level : env->p1_level;
    init_side_level(env, owner, deck_id, lmode);
}

static inline void add_owner_penalty(int owner, float delta,
        float* penalty_p0, float* penalty_p1) {
    if (owner == 0) {
        *penalty_p0 += delta;
    } else {
        *penalty_p1 += delta;
    }
}

static inline float side_resource_equity(const Clash26* env, int owner) {
    const Side* s = &env->sides[owner];
    float eq = s->elixir;
    for (int i = 0; i < env->units_hi; i++) {
        const Unit* u = &env->units[i];
        if (!u->alive || u->owner != owner || u->eq_value <= 0.0f) {
            continue;
        }
        float denom = u->max_hp + u->max_shield;
        if (denom > 1e-3f) {
            float frac = c26_clamp((u->hp + u->shield) / denom, 0.0f, 1.0f);
            eq += u->eq_value * frac;
        }
    }
    for (int i = 0; i < env->n_pending; i++) {
        const PendingPlay* pp = &env->pending[i];
        if (pp->owner != owner) {
            continue;
        }
        if (!(CARDS[pp->card].flags & F_SPELL) || pp->card == CARD_GBARREL) {
            eq += CARDS[pp->card].cost;
        }
    }
    for (int i = 0; i < env->n_projs; i++) {
        const Projectile* pr = &env->projs[i];
        if (pr->owner == owner && pr->kind == 4) {
            eq += CARDS[CARD_GBARREL].cost;
        }
    }
    return eq;
}

// --- Elixir trade reward (trade_value_scale) ---
// Potential = side 0's elixir equity minus side 1's: elixir in the bank, pending troop plays,
// and each unit's eq_value x its HP fraction. Playing a troop moves elixir to the board (no
// change); a spell costs its elixir until its damage takes equity off the other side. So a
// cheap defence that kills an expensive push, or leaves its defenders alive for a
// counterpush, is rewarded when it happens, tanks and building-targeters included. It is
// potential-based (back to 0 at the end of the match), so it does not change which policy
// wins, only how fast the trade is credited. Towers are not in it (state_potential has them).
// Potential-based shaping leaves the optimal policy unchanged only when it is
// gamma * phi(s') - phi(s) with the learner's own gamma (Ng et al. 1999). An undiscounted
// phi(s') - phi(s) under a discounted learner adds (1 - gamma) * phi(s') every step, a small
// bonus for sitting on an elixir lead instead of cashing it in on a tower. pbrs_gamma comes
// from [env] pbrs_gamma (= [train] gamma); unset (0) keeps the old PBRS_GAMMA.
static inline float c26_pbrs_gamma(const Clash26* env) {
    return env->pbrs_gamma > 0.0f ? env->pbrs_gamma : PBRS_GAMMA;
}

static inline float c26_trade_potential(const Clash26* env) {
    if (env->trade_value_scale <= 0.0f) {
        return 0.0f;
    }
    return side_resource_equity(env, 0) - side_resource_equity(env, 1);
}

static float state_potential(const Clash26* env, int owner) {
    int opp = 1 - owner;
    float v = (float)(env->sides[owner].crowns - env->sides[opp].crowns);
    for (int t = 0; t < 3; t++) {
        float w = (t == TOWER_KING) ? 3.0f : 1.0f;
        const Tower* my_tw = &env->sides[owner].towers[t];
        const Tower* op_tw = &env->sides[opp].towers[t];
        float my_loss = 1.0f - my_tw->hp / my_tw->max_hp;
        float op_loss = 1.0f - op_tw->hp / op_tw->max_hp;
        v += w * (op_loss - my_loss);
    }
    return v;
}

static int spawn_unit_sc(Clash26* env, int owner, int card, float wx, float wy, float eq_val,
        float sc) {
    for (int i = 0; i < MAX_UNITS; i++) {
        if (!env->units[i].alive) {
            const CardSpec* cs = &CARDS[card];
            float sp_t = (card == CARD_WITCH) ? WITCH_FIRST_SPAWN
                : ((cs->flags & F_SPAWNER) ? cs->first_hit : 0.0f);
            env->units[i] = (Unit){
                .x = c26_clamp(wx, cs->radius, ARENA_W - cs->radius),
                .y = c26_clamp(wy, cs->radius, ARENA_H - cs->radius),
                .vx = 0.0f,
                .vy = 0.0f,
                .hp = cs->hp * sc,
                .max_hp = cs->hp * sc,
                .shield = cs->shield * sc,
                .max_shield = cs->shield * sc,
                .deploy_timer = cs->deploy_time,
                .attack_cd = cs->first_hit,
                .life_timer = cs->lifetime,
                .freeze_timer = 0.0f,
                .slow_timer = 0.0f,
                .charge_dist = 0.0f,
                .ramp_time = 0.0f,
                .spawn_timer = sp_t,
                .eq_value = eq_val,
                .hit_log_id = 0,
                .alive = 1,
                .owner = (int8_t)owner,
                .card = (int16_t)card,
                .hidden = 0,
                .target_kind = 0,
                .target_idx = -1,
            };
            if (i + 1 > env->units_hi) {
                env->units_hi = i + 1;
            }
            c26x_on_spawn(env, i, sc);
            return i;
        }
    }
    return -1;
}

static void spawn_unit_val(Clash26* env, int owner, int card, float wx, float wy, float eq_val) {
    spawn_unit_sc(env, owner, card, wx, wy, eq_val, env->sides[owner].card_scale[card]);
}

static inline void spawn_unit(Clash26* env, int owner, int card, float wx, float wy) {
    spawn_unit_val(env, owner, card, wx, wy, 0.0f);
}

static void spawn_projectile(Clash26* env, int owner, int kind, int src_card,
        float sx, float sy, float tx, float ty, float speed,
        float dmg, float tdmg, float rad, float pushback, int hits_air, int target_unit) {
    if (env->n_projs >= MAX_PROJS) {
        return;
    }
    env->projs[env->n_projs++] = (Projectile){
        .x = sx, .y = sy,
        .tx = tx, .ty = ty,
        .speed = speed,
        .dmg = dmg,
        .tower_dmg = tdmg,
        .radius = rad,
        .pushback = pushback,
        .alive = 1,
        .owner = (int8_t)owner,
        .kind = (int8_t)kind,
        .src_card = (int16_t)src_card,
        .hits_air = (int8_t)hits_air,
        .target_unit = (int16_t)target_unit,
        .spec = -1,
        .src_unit = (int16_t)env->cur_src,
    };
}

static void spawn_log_wave(Clash26* env, int owner, float wx, float wy) {
    if (env->n_logs >= MAX_LOGS) {
        return;
    }
    env->logs[env->n_logs++] = (LogWave){
        .x = c26_clamp(wx, 1.5f, ARENA_W - 1.5f),
        .y = wy,
        .dir = (owner == 0) ? 1.0f : -1.0f,
        .dist_left = CARDS[CARD_LOG].range,
        .id = (uint16_t)(++env->next_log_id),
        .alive = 1,
        .owner = (int8_t)owner,
        .hit_tower_mask = 0,
        .hit_any = 0,
    };
}

static void spawn_zone(Clash26* env, int owner, int kind, float wx, float wy,
        float rad, float dmg, float tdmg, float dur) {
    if (env->n_zones >= MAX_ZONES) {
        return;
    }
    env->zones[env->n_zones++] = (AreaZone){
        .x = wx,
        .y = wy,
        .radius = rad,
        .dmg = dmg,
        .tower_dmg = tdmg,
        .timer = dur,
        .tick_cd = (kind == 0) ? 0.0f : dur,
        .active = 1,
        .owner = (int8_t)owner,
        .kind = (int8_t)kind,
        .hit_any = 0,
        .spec = -1,
        .follow = -1,
        .src_card = (int16_t)((kind == 0) ? CARD_POISON : -1),
    };
}

// --- Spell value reward (spell_value_scale) ---
// While a damage spell resolves, damage_unit / damage_tower add what it took from the enemy
// to *env->spell_acc, in elixir: the elixir equity of the units hit (eq_value x fraction of
// their HP + shield) plus tower damage at C26_TOWER_VALUE elixir per full tower. When the
// spell is done, its caster gets scale x (value - cost) and the opponent the opposite, so a
// Fireball through three troops and a tower is worth a lot, and a lone Arrows on one
// Skeleton is not.
#define C26_TOWER_VALUE 12.0f

static inline int c26_spell_valued(int cid) {
    return cid == CARD_FIREBALL || cid == CARD_ARROWS || cid == CARD_ROCKET || cid == CARD_ZAP
        || cid == CARD_LIGHTNING || cid == CARD_LOG || cid == CARD_POISON
        || cid == CARD_EARTHQUAKE || cid == CARD_GIANT_SNOWBALL || cid == CARD_BARBARIAN_BARREL;
}

static inline void c26_spell_begin(Clash26* env, int owner, float* acc) {
    env->spell_owner = owner;
    env->spell_acc = acc;
}

static inline void c26_spell_end(Clash26* env) {
    env->spell_acc = NULL;
}

static inline float c26_spell_whiff_pen(const Clash26* env) {
    return (env->spell_whiff_penalty > 0.0f) ? env->spell_whiff_penalty : SPELL_WHIFF_PENALTY;
}

static void c26_spell_settle(Clash26* env, int owner, int cid, float value,
        float* penalty_p0, float* penalty_p1) {
    if (cid < 0 || cid >= NUM_CARDS || !c26_spell_valued(cid)) {
        return;
    }
    if (owner == 0) {
        env->s0_spell_casts += 1;
        if (value <= 1e-5f) {
            env->s0_spell_whiffs += 1;
        }
        env->s0_spell_net += (value - CARDS[cid].cost);
    }
    if (env->spell_value_scale <= 0.0f) {
        return;
    }
    float bonus = env->spell_value_scale * (value - CARDS[cid].cost);
    if (owner == 0) {
        *penalty_p0 += bonus;
        *penalty_p1 -= bonus;
    } else {
        *penalty_p1 += bonus;
        *penalty_p0 -= bonus;
    }
}

static void damage_tower(Clash26* env, int attacker, int victim, int ti,
        float dmg, int from_direct_spell, float* penalty_p0, float* penalty_p1) {
    Tower* tw = &env->sides[victim].towers[ti];
    if (!tw->alive || dmg <= 0.0f) {
        return;
    }
    int sleeping_king = (ti == TOWER_KING && !tw->active
        && env->sides[victim].towers[TOWER_LEFT].alive
        && env->sides[victim].towers[TOWER_RIGHT].alive);
    float dealt = dmg < tw->hp ? dmg : tw->hp;
    tw->hp -= dealt;
    env->sides[attacker].damage_dealt += dealt;
    if (env->spell_acc && attacker == env->spell_owner && tw->max_hp > 0.0f) {
        *env->spell_acc += C26_TOWER_VALUE * dealt / tw->max_hp;
    }
    if (ti == TOWER_KING) {
        tw->active = 1;
        if (sleeping_king && from_direct_spell && tw->hp > 0.0f
                && !env->sides[attacker].king_spell_penalized) {
            env->sides[attacker].king_spell_penalized = 1;
            if (attacker == 0) {
                *penalty_p0 -= SPELL_KING_PENALTY;
            } else {
                *penalty_p1 -= SPELL_KING_PENALTY;
            }
        }
    }
    if (tw->hp <= 0.0f) {
        tw->hp = 0.0f;
        tw->alive = 0;
        env->sides[victim].towers[TOWER_KING].active = 1;
        if (ti == TOWER_KING) {
            env->sides[attacker].crowns = 3;
        } else {
            env->sides[attacker].crowns += 1;
        }
    }
}

static void interrupt_unit(Unit* u) {
    u->target_kind = 0;
    u->target_idx = -1;
    u->charge_dist = 0.0f;
    u->ramp_time = 0.0f;
    if (u->attack_cd < CARDS[u->card].first_hit) {
        u->attack_cd = CARDS[u->card].first_hit;
    }
}

static void apply_knockback(Unit* u, float fx, float fy, float dist) {
    if (CARDS[u->card].flags & F_BUILDING) {
        return;
    }
    float dx = u->x - fx;
    float dy = u->y - fy;
    float d = sqrtf(dx * dx + dy * dy);
    if (d < 1e-4f) {
        dx = 0.0f;
        dy = (u->owner == 0) ? -1.0f : 1.0f;
        d = 1.0f;
    }
    u->x = c26_clamp(u->x + (dx / d) * dist, 0.5f, ARENA_W - 0.5f);
    u->y = c26_clamp(u->y + (dy / d) * dist, 0.5f, ARENA_H - 0.5f);
    interrupt_unit(u);
}

static void damage_unit(Clash26* env, int attacker, int ui, float dmg,
        float* penalty_p0, float* penalty_p1) {
    Unit* u = &env->units[ui];
    if (!u->alive || u->hidden || dmg <= 0.0f) {
        return;
    }
    if (dmg < C26_KILL_DMG_CORE) {
        // Untouchable: riders, fused bombs, dashing Bandit; Monk's ability / buffs reduce.
        if (u->parent >= 0 || u->fuse > 0.0f || u->immune_t > 0.0f) {
            return;
        }
        if (u->abil_t > 0.0f || u->buff_id[0] >= 0 || u->buff_id[1] >= 0 || u->buff_id[2] >= 0) {
            dmg *= c26x_dmg_taken_mul(u);
        }
    }
    if (env->spell_acc && attacker == env->spell_owner && u->owner != attacker
            && u->eq_value > 0.0f) {
        float denom_s = u->max_hp + u->max_shield;
        if (denom_s > 1e-3f) {
            float rem_s = u->hp + u->shield;
            *env->spell_acc += ((dmg < rem_s) ? dmg : rem_s) / denom_s * u->eq_value;
        }
    }
    // Zero-sum combat-trade shaping on non-tank, non-building combat troops (tanks exempt!).
    if (u->eq_value > 0.0f && attacker != u->owner
            && !(CARDS[u->card].flags & (F_TGT_BLDG | F_BUILDING))) {
        float denom = u->max_hp + u->max_shield;
        if (denom > 1e-3f) {
            float rem = u->hp + u->shield;
            float dealt = (dmg < rem) ? dmg : rem;
            float trade = (dealt / denom) * u->eq_value;
            env->sides[attacker].combat_trade += trade;
            env->sides[u->owner].combat_trade -= trade;
        }
    }
    // Native Shield mechanic (Dark Prince): absorbs overflow of breaking hit!
    if (u->shield > 0.0f) {
        u->shield -= dmg;
        if (u->shield < 0.0f) {
            u->shield = 0.0f;
        }
        return;
    }
    u->hp -= dmg;
    if (u->hp > 0.0f) {
        return;
    }
    u->hp = 0.0f;
    u->alive = 0;

    int dead_owner = u->owner;
    int enemy = 1 - dead_owner;
    int cid = u->card;
    float ux = u->x;
    float uy = u->y;
    float uscale = u->scale;
    const CardSpec* cs = &CARDS[cid];
    // Generated death effects first: the spawns below may reuse this unit's slot.
    c26x_on_death(env, ui, penalty_p0, penalty_p1);

    // Death AoE damage (Ice Golem Frost Nova, Golem/Golemite Death Nova).
    float dsc = env->sides[dead_owner].card_scale[cid];
    if (cid == CARD_IGOLEM || cid == CARD_GOLEM || cid == TOK_GOLEMITE) {
        add_fx(env, ux, uy, cs->death_rad, (cid == CARD_IGOLEM) ? 2 : 1);
        float ddmg = cs->death_dmg * dsc;
        for (int j = 0; j < env->units_hi; j++) {
            Unit* e = &env->units[j];
            if (!e->alive || e->hidden || e->owner != enemy) {
                continue;
            }
            float rr = cs->death_rad + CARDS[e->card].radius;
            if (c26_dist2(ux, uy, e->x, e->y) <= rr * rr) {
                if (cid == CARD_IGOLEM) {
                    e->slow_timer = fmaxf(e->slow_timer, IGOLEM_SLOW_DUR);
                } else if (cid == CARD_GOLEM && !(CARDS[e->card].flags & F_BUILDING)
                        && CARDS[e->card].mass <= 5.0f) {
                    apply_knockback(e, ux, uy, 0.8f);
                }
                damage_unit(env, dead_owner, j, ddmg, penalty_p0, penalty_p1);
            }
        }
        for (int t = 0; t < 3; t++) {
            Tower* tw = &env->sides[enemy].towers[t];
            if (!tw->alive) {
                continue;
            }
            float rr = cs->death_rad + tw->radius;
            if (c26_dist2(ux, uy, tw->x, tw->y) <= rr * rr) {
                if (cid == CARD_IGOLEM) {
                    tw->slow_timer = fmaxf(tw->slow_timer, IGOLEM_SLOW_DUR);
                }
                damage_tower(env, dead_owner, enemy, t, ddmg, 0, penalty_p0, penalty_p1);
            }
        }
    }

    // Delayed Death Bombs (Balloon & Bomb Tower: 3.0s fuse, 3.0-tile AoE!).
    if (cid == CARD_BALLOON || cid == CARD_BTOWER) {
        float bdmg = cs->death_dmg * dsc;
        spawn_zone(env, dead_owner, 1, ux, uy, cs->death_rad,
            bdmg, bdmg, BOMB_FUSE_SEC);
    }

    // Death Spawns (Golem->2 Golemites, Lava Hound->6 Pups, Battle Ram->2 Barbs, Tombstone->4 Skels).
    if (cs->death_spawn_type >= 0 && cs->death_spawn_cnt > 0) {
        int cnt = cs->death_spawn_cnt;
        int gen = c26x_gen(cid);
        float spr = (cnt <= 2) ? 0.7f : 1.0f;
        if (gen && UNIT_EXT[cid].death_spawn_rad > 0.0f) {
            spr = UNIT_EXT[cid].death_spawn_rad;
        }
        for (int k = 0; k < cnt; k++) {
            float ang = (6.2831853f * (float)k) / (float)cnt;
            float sc = gen ? uscale : env->sides[dead_owner].card_scale[cs->death_spawn_type];
            spawn_unit_sc(env, dead_owner, cs->death_spawn_type,
                ux + ((cnt > 1) ? cosf(ang) * spr : 0.0f), uy + ((cnt > 1) ? sinf(ang) * spr : 0.0f),
                0.0f, sc);
        }
    }
    (void)attacker;
}

static void cast_zap(Clash26* env, int owner, float wx, float wy,
        float* penalty_p0, float* penalty_p1) {
    int enemy = 1 - owner;
    float rad = CARDS[CARD_ZAP].splash_rad;
    float dmg = CARDS[CARD_ZAP].dmg * env->sides[owner].card_scale[CARD_ZAP];
    float tdmg = dmg * CARDS[CARD_ZAP].tower_dmg_mul;
    add_fx(env, wx, wy, rad, 4);
    int hits = 0;
    for (int j = 0; j < env->units_hi; j++) {
        Unit* e = &env->units[j];
        if (!e->alive || e->hidden || e->owner != enemy) {
            continue;
        }
        float rr = rad + CARDS[e->card].radius;
        if (c26_dist2(wx, wy, e->x, e->y) <= rr * rr) {
            e->freeze_timer = fmaxf(e->freeze_timer, ZAP_STUN_DUR);
            interrupt_unit(e);
            damage_unit(env, owner, j, dmg, penalty_p0, penalty_p1);
            hits++;
        }
    }
    for (int t = 0; t < 3; t++) {
        Tower* tw = &env->sides[enemy].towers[t];
        if (!tw->alive) {
            continue;
        }
        float rr = rad + tw->radius;
        if (c26_dist2(wx, wy, tw->x, tw->y) <= rr * rr) {
            tw->freeze_timer = fmaxf(tw->freeze_timer, ZAP_STUN_DUR);
            tw->target_unit = -1;
            damage_tower(env, owner, enemy, t, tdmg, 1, penalty_p0, penalty_p1);
            hits++;
        }
    }
    if (hits == 0) {
        add_owner_penalty(owner, -c26_spell_whiff_pen(env), penalty_p0, penalty_p1);
    }
}

static void cast_lightning(Clash26* env, int owner, float wx, float wy,
        float* penalty_p0, float* penalty_p1) {
    int enemy = 1 - owner;
    float rad = CARDS[CARD_LIGHTNING].splash_rad;
    float dmg = CARDS[CARD_LIGHTNING].dmg * env->sides[owner].card_scale[CARD_LIGHTNING];
    float tdmg = dmg * CARDS[CARD_LIGHTNING].tower_dmg_mul;
    add_fx(env, wx, wy, rad, 4);
    int hit_u[MAX_UNITS] = {0};
    int hit_t[3] = {0};
    int hits = 0;
    // Strikes up to 3 distinct highest-HP enemy targets in 3.5-tile radius!
    for (int strike = 0; strike < 3; strike++) {
        float best_hp = -1.0f;
        int best_u = -1;
        int best_t = -1;
        for (int j = 0; j < env->units_hi; j++) {
            const Unit* e = &env->units[j];
            if (!e->alive || e->hidden || e->owner != enemy || hit_u[j]) {
                continue;
            }
            float rr = rad + CARDS[e->card].radius;
            if (c26_dist2(wx, wy, e->x, e->y) <= rr * rr) {
                float ehp = e->hp + e->shield;
                if (ehp > best_hp) {
                    best_hp = ehp;
                    best_u = j;
                    best_t = -1;
                }
            }
        }
        for (int t = 0; t < 3; t++) {
            const Tower* tw = &env->sides[enemy].towers[t];
            if (!tw->alive || hit_t[t]) {
                continue;
            }
            float rr = rad + tw->radius;
            if (c26_dist2(wx, wy, tw->x, tw->y) <= rr * rr && tw->hp > best_hp) {
                best_hp = tw->hp;
                best_u = -1;
                best_t = t;
            }
        }
        if (best_u >= 0) {
            hit_u[best_u] = 1;
            env->units[best_u].freeze_timer = fmaxf(env->units[best_u].freeze_timer, ZAP_STUN_DUR);
            interrupt_unit(&env->units[best_u]);
            damage_unit(env, owner, best_u, dmg, penalty_p0, penalty_p1);
            hits++;
        } else if (best_t >= 0) {
            hit_t[best_t] = 1;
            env->sides[enemy].towers[best_t].freeze_timer = fmaxf(
                env->sides[enemy].towers[best_t].freeze_timer, ZAP_STUN_DUR);
            env->sides[enemy].towers[best_t].target_unit = -1;
            damage_tower(env, owner, enemy, best_t, tdmg, 1, penalty_p0, penalty_p1);
            hits++;
        } else {
            break;
        }
    }
    if (hits == 0) {
        add_owner_penalty(owner, -c26_spell_whiff_pen(env), penalty_p0, penalty_p1);
    }
}

static void execute_card_legacy(Clash26* env, int owner, int cid, float wx, float wy,
        float* penalty_p0, float* penalty_p1);

// A played card resolves after the deploy delay. `shown` is what the opponent sees (Mirror),
// `cost` the elixir paid, `scale` the level multiplier (Mirror plays one level up).
static void execute_card_spawn_ex(Clash26* env, int owner, int cid, float wx, float wy,
        float scale, int shown, float cost, float* penalty_p0, float* penalty_p1) {
    // Public event: update opponent's FAIR elixir & cycle tracker.
    Side* opp = &env->sides[1 - owner];
    opp->belief_elixir_lo = fmaxf(0.0f, opp->belief_elixir_lo - cost);
    opp->belief_elixir_hi = fmaxf(0.0f, opp->belief_elixir_hi - cost);
    for (int c = 0; c < NUM_CARDS; c++) {
        if (opp->opp_cycle_dist[c] > 0) {
            opp->opp_cycle_dist[c] -= 1;
        }
    }
    if (!opp->opp_revealed[shown]) {
        opp->opp_revealed[shown] = 1;
        opp->opp_rev_cnt++;
    }
    opp->opp_cycle_dist[shown] = 4;
    if (c26x_execute_card(env, owner, cid, wx, wy, scale, penalty_p0, penalty_p1)) {
        return;
    }
    // Hand-tuned cards read their level from the side table: Mirror bumps it for this play.
    float* lvl = &env->sides[owner].card_scale[cid];
    float saved = *lvl;
    *lvl = scale;
    execute_card_legacy(env, owner, cid, wx, wy, penalty_p0, penalty_p1);
    *lvl = saved;
}

// Resolve a card at its owner's level (tests and scripted setups).
static inline void execute_card_spawn(Clash26* env, int owner, int cid, float wx, float wy,
        float* penalty_p0, float* penalty_p1) {
    execute_card_spawn_ex(env, owner, cid, wx, wy, env->sides[owner].card_scale[cid], cid,
        CARDS[cid].cost, penalty_p0, penalty_p1);
}

static void execute_card_legacy(Clash26* env, int owner, int cid, float wx, float wy,
        float* penalty_p0, float* penalty_p1) {
    const CardSpec* cs = &CARDS[cid];
    float dir = (owner == 0) ? 1.0f : -1.0f;
    Tower* k = &env->sides[owner].towers[TOWER_KING];

    if (cid == CARD_FIREBALL || cid == CARD_ROCKET || cid == CARD_ARROWS) {
        float sc = env->sides[owner].card_scale[cid];
        float sdmg = cs->dmg * sc;
        float pb = (cid == CARD_FIREBALL) ? FIREBALL_PUSHBACK
            : ((cid == CARD_ROCKET) ? ROCKET_PUSHBACK : 0.0f);
        spawn_projectile(env, owner, 1, cid, k->x, k->y, wx, wy,
            cs->proj_speed, sdmg, sdmg * cs->tower_dmg_mul,
            cs->splash_rad, pb, 1, -10);
    } else if (cid == CARD_GBARREL) {
        spawn_projectile(env, owner, 4, cid, k->x, k->y, wx, wy,
            cs->proj_speed, 0.0f, 0.0f, cs->splash_rad, 0.0f, 0, -10);
    } else if (cid == CARD_LOG) {
        spawn_log_wave(env, owner, wx, wy);
    } else if (cid == CARD_ZAP || cid == CARD_LIGHTNING) {
        float val = 0.0f;
        c26_spell_begin(env, owner, &val);
        if (cid == CARD_ZAP) {
            cast_zap(env, owner, wx, wy, penalty_p0, penalty_p1);
        } else {
            cast_lightning(env, owner, wx, wy, penalty_p0, penalty_p1);
        }
        c26_spell_end(env);
        c26_spell_settle(env, owner, cid, val, penalty_p0, penalty_p1);
    } else if (cid == CARD_POISON) {
        float sdmg = cs->dmg * env->sides[owner].card_scale[cid];
        spawn_zone(env, owner, 0, wx, wy, cs->splash_rad,
            sdmg, sdmg * cs->tower_dmg_mul, cs->lifetime);
    } else if (cid == CARD_GGANG) {
        // 3 melee Goblins in front + 3 Spear Goblins behind!
        float eq_each = cs->cost / 6.0f;
        spawn_unit_val(env, owner, TOK_GOBLIN, wx, wy + 0.7f * dir, eq_each);
        spawn_unit_val(env, owner, TOK_GOBLIN, wx - 0.7f, wy + 0.1f * dir, eq_each);
        spawn_unit_val(env, owner, TOK_GOBLIN, wx + 0.7f, wy + 0.1f * dir, eq_each);
        spawn_unit_val(env, owner, TOK_SPEARGOB, wx - 0.8f, wy - 0.7f * dir, eq_each);
        spawn_unit_val(env, owner, TOK_SPEARGOB, wx, wy - 0.9f * dir, eq_each);
        spawn_unit_val(env, owner, TOK_SPEARGOB, wx + 0.8f, wy - 0.7f * dir, eq_each);
    } else if (cs->count == 2) {
        // Archers / Wall Breakers side-by-side
        float eq_each = cs->cost / 2.0f;
        spawn_unit_val(env, owner, cid, wx - 0.55f, wy, eq_each);
        spawn_unit_val(env, owner, cid, wx + 0.55f, wy, eq_each);
    } else if (cs->count == 3) {
        // Skeletons / Minions triangle
        float eq_each = cs->cost / 3.0f;
        spawn_unit_val(env, owner, cid, wx, wy + 0.70f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx - 0.60f, wy - 0.35f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx + 0.60f, wy - 0.35f * dir, eq_each);
    } else if (cs->count == 5) {
        // Bats / Barbarians V-formation
        float eq_each = cs->cost / 5.0f;
        spawn_unit_val(env, owner, cid, wx, wy + 0.7f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx - 0.7f, wy + 0.2f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx + 0.7f, wy + 0.2f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx - 0.5f, wy - 0.5f * dir, eq_each);
        spawn_unit_val(env, owner, cid, wx + 0.5f, wy - 0.5f * dir, eq_each);
    } else if (cs->count == 15) {
        // Skeleton Army: 5 inner ring + 10 outer ring!
        float eq_each = cs->cost / 15.0f;
        for (int k_i = 0; k_i < 5; k_i++) {
            float ang = 6.2831853f * ((float)k_i / 5.0f);
            spawn_unit_val(env, owner, cid, wx + cosf(ang) * 0.65f, wy + sinf(ang) * 0.65f, eq_each);
        }
        for (int k_i = 0; k_i < 10; k_i++) {
            float ang = 6.2831853f * ((float)k_i / 10.0f) + 0.314f;
            spawn_unit_val(env, owner, cid, wx + cosf(ang) * 1.45f, wy + sinf(ang) * 1.45f, eq_each);
        }
    } else {
        spawn_unit_val(env, owner, cid, wx, wy, cs->cost);
    }
}

static void play_card(Clash26* env, int owner, int slot, int cell,
        float* penalty_p0, float* penalty_p1) {
    Side* me = &env->sides[owner];
    int cid = me->deck[slot];
    float cost = c26_card_cost(me, cid);
    me->elixir -= cost;
    if (me->elixir < 0.0f) {
        me->elixir = 0.0f;
    }
    me->cards_played += 1;
    if (env->drill_end > 0.0f && owner == env->drill_def) {
        env->drill_spent += cost;
    }
    // Mirror replays the last card one level up; any other card becomes the new last card.
    int real = cid;
    float scale = me->card_scale[cid];
    if (cid == CARD_MIRROR) {
        real = me->last_card;
        scale = me->last_scale * C26X_LEVEL_UP;
    } else {
        me->last_card = cid;
        me->last_scale = scale;
    }

    // Rotate 4-card hand cycle.
    me->deck[slot] = me->deck[4];
    me->deck[4] = me->deck[5];
    me->deck[5] = me->deck[6];
    me->deck[6] = me->deck[7];
    me->deck[7] = (int8_t)cid;
    me->played_mask[cid] = 1;

    float ex, ey, wx, wy;
    cell_to_ego_xy(cell, &ex, &ey);
    ego_to_world(owner, ex, ey, &wx, &wy);

    if (env->side_delay[owner] <= 1e-4f) {
        execute_card_spawn_ex(env, owner, real, wx, wy, scale, cid, cost, penalty_p0, penalty_p1);
        return;
    }

    if (env->n_pending < MAX_PENDING) {
        env->pending[env->n_pending++] = (PendingPlay){
            .wx = wx,
            .wy = wy,
            .timer = env->side_delay[owner],
            .active = 1,
            .owner = (int8_t)owner,
            .card = (int16_t)real,
            .scale = scale,
            .shown = (int16_t)cid,
            .cost = cost,
        };
        return;
    }
    execute_card_spawn_ex(env, owner, real, wx, wy, scale, cid, cost, penalty_p0, penalty_p1);
}

static void move_unit_toward(Unit* u, float tx, float ty, float dt) {
    const CardSpec* cs = &CARDS[u->card];
    float spd = cs->speed;
    int is_air = (cs->flags & F_AIR) != 0;
    int jumps = (cs->flags & F_JUMP_RIVER) != 0;

    if (jumps && u->y >= RIVER_Y0 - 0.25f && u->y <= RIVER_Y1 + 0.25f) {
        spd = HOG_JUMP_SPEED;
    }
    if ((cs->flags & F_CHARGE) && u->charge_dist >= CHARGE_DIST_REQ) {
        spd *= 2.0f;
    }
    if (u->slow_timer > 0.0f) {
        spd *= IGOLEM_SLOW_MULT;
    }
    spd *= u->spd_mul;
    if ((cs->flags & F_CHARGE) && UNIT_EXT[u->card].charge_mult > 0.0f && u->charge_dist >= CHARGE_DIST_REQ) {
        spd *= UNIT_EXT[u->card].charge_mult * 0.5f;   // generated chargers: data multiplier
    }

    float gx = tx;
    float gy = ty;
    if (!is_air && !jumps) {
        int my_below = (u->y < RIVER_Y0);
        int my_above = (u->y > RIVER_Y1);
        int tg_below = (ty < RIVER_Y0);
        int tg_above = (ty > RIVER_Y1);
        if ((my_below && tg_above) || (my_above && tg_below)) {
            float d_l = fabsf(u->x - BRIDGE_L_X);
            float d_r = fabsf(u->x - BRIDGE_R_X);
            float bx = (d_l <= d_r) ? BRIDGE_L_X : BRIDGE_R_X;
            if (fabsf(u->x - bx) > BRIDGE_HALF_W * 0.75f) {
                gx = bx;
                gy = my_below ? (RIVER_Y0 - 0.3f) : (RIVER_Y1 + 0.3f);
            } else {
                gx = bx;
                gy = my_below ? (RIVER_Y1 + 0.5f) : (RIVER_Y0 - 0.5f);
            }
        }
    }

    float dx = gx - u->x;
    float dy = gy - u->y;
    float d = sqrtf(dx * dx + dy * dy);
    if (d > 1e-4f) {
        float step = spd * dt;
        if (step > d) {
            step = d;
        }
        float ox = u->x;
        float oy = u->y;
        float nx = u->x + (dx / d) * step;
        float ny = u->y + (dy / d) * step;
        if (!is_air && !jumps && ny > RIVER_Y0 && ny < RIVER_Y1) {
            int on_bridge = (fabsf(nx - BRIDGE_L_X) <= BRIDGE_HALF_W)
                || (fabsf(nx - BRIDGE_R_X) <= BRIDGE_HALF_W);
            if (!on_bridge) {
                ny = (u->y <= 16.0f) ? RIVER_Y0 : RIVER_Y1;
            }
        }
        u->x = c26_clamp(nx, cs->radius, ARENA_W - cs->radius);
        u->y = c26_clamp(ny, cs->radius, ARENA_H - cs->radius);
        float moved = sqrtf((u->x - ox) * (u->x - ox) + (u->y - oy) * (u->y - oy));
        u->vx = (u->x - ox) / dt;
        u->vy = (u->y - oy) / dt;
        if (cs->flags & F_CHARGE) {
            u->charge_dist = fminf(CHARGE_DIST_REQ + 0.5f, u->charge_dist + moved);
        }
    } else {
        u->vx = 0.0f;
        u->vy = 0.0f;
    }
}

static int apply_aoe_damage(Clash26* env, int attacker, float cx, float cy,
        float rad, float dmg, float tdmg, float pushback, int hits_air,
        int from_direct_spell, float* penalty_p0, float* penalty_p1) {
    int enemy = 1 - attacker;
    int hits = 0;
    for (int j = 0; j < env->units_hi; j++) {
        Unit* e = &env->units[j];
        if (!e->alive || e->hidden || e->owner != enemy) {
            continue;
        }
        if ((CARDS[e->card].flags & F_AIR) && !hits_air) {
            continue;
        }
        float rr = rad + CARDS[e->card].radius;
        if (c26_dist2(cx, cy, e->x, e->y) <= rr * rr) {
            if (pushback > 0.0f && !(CARDS[e->card].flags & F_BUILDING)
                    && CARDS[e->card].mass <= 5.0f) {
                apply_knockback(e, cx, cy, pushback);
            }
            damage_unit(env, attacker, j, dmg, penalty_p0, penalty_p1);
            hits++;
        }
    }
    for (int t = 0; t < 3; t++) {
        Tower* tw = &env->sides[enemy].towers[t];
        if (!tw->alive) {
            continue;
        }
        float rr = rad + tw->radius;
        if (c26_dist2(cx, cy, tw->x, tw->y) <= rr * rr) {
            damage_tower(env, attacker, enemy, t, tdmg, from_direct_spell, penalty_p0, penalty_p1);
            hits++;
        }
    }
    return hits;
}

#include "clash26_mech.h"

static void step_physics(Clash26* env, float dt, float* penalty_p0, float* penalty_p1) {
    if (env->client) {
        for (int i = 0; i < 16; i++) {
            if (env->client->fx_t[i] > 0.0f) {
                env->client->fx_t[i] -= dt;
            }
        }
    }

    // 1. Elixir regen & FAIR opponent belief update.
    float rate = elixir_rate_at(env->match_time);
    for (int p = 0; p < 2; p++) {
        Side* s = &env->sides[p];
        s->elixir = fminf(MAX_ELIXIR, s->elixir + rate * dt);
        if (s->elixir >= MAX_ELIXIR - 1e-3f) {
            s->overflow_timer += dt;
        } else {
            s->overflow_timer = 0.0f;
        }
        s->belief_elixir_lo = fminf(MAX_ELIXIR, s->belief_elixir_lo + rate * dt);
        s->belief_elixir_hi = fminf(MAX_ELIXIR, s->belief_elixir_hi + rate * dt);
    }

    // 2. Resolve 1.0s server deployment delay queue (dense swap-remove).
    for (int i = env->n_pending - 1; i >= 0; i--) {
        PendingPlay* pp = &env->pending[i];
        pp->timer -= dt;
        if (pp->timer <= 1e-5f) {
            PendingPlay fire = *pp;
            env->pending[i] = env->pending[--env->n_pending];
            execute_card_spawn_ex(env, fire.owner, fire.card, fire.wx, fire.wy, fire.scale, fire.shown,
                fire.cost, penalty_p0, penalty_p1);
        }
    }

    // Build compact alive unit index lists once per substep (only up to units_hi!).
    int alive_u[MAX_UNITS];
    int n_alive = 0;
    int side_u[2][MAX_UNITS];
    int n_side[2] = {0, 0};
    int hi = env->units_hi;
    for (int i = 0; i < hi; i++) {
        if (env->units[i].alive) {
            alive_u[n_alive++] = i;
            int ow = env->units[i].owner;
            side_u[ow][n_side[ow]++] = i;
        }
    }

    // 3. Units & Buildings: timers, decay, Tombstone spawn, hidden Tesla, lock-on, combat.
    for (int ai = 0; ai < n_alive; ai++) {
        int i = alive_u[ai];
        Unit* u = &env->units[i];
        if (!u->alive) {
            continue;
        }
        const CardSpec* cs = &CARDS[u->card];
        const UnitExt* ux = &UNIT_EXT[u->card];
        int is_bld = (cs->flags & F_BUILDING) != 0;
        u->vx = 0.0f;
        u->vy = 0.0f;
        env->cur_src = -1;
        if (c26x_unit_pre(env, i, dt, penalty_p0, penalty_p1)) {
            continue;   // fused bomb, or a dash / jump in flight
        }
        if (u->slow_timer > 0.0f) {
            u->slow_timer = fmaxf(0.0f, u->slow_timer - dt);
        }
        if (u->freeze_timer > 0.0f) {
            u->freeze_timer = fmaxf(0.0f, u->freeze_timer - dt);
        }
        if (u->deploy_timer > 0.0f) {
            u->deploy_timer = fmaxf(0.0f, u->deploy_timer - dt);
            continue;
        }
        if (is_bld && cs->lifetime > 0.0f) {
            u->hp -= (u->max_hp / cs->lifetime) * dt;
            if (u->hp <= 0.0f) {
                // Trigger death spawns (e.g. Tombstone 4 Skeletons, Bomb Tower Death Bomb!)
                u->hp = 1.0f;
                u->hidden = 0;
                damage_unit(env, 1 - u->owner, i, 999.0f, penalty_p0, penalty_p1);
                continue;
            }
        }
        if (u->freeze_timer > 0.0f) {
            interrupt_unit(u);
            continue;
        }
        if (c26x_unit_mid(env, i, dt, penalty_p0, penalty_p1) || !u->alive) {
            continue;   // generated spawners / collectors / cages do not fight
        }

        // Spawner logic: Tombstone (2 Skeletons/3.5s, building) & Witch (4 Skeletons/7.0s, mobile!).
        if ((cs->flags & F_SPAWNER) && !c26x_gen(u->card)) {
            u->spawn_timer -= dt;
            if (u->spawn_timer <= 0.0f) {
                float dir = (u->owner == 0) ? 1.0f : -1.0f;
                if (u->card == CARD_WITCH) {
                    u->spawn_timer = WITCH_SPAWN_CD;
                    spawn_unit(env, u->owner, CARD_SKEL, u->x, u->y + 1.1f * dir);
                    spawn_unit(env, u->owner, CARD_SKEL, u->x - 1.0f, u->y + 0.1f * dir);
                    spawn_unit(env, u->owner, CARD_SKEL, u->x + 1.0f, u->y + 0.1f * dir);
                    spawn_unit(env, u->owner, CARD_SKEL, u->x, u->y - 1.0f * dir);
                } else {
                    u->spawn_timer = cs->hit_speed;
                    spawn_unit(env, u->owner, CARD_SKEL, u->x - 0.4f, u->y + 0.9f * dir);
                    spawn_unit(env, u->owner, CARD_SKEL, u->x + 0.4f, u->y + 0.9f * dir);
                }
            }
            if (is_bld) {
                continue;
            }
        }

        float cd_rate = ((u->slow_timer > 0.0f) ? IGOLEM_SLOW_MULT : 1.0f) * u->hit_mul;
        if (u->attack_cd > 0.0f) {
            u->attack_cd = fmaxf(0.0f, u->attack_cd - dt * cd_rate);
        }

        int enemy = 1 - u->owner;
        int best_ui = -1;
        int best_ti = -1;
        float best_d = 1e9f;

        // Lock-on check.
        if (u->target_kind == 1 && u->target_idx >= 0 && u->target_idx < MAX_UNITS) {
            const Unit* e = &env->units[u->target_idx];
            if (e->alive && e->owner == enemy && unit_can_hit(cs, e)) {
                float d = sqrtf(c26_dist2(u->x, u->y, e->x, e->y))
                    - cs->radius - CARDS[e->card].radius;
                if (d <= cs->range + 0.15f) {
                    best_ui = u->target_idx;
                    best_d = d;
                }
            }
        } else if (u->target_kind == 2 && u->target_idx >= 0 && u->target_idx < 3) {
            const Tower* tw = &env->sides[enemy].towers[u->target_idx];
            if (tw->alive && (cs->flags & F_ATK_GND)) {
                float d = sqrtf(c26_dist2(u->x, u->y, tw->x, tw->y))
                    - cs->radius - tw->radius;
                if (d <= cs->range + 0.15f) {
                    best_ti = u->target_idx;
                    best_d = d;
                }
            }
        }

        // Target acquisition (compact enemy alive list + squared-distance pre-filter).
        if (best_ui < 0 && best_ti < 0) {
            u->ramp_time = 0.0f;
            int ne = n_side[enemy];
            for (int ej = 0; ej < ne; ej++) {
                int j = side_u[enemy][ej];
                const Unit* e = &env->units[j];
                if (!e->alive || !unit_can_hit(cs, e)) {
                    continue;
                }
                float rsum = cs->radius + CARDS[e->card].radius;
                float max_d = cs->sight + rsum;
                float d2 = c26_dist2(u->x, u->y, e->x, e->y);
                if (d2 > max_d * max_d) {
                    continue;
                }
                float d = sqrtf(d2) - rsum;
                if ((ux->min_range > 0.0f && d < ux->min_range)
                        || (ux->troops_only && (CARDS[e->card].flags & F_BUILDING))) {
                    continue;   // Mortar blind spot / Ram Rider's bola only targets troops
                }
                if (d < best_d) {
                    best_d = d;
                    best_ui = j;
                }
            }
            if ((cs->flags & F_ATK_GND) && !ux->troops_only) {
                for (int t = 0; t < 3; t++) {
                    const Tower* tw = &env->sides[enemy].towers[t];
                    if (!tw->alive) {
                        continue;
                    }
                    float d = sqrtf(c26_dist2(u->x, u->y, tw->x, tw->y))
                        - cs->radius - tw->radius;
                    if (ux->min_range > 0.0f && d < ux->min_range) {
                        continue;
                    }
                    if (is_bld && d > cs->range) {
                        continue;
                    }
                    if (best_ui < 0 && d < best_d) {
                        best_d = d;
                        best_ti = t;
                    } else if (best_ui >= 0 && d < best_d && d <= cs->sight) {
                        best_d = d;
                        best_ui = -1;
                        best_ti = t;
                    }
                }
            }
        }

        // Tesla hides underground (untargetable & spell-immune) when no target in range!
        if (cs->flags & F_HIDE_IDLE) {
            u->hidden = (best_ui < 0 && best_ti < 0) ? 1 : 0;
        }

        if (best_ui < 0 && best_ti < 0) {
            u->target_kind = 0;
            u->target_idx = -1;
            u->ramp_time = 0.0f;
            if (u->attack_cd < cs->first_hit) {
                u->attack_cd = cs->first_hit;
            }
            continue;
        }

        float tx, ty;
        if (best_ui >= 0) {
            tx = env->units[best_ui].x;
            ty = env->units[best_ui].y;
        } else {
            tx = env->sides[enemy].towers[best_ti].x;
            ty = env->sides[enemy].towers[best_ti].y;
        }

        if (best_d <= cs->range) {
            int new_kind = (best_ui >= 0) ? 1 : 2;
            int new_idx = (best_ui >= 0) ? best_ui : best_ti;
            if (u->target_kind != new_kind || u->target_idx != new_idx) {
                u->ramp_time = 0.0f;
            }
            u->target_kind = (int8_t)new_kind;
            u->target_idx = (int8_t)new_idx;

            if (cs->flags & F_INFERNO) {
                u->ramp_time += dt * cd_rate;
            }

            float usc = env->sides[u->owner].card_scale[u->card];
            env->cur_src = i;
            if (c26x_attack(env, i, best_ui, best_ti, tx, ty, penalty_p0, penalty_p1)) {
                // generated card: handled by clash26_mech.h
            } else if (u->card == CARD_ISPIRIT) {
                if (u->attack_cd <= 0.0f) {
                    u->alive = 0;
                    int tgt = (best_ui >= 0) ? best_ui : -(best_ti + 1);
                    float idmg = cs->dmg * usc;
                    spawn_projectile(env, u->owner, 2, u->card, u->x, u->y, tx, ty,
                        ISPIRIT_LEAP_SPEED, idmg, idmg, ISPIRIT_SPLASH_RAD, 0.0f, 1, tgt);
                }
            } else if (u->card == CARD_WBREAK || u->card == CARD_BRAM) {
                if (u->attack_cd <= 0.0f) {
                    float dmg = cs->dmg * usc;
                    if ((cs->flags & F_CHARGE) && u->charge_dist >= CHARGE_DIST_REQ) {
                        dmg *= 2.0f;
                    }
                    if (u->card == CARD_WBREAK) {
                        add_fx(env, tx, ty, cs->splash_rad, 1);
                        apply_aoe_damage(env, u->owner, tx, ty, cs->splash_rad,
                            dmg, dmg, 0.0f, 0, 0, penalty_p0, penalty_p1);
                    } else if (best_ui >= 0) {
                        damage_unit(env, u->owner, best_ui, dmg, penalty_p0, penalty_p1);
                        c26x_reflect(env, best_ui, i, penalty_p0, penalty_p1);
                    } else {
                        damage_tower(env, u->owner, enemy, best_ti, dmg, 0, penalty_p0, penalty_p1);
                    }
                    // Kamikaze death (Battle Ram spawns its 2 Barbarians via damage_unit!).
                    damage_unit(env, enemy, i, 99999.0f, penalty_p0, penalty_p1);
                }
            } else if (u->attack_cd <= 0.0f) {
                u->attack_cd = cs->hit_speed;
                float dmg = cs->dmg;
                if ((cs->flags & F_CHARGE) && u->charge_dist >= CHARGE_DIST_REQ) {
                    dmg *= 2.0f;
                    u->charge_dist = 0.0f;
                }
                if (cs->flags & F_INFERNO) {
                    dmg = (u->ramp_time >= 4.0f) ? INFERNO_DMG_T3
                        : ((u->ramp_time >= 2.0f) ? INFERNO_DMG_T2 : INFERNO_DMG_T1);
                }
                dmg *= usc;
                float tdmg = dmg * cs->tower_dmg_mul;

                if (cs->flags & F_RANGED) {
                    int tgt = (best_ui >= 0) ? best_ui : -(best_ti + 1);
                    int pkind = (cs->splash_rad > 0.0f) ? 3 : 0;
                    int hair = (cs->flags & F_ATK_AIR) ? 1 : 0;
                    spawn_projectile(env, u->owner, pkind, u->card, u->x, u->y, tx, ty,
                        cs->proj_speed, dmg, tdmg, cs->splash_rad, 0.0f, hair, tgt);
                } else if (cs->splash_rad > 0.0f) {
                    // Melee splash: Valkyrie (centered on self) or Dark Prince (centered on target).
                    float cx = (u->card == CARD_VALK) ? u->x : tx;
                    float cy = (u->card == CARD_VALK) ? u->y : ty;
                    apply_aoe_damage(env, u->owner, cx, cy, cs->splash_rad,
                        dmg, tdmg, 0.0f, 0, 0, penalty_p0, penalty_p1);
                } else {
                    if (best_ui >= 0) {
                        damage_unit(env, u->owner, best_ui, dmg, penalty_p0, penalty_p1);
                        c26x_reflect(env, best_ui, i, penalty_p0, penalty_p1);
                    } else {
                        damage_tower(env, u->owner, enemy, best_ti, tdmg, 0, penalty_p0, penalty_p1);
                    }
                }
            }
        } else if (!is_bld) {
            u->target_kind = 0;
            u->target_idx = -1;
            if (u->attack_cd < cs->first_hit) {
                u->attack_cd = cs->first_hit;
            }
            if (u->parent < 0 && !c26x_try_dash(env, i, best_ui, best_ti, tx, ty, best_d)) {
                move_unit_toward(u, tx, ty, dt);
            }
        } else {
            u->target_kind = 0;
            u->target_idx = -1;
            u->ramp_time = 0.0f;
            if (u->attack_cd < cs->first_hit) {
                u->attack_cd = cs->first_hit;
            }
        }
    }

    // 4. Mass-weighted separation (compact visible list up to units_hi!).
    int vis_u[MAX_UNITS];
    int n_vis = 0;
    for (int i = 0; i < env->units_hi; i++) {
        if (env->units[i].alive && !env->units[i].hidden && env->units[i].parent < 0
                && env->units[i].fuse <= 0.0f) {
            vis_u[n_vis++] = i;
        }
    }
    for (int vi = 0; vi < n_vis; vi++) {
        Unit* a = &env->units[vis_u[vi]];
        int a_bld = (CARDS[a->card].flags & F_BUILDING) != 0;
        int a_air = (CARDS[a->card].flags & F_AIR) != 0;
        float ma = CARDS[a->card].mass;
        for (int vj = vi + 1; vj < n_vis; vj++) {
            Unit* b = &env->units[vis_u[vj]];
            int b_bld = (CARDS[b->card].flags & F_BUILDING) != 0;
            int b_air = (CARDS[b->card].flags & F_AIR) != 0;
            if ((a_bld && b_bld) || (a_air != b_air)) {
                continue;
            }
            float min_d = CARDS[a->card].radius + CARDS[b->card].radius;
            float dx = b->x - a->x;
            float dy = b->y - a->y;
            float d2 = dx * dx + dy * dy;
            if (d2 < min_d * min_d && d2 > 1e-6f) {
                float d = sqrtf(d2);
                float overlap = 0.45f * (min_d - d) / d;
                float mb = CARDS[b->card].mass;
                float wa = a_bld ? 0.0f : (b_bld ? 1.0f : (mb / (ma + mb)));
                float wb = b_bld ? 0.0f : (a_bld ? 1.0f : (ma / (ma + mb)));
                if (wa > 0.0f) {
                    a->x = c26_clamp(a->x - dx * overlap * wa, 0.4f, ARENA_W - 0.4f);
                    a->y = c26_clamp(a->y - dy * overlap * wa, 0.4f, ARENA_H - 0.4f);
                }
                if (wb > 0.0f) {
                    b->x = c26_clamp(b->x + dx * overlap * wb, 0.4f, ARENA_W - 0.4f);
                    b->y = c26_clamp(b->y + dy * overlap * wb, 0.4f, ARENA_H - 0.4f);
                }
            }
        }
        if (!a_bld && !a_air) {
            for (int p = 0; p < 2; p++) {
                for (int t = 0; t < 3; t++) {
                    const Tower* tw = &env->sides[p].towers[t];
                    if (!tw->alive) {
                        continue;
                    }
                    float min_d = CARDS[a->card].radius + tw->radius;
                    float dx = a->x - tw->x;
                    float dy = a->y - tw->y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < min_d * min_d && d2 > 1e-6f) {
                        float d = sqrtf(d2);
                        float push = (min_d - d) / d;
                        a->x = c26_clamp(a->x + dx * push, 0.4f, ARENA_W - 0.4f);
                        a->y = c26_clamp(a->y + dy * push, 0.4f, ARENA_H - 0.4f);
                    }
                }
            }
        }
    }

    // 5. Princess & King Towers firing (compact visible list + d2 pre-filter!).
    for (int p = 0; p < 2; p++) {
        int enemy = 1 - p;
        for (int t = 0; t < 3; t++) {
            Tower* tw = &env->sides[p].towers[t];
            if (!tw->alive || !tw->active) {
                continue;
            }
            if (tw->slow_timer > 0.0f) {
                tw->slow_timer = fmaxf(0.0f, tw->slow_timer - dt);
            }
            if (tw->freeze_timer > 0.0f) {
                tw->freeze_timer = fmaxf(0.0f, tw->freeze_timer - dt);
                tw->target_unit = -1;
                continue;
            }
            float rate_t = (tw->slow_timer > 0.0f) ? IGOLEM_SLOW_MULT : 1.0f;
            if (tw->cd > 0.0f) {
                tw->cd = fmaxf(0.0f, tw->cd - dt * rate_t);
            }
            int best_ui = -1;
            if (tw->target_unit >= 0 && tw->target_unit < MAX_UNITS) {
                const Unit* e = &env->units[tw->target_unit];
                if (e->alive && !e->hidden && !e->invisible && e->owner == enemy) {
                    float rsum = tw->radius + CARDS[e->card].radius;
                    float max_d = tw->range + rsum;
                    if (c26_dist2(tw->x, tw->y, e->x, e->y) <= max_d * max_d) {
                        best_ui = tw->target_unit;
                    }
                }
            }
            if (best_ui < 0) {
                float best_d = 1e9f;
                for (int vj = 0; vj < n_vis; vj++) {
                    int j = vis_u[vj];
                    const Unit* e = &env->units[j];
                    if (e->owner != enemy || e->invisible) {
                        continue;
                    }
                    float rsum = tw->radius + CARDS[e->card].radius;
                    float max_d = tw->range + rsum;
                    float d2 = c26_dist2(tw->x, tw->y, e->x, e->y);
                    if (d2 > max_d * max_d) {
                        continue;
                    }
                    float d = sqrtf(d2) - rsum;
                    if (d < best_d) {
                        best_d = d;
                        best_ui = j;
                    }
                }
                tw->target_unit = best_ui;
            }
            if (best_ui < 0) {
                if (tw->cd < tw->first_hit) {
                    tw->cd = tw->first_hit;
                }
                continue;
            }
            if (tw->cd <= 0.0f) {
                tw->cd = tw->hit_speed;
                Unit* e = &env->units[best_ui];
                spawn_projectile(env, p, 0, -1, tw->x, tw->y, e->x, e->y,
                    tw->proj_speed, tw->dmg, tw->dmg, 0.0f, 0.0f, 1, best_ui);
            }
        }
    }

    // 6. Projectiles (dense swap-remove: spells, Goblin Barrel, unit splash, Ice Spirit, shots).
    env->cur_src = -1;
    int any_deflect = 0;
    for (int i = 0; i < env->n_zones; i++) {
        any_deflect |= (env->zones[i].kind == 2 && env->zones[i].spec == AR_DEFLECT);
    }
    for (int i = env->n_projs - 1; i >= 0; i--) {
        Projectile* pr = &env->projs[i];
        if (any_deflect) {
            c26x_deflect(env, pr);
        }
        if (pr->kind >= 5) {
            int valued = pr->src_card >= 0 && pr->src_card < NUM_CARDS && c26_spell_valued(pr->src_card);
            if (valued) {
                c26_spell_begin(env, pr->owner, &pr->spell_val);
            }
            int done = c26x_proj_step(env, pr, dt, penalty_p0, penalty_p1);
            c26_spell_end(env);
            if (done) {
                if (valued) {
                    c26_spell_settle(env, pr->owner, pr->src_card, pr->spell_val, penalty_p0, penalty_p1);
                }
                env->projs[i] = env->projs[--env->n_projs];
            }
            continue;
        }
        int enemy = 1 - pr->owner;
        if ((pr->kind == 0 || pr->kind == 2 || pr->kind == 3)
                && pr->target_unit >= 0 && env->units[pr->target_unit].alive) {
            pr->tx = env->units[pr->target_unit].x;
            pr->ty = env->units[pr->target_unit].y;
        }
        float dx = pr->tx - pr->x;
        float dy = pr->ty - pr->y;
        float d2 = dx * dx + dy * dy;
        float step = pr->speed * dt;
        if (d2 > step * step) {
            float d = sqrtf(d2);
            pr->x += (dx / d) * step;
            pr->y += (dy / d) * step;
            continue;
        }
        Projectile hit = *pr;
        env->projs[i] = env->projs[--env->n_projs];
        if (hit.kind == 1) {
            add_fx(env, hit.tx, hit.ty, hit.radius, (hit.src_card == CARD_ARROWS) ? 5 : 1);
            float val = 0.0f;
            c26_spell_begin(env, hit.owner, &val);
            int hits = apply_aoe_damage(env, hit.owner, hit.tx, hit.ty, hit.radius,
                hit.dmg, hit.tower_dmg, hit.pushback, hit.hits_air, 1, penalty_p0, penalty_p1);
            c26_spell_end(env);
            c26_spell_settle(env, hit.owner, hit.src_card, val, penalty_p0, penalty_p1);
            if (hits == 0) {
                add_owner_penalty(hit.owner, -c26_spell_whiff_pen(env), penalty_p0, penalty_p1);
            }
        } else if (hit.kind == 2) {
            add_fx(env, hit.tx, hit.ty, hit.radius, 3);
            for (int j = 0; j < env->units_hi; j++) {
                Unit* e = &env->units[j];
                if (!e->alive || e->hidden || e->owner != enemy) {
                    continue;
                }
                float rr = hit.radius + CARDS[e->card].radius;
                if (c26_dist2(hit.tx, hit.ty, e->x, e->y) <= rr * rr) {
                    e->freeze_timer = fmaxf(e->freeze_timer, ISPIRIT_FREEZE_DUR);
                    interrupt_unit(e);
                    damage_unit(env, hit.owner, j, hit.dmg, penalty_p0, penalty_p1);
                }
            }
            for (int t = 0; t < 3; t++) {
                Tower* tw = &env->sides[enemy].towers[t];
                if (!tw->alive) {
                    continue;
                }
                float rr = hit.radius + tw->radius;
                if (c26_dist2(hit.tx, hit.ty, tw->x, tw->y) <= rr * rr) {
                    tw->freeze_timer = fmaxf(tw->freeze_timer, ISPIRIT_FREEZE_DUR);
                    tw->target_unit = -1;
                    damage_tower(env, hit.owner, enemy, t, hit.tower_dmg, 0, penalty_p0, penalty_p1);
                }
            }
        } else if (hit.kind == 3) {
            add_fx(env, hit.tx, hit.ty, hit.radius, 1);
            apply_aoe_damage(env, hit.owner, hit.tx, hit.ty, hit.radius,
                hit.dmg, hit.tower_dmg, 0.0f, hit.hits_air, 0, penalty_p0, penalty_p1);
        } else if (hit.kind == 4) {
            // Goblin Barrel lands -> 3 Goblins in classic surround triangle!
            float dir = (hit.owner == 0) ? 1.0f : -1.0f;
            float eq_each = CARDS[CARD_GBARREL].cost / 3.0f;
            spawn_unit_val(env, hit.owner, TOK_GOBLIN, hit.tx, hit.ty + 1.15f * dir, eq_each);
            spawn_unit_val(env, hit.owner, TOK_GOBLIN, hit.tx - 1.15f, hit.ty - 0.65f * dir, eq_each);
            spawn_unit_val(env, hit.owner, TOK_GOBLIN, hit.tx + 1.15f, hit.ty - 0.65f * dir, eq_each);
        } else if (hit.target_unit >= 0) {
            damage_unit(env, hit.owner, hit.target_unit, hit.dmg, penalty_p0, penalty_p1);
            c26x_reflect(env, hit.target_unit, hit.src_unit, penalty_p0, penalty_p1);
        } else if (hit.target_unit <= -1 && hit.target_unit >= -3) {
            damage_tower(env, hit.owner, enemy, -(hit.target_unit + 1),
                hit.tower_dmg, 0, penalty_p0, penalty_p1);
        }
    }

    // 7. Rolling Logs (dense swap-remove: ground only, universal pushback).
    for (int i = env->n_logs - 1; i >= 0; i--) {
        LogWave* lw = &env->logs[i];
        float step = CARDS[CARD_LOG].speed * dt;
        lw->y += lw->dir * step;
        lw->dist_left -= step;
        int enemy = 1 - lw->owner;
        float half_w = CARDS[CARD_LOG].radius;

        float lsc = env->sides[lw->owner].card_scale[CARD_LOG];
        c26_spell_begin(env, lw->owner, &lw->spell_val);
        for (int j = 0; j < env->units_hi; j++) {
            Unit* e = &env->units[j];
            if (!e->alive || e->hidden || e->owner != enemy
                    || (CARDS[e->card].flags & F_AIR) || e->hit_log_id == lw->id) {
                continue;
            }
            if (fabsf(e->x - lw->x) <= half_w + CARDS[e->card].radius
                    && fabsf(e->y - lw->y) <= LOG_RAD_Y + CARDS[e->card].radius) {
                e->hit_log_id = lw->id;
                lw->hit_any = 1;
                if (!(CARDS[e->card].flags & F_BUILDING)) {
                    e->y = c26_clamp(e->y + lw->dir * LOG_PUSHBACK, 0.5f, ARENA_H - 0.5f);
                    interrupt_unit(e);
                }
                damage_unit(env, lw->owner, j, CARDS[CARD_LOG].dmg * lsc, penalty_p0, penalty_p1);
            }
        }
        for (int t = 0; t < 3; t++) {
            Tower* tw = &env->sides[enemy].towers[t];
            if (!tw->alive || (lw->hit_tower_mask & (1u << t))) {
                continue;
            }
            if (fabsf(tw->x - lw->x) <= half_w + tw->radius
                    && fabsf(tw->y - lw->y) <= LOG_RAD_Y + tw->radius) {
                lw->hit_tower_mask |= (uint8_t)(1u << t);
                lw->hit_any = 1;
                damage_tower(env, lw->owner, enemy, t, LOG_TOWER_DMG * lsc, 1, penalty_p0, penalty_p1);
            }
        }
        c26_spell_end(env);
        if (lw->dist_left <= 0.0f || lw->y < 0.0f || lw->y > ARENA_H) {
            if (!lw->hit_any) {
                add_owner_penalty(lw->owner, -c26_spell_whiff_pen(env), penalty_p0, penalty_p1);
            }
            c26_spell_settle(env, lw->owner, CARD_LOG, lw->spell_val, penalty_p0, penalty_p1);
            env->logs[i] = env->logs[--env->n_logs];
        }
    }

    // 8. Area Zones (dense swap-remove: Poison 8s DoT & Death Bombs).
    for (int i = env->n_zones - 1; i >= 0; i--) {
        AreaZone* z = &env->zones[i];
        if (z->kind >= 2) {
            int valued = z->src_card >= 0 && c26_spell_valued(z->src_card);
            if (valued) {
                c26_spell_begin(env, z->owner, &z->spell_val);
            }
            int done = c26x_zone_step(env, z, dt, penalty_p0, penalty_p1);
            c26_spell_end(env);
            if (done) {
                if (valued) {
                    c26_spell_settle(env, z->owner, z->src_card, z->spell_val, penalty_p0, penalty_p1);
                }
                env->zones[i] = env->zones[--env->n_zones];
            }
            continue;
        }
        z->timer -= dt;
        if (z->kind == 0) {
            z->tick_cd -= dt;
            if (z->tick_cd <= 1e-5f) {
                z->tick_cd += 1.0f;
                c26_spell_begin(env, z->owner, &z->spell_val);
                int hits = apply_aoe_damage(env, z->owner, z->x, z->y, z->radius,
                    z->dmg, z->tower_dmg, 0.0f, 1, 1, penalty_p0, penalty_p1);
                c26_spell_end(env);
                if (hits > 0) {
                    z->hit_any = 1;
                }
            }
            if (z->timer <= 1e-5f) {
                if (!z->hit_any) {
                    add_owner_penalty(z->owner, -c26_spell_whiff_pen(env), penalty_p0, penalty_p1);
                }
                c26_spell_settle(env, z->owner, z->src_card, z->spell_val, penalty_p0, penalty_p1);
                env->zones[i] = env->zones[--env->n_zones];
            }
        } else {
            if (z->timer <= 1e-5f) {
                AreaZone boom = *z;
                env->zones[i] = env->zones[--env->n_zones];
                add_fx(env, boom.x, boom.y, boom.radius, 1);
                apply_aoe_damage(env, boom.owner, boom.x, boom.y, boom.radius,
                    boom.dmg, boom.tower_dmg, 0.0f, 1, 0, penalty_p0, penalty_p1);
            }
        }
    }

    // Trim dead tail of units[] so units_hi stays tight (~6-14 instead of 72!).
    while (env->units_hi > 0 && !env->units[env->units_hi - 1].alive) {
        env->units_hi--;
    }
}

// Entity id with the v4 numbering: legacy cards 0..44 and tokens 45..49 keep their value,
// generated cards follow from 50 and generated tokens after them.
static inline float c26_obs_uid(int t) {
    int id;
    if (t < LEGACY_NUM_CARDS) {
        id = t;
    } else if (t < NUM_CARDS) {
        id = LEGACY_NUM_UNIT_TYPES + (t - LEGACY_NUM_CARDS);
    } else if (t < NUM_CARDS + 5) {
        id = LEGACY_NUM_CARDS + (t - NUM_CARDS);
    } else {
        id = LEGACY_NUM_UNIT_TYPES + (NUM_CARDS - LEGACY_NUM_CARDS) + (t - NUM_CARDS - 5);
    }
    return (float)(id + 1) / (float)LEGACY_NUM_UNIT_TYPES;
}

static inline void write_card_sem_features(obs_t* dst, const Clash26* env, int owner, int cid) {
    const Side* me = &env->sides[owner];
    float scale = me->card_scale[cid];
    float cost = c26_card_cost(me, cid);
    memcpy(dst, C26_CARD_SEM[cid], CARD_SEM_FEAT * sizeof(obs_t));
    if (cid == CARD_MIRROR) {
        dst[1] = c26_obs(fminf(cost, 10.0f) / 8.0f);
    }
    if (me->elixir + 1e-4f >= cost && !c26_card_blocked(env, owner, cid)) {
        dst[2] = c26_obs(1.0f);
    }
    if (scale != 1.0f) {
        const CardSpec* cs = &CARDS[cid];
        float dps = (cs->hit_speed > 0.01f) ? (cs->dmg / cs->hit_speed) : cs->dmg;
        dst[3] = c26_obs((cs->hp * scale) / 5200.0f);
        dst[4] = c26_obs(c26_clamp((dps * scale) / 600.0f, 0.0f, 2.5f));
    }
}

static void compute_obs_for_side(const Clash26* env, int owner, obs_t* obs) {
    if (!C26_TABLES_READY) {
        c26_init_tables();
    }
    memset(obs, 0, OBS_SIZE * sizeof(obs_t));
    const Side* me = &env->sides[owner];
    const Side* opp = &env->sides[1 - owner];
    int o = 0;

    int pending_cnt = 0;
    for (int i = 0; i < env->n_pending; i++) {
        if (env->pending[i].owner == owner) {
            pending_cnt++;
        }
    }
    float my_hp_tot = me->towers[0].hp + me->towers[1].hp + me->towers[2].hp;
    float op_hp_tot = opp->towers[0].hp + opp->towers[1].hp + opp->towers[2].hp;
    float my_max_tot = me->towers[0].max_hp + me->towers[1].max_hp + me->towers[2].max_hp;
    float op_max_tot = opp->towers[0].max_hp + opp->towers[1].max_hp + opp->towers[2].max_hp;

    // 1. Global state (18)
    float emult = (env->match_time >= TRIPLE_ELIXIR_TIME) ? 1.0f
        : (env->match_time >= DOUBLE_ELIXIR_TIME ? 0.667f : 0.333f);
    obs[o++] = c26_obs(me->elixir / MAX_ELIXIR);
    obs[o++] = c26_obs(c26_clamp((MAX_MATCH_TIME - env->match_time) / MAX_MATCH_TIME, 0.0f, 1.0f));
    obs[o++] = c26_obs(emult);
    obs[o++] = c26_obs((env->match_time >= REG_TIME) ? 1.0f : 0.0f);
    obs[o++] = c26_obs((float)me->crowns / 3.0f);
    obs[o++] = c26_obs((float)opp->crowns / 3.0f);
    obs[o++] = c26_obs((float)me->towers[TOWER_KING].active);
    obs[o++] = c26_obs((float)opp->towers[TOWER_KING].active);
    int mx = env->mirror_x[owner];
    obs[o++] = c26_obs((float)(mx ? ego_pocket_right_open(env, owner) : ego_pocket_left_open(env, owner)));
    obs[o++] = c26_obs((float)(mx ? ego_pocket_left_open(env, owner) : ego_pocket_right_open(env, owner)));
    obs[o++] = c26_obs(me->belief_elixir_hi / MAX_ELIXIR);
    obs[o++] = c26_obs((me->belief_elixir_hi - me->belief_elixir_lo) / MAX_ELIXIR);
    obs[o++] = c26_obs(c26_clamp(me->overflow_timer / 4.0f, 0.0f, 1.0f));
    obs[o++] = c26_obs((float)pending_cnt / 4.0f);
    obs[o++] = c26_obs(my_hp_tot / my_max_tot);
    obs[o++] = c26_obs(op_hp_tot / op_max_tot);
    obs[o++] = c26_obs((float)me->deck_id / (float)NUM_DECKS);
    obs[o++] = c26_obs((float)me->opp_rev_cnt / (float)DECK_N);
    // v4.4 champion state: alive, ability usable now, ability active (fraction left).
    {
        int k = me->champ_unit;
        const Unit* cu = (k >= 0) ? &env->units[k] : NULL;
        float dur = (cu && UNIT_EXT[cu->card].abil_dur > 0.0f) ? UNIT_EXT[cu->card].abil_dur : 1.0f;
        obs[o++] = c26_obs(cu ? 1.0f : 0.0f);
        obs[o++] = c26_obs((float)c26x_ability_ready(env, owner));
        obs[o++] = c26_obs(cu ? c26_clamp(cu->abil_t / dur, 0.0f, 1.0f) : 0.0f);
    }

    // 2. Ego-aligned Towers (12)
    int ml = ((owner == 0) ^ mx) ? TOWER_LEFT : TOWER_RIGHT;
    int mr = ((owner == 0) ^ mx) ? TOWER_RIGHT : TOWER_LEFT;
    const Tower* tlist[6] = {
        &me->towers[ml], &me->towers[mr], &me->towers[TOWER_KING],
        &opp->towers[ml], &opp->towers[mr], &opp->towers[TOWER_KING]
    };
    for (int t = 0; t < 6; t++) {
        obs[o++] = c26_obs(tlist[t]->hp / tlist[t]->max_hp);
    }
    for (int t = 0; t < 6; t++) {
        obs[o++] = c26_obs((tlist[t]->freeze_timer > 0.0f) ? 1.0f
            : ((tlist[t]->slow_timer > 0.0f) ? 0.5f : 0.0f));
    }

    // 3. Hand (4 x 16 = 64) + Next (16) semantic card features (precomputed LUT!)
    for (int s = 0; s < HAND_N; s++) {
        write_card_sem_features(obs + o, env, owner, me->deck[s]);
        o += CARD_SEM_FEAT;
    }
    write_card_sem_features(obs + o, env, owner, me->deck[4]);
    o += CARD_SEM_FEAT;

    // 4. FAIR opponent card tracker (40): 0=unseen, 0.25..1.0=seen & cycle readiness
    for (int c = 0; c < NUM_CARDS; c++) {
        if (me->opp_revealed[c]) {
            obs[o] = c26_obs(1.0f - 0.1875f * (float)me->opp_cycle_dist[c]);
        }
        o++;
    }

    // 5 & 6. Exact 1x1-tile Spatial 18x32 grid (4608) + Threat-Sorted Continuous Entity List (448).
    // Enemies sorted by ego_y ascending (closest threats to our towers ALWAYS first!);
    // Allies sorted by ego_y descending (frontline troops first, deterministic slot order!).
    obs_t* grid = obs + o;
    obs_t* ents = grid + OBS_GRID;
    int ent_idx[2][MAX_UNITS];
    float ent_ex[2][MAX_UNITS];
    float ent_ey[2][MAX_UNITS];
    int ent_cnt[2] = {0, 0};
    float vsign = (owner == 0) ? 1.0f : -1.0f;
    float vx_sign = mx ? -vsign : vsign;
    for (int i = 0; i < env->units_hi; i++) {
        const Unit* u = &env->units[i];
        if (!u->alive || (u->hidden && u->owner != owner)) {
            continue;
        }
        float ex, ey;
        world_to_ego(owner, u->x, u->y, &ex, &ey);
        if (mx) ex = ARENA_W - ex;
        int gx = (int)(ex * ((float)GRID_X / ARENA_W));
        int gy = (int)(ey * ((float)GRID_Y / ARENA_H));
        if (gx < 0) gx = 0;
        if (gx >= GRID_X) gx = GRID_X - 1;
        if (gy < 0) gy = 0;
        if (gy >= GRID_Y) gy = GRID_Y - 1;
        int cell = gy * GRID_X + gx;
        int is_ally = (u->owner == owner);
        const CardSpec* cs = &CARDS[u->card];
        if (cs->flags & F_AIR) {
            c26_obs_add(&grid[(is_ally ? 2 : 5) * GRID_CELLS + cell], u->hp / 1600.0f);
        } else if (cs->flags & F_TGT_BLDG) {
            c26_obs_add(&grid[(is_ally ? 0 : 3) * GRID_CELLS + cell], u->hp / 2000.0f);
        } else {
            c26_obs_add(&grid[(is_ally ? 1 : 4) * GRID_CELLS + cell], (u->hp + u->shield) / 1200.0f);
        }
        if (cs->flags & F_BUILDING) {
            c26_obs_add(&grid[6 * GRID_CELLS + cell], is_ally ? (u->hp / 1200.0f) : -(u->hp / 1200.0f));
        }

        int bucket = is_ally ? 0 : 1;
        int n = ent_cnt[bucket]++;
        ent_idx[bucket][n] = i;
        ent_ex[bucket][n] = ex;
        ent_ey[bucket][n] = ey;
    }
    for (int bucket = 0; bucket < 2; bucket++) {
        int n = ent_cnt[bucket];
        // Insertion sort: allies by ego_y desc (frontline first), enemies by ego_y asc (closest threat first).
        for (int a = 1; a < n; a++) {
            int ti = ent_idx[bucket][a];
            float tx = ent_ex[bucket][a];
            float ty = ent_ey[bucket][a];
            int b = a - 1;
            while (b >= 0 && ((bucket == 0) ? (ent_ey[bucket][b] < ty) : (ent_ey[bucket][b] > ty))) {
                ent_idx[bucket][b + 1] = ent_idx[bucket][b];
                ent_ex[bucket][b + 1] = ent_ex[bucket][b];
                ent_ey[bucket][b + 1] = ent_ey[bucket][b];
                b--;
            }
            ent_idx[bucket][b + 1] = ti;
            ent_ex[bucket][b + 1] = tx;
            ent_ey[bucket][b + 1] = ty;
        }
        int limit = (n < ENTITY_SLOTS) ? n : ENTITY_SLOTS;
        for (int k = 0; k < limit; k++) {
            const Unit* u = &env->units[ent_idx[bucket][k]];
            const CardSpec* cs = &CARDS[u->card];
            int slot_i = bucket * ENTITY_SLOTS + k;
            obs_t* dst = ents + slot_i * ENTITY_FEAT;
            float spec = 0.0f;
            if (u->max_shield > 0.0f) {
                spec = u->shield / u->max_shield;
            } else if (cs->flags & F_CHARGE) {
                spec = c26_clamp(u->charge_dist / CHARGE_DIST_REQ, 0.0f, 1.0f);
            } else if (cs->flags & F_INFERNO) {
                spec = c26_clamp(u->ramp_time / 4.0f, 0.0f, 1.0f);
            } else if (u->hidden || u->invisible || u->abil_t > 0.0f) {
                spec = 1.0f;
            }
            dst[0] = c26_obs(ent_ex[bucket][k] / ARENA_W);
            dst[1] = c26_obs(ent_ey[bucket][k] / ARENA_H);
            dst[2] = c26_obs(u->hp / u->max_hp);
            dst[3] = c26_obs(c26_obs_uid(u->card));
            dst[4] = c26_obs((cs->flags & F_AIR) ? 1.0f : 0.0f);
            dst[5] = c26_obs((cs->flags & F_BUILDING) ? 1.0f : 0.0f);
            dst[6] = c26_obs((cs->flags & F_TGT_BLDG) ? 1.0f : 0.0f);
            dst[7] = c26_obs((cs->flags & F_ATK_AIR) ? 1.0f : 0.0f);
            dst[8] = c26_obs((cs->splash_rad > 0.0f) ? 1.0f : 0.0f);
            dst[9] = c26_obs(u->deploy_timer / 3.5f);
            dst[10] = c26_obs((u->freeze_timer > 0.0f) ? 1.0f : ((u->slow_timer > 0.0f) ? 0.5f : 0.0f));
            dst[11] = c26_obs((u->vx * vx_sign) / 3.0f);
            dst[12] = c26_obs((u->vy * vsign) / 3.0f);
            dst[13] = c26_obs(spec);
        }
    }
    for (int i = 0; i < env->n_projs; i++) {
        const Projectile* pr = &env->projs[i];
        if (pr->kind != 1 && pr->kind != 4) {
            continue;
        }
        int cell = c26_mirror_cell(world_to_ego_cell(owner, pr->tx, pr->ty), mx);
        c26_obs_add(&grid[7 * GRID_CELLS + cell], (pr->owner == owner) ? 1.0f : -1.0f);
    }
    for (int i = 0; i < env->n_logs; i++) {
        const LogWave* lw = &env->logs[i];
        int cell = c26_mirror_cell(world_to_ego_cell(owner, lw->x, lw->y), mx);
        c26_obs_add(&grid[7 * GRID_CELLS + cell], (lw->owner == owner) ? 0.5f : -0.5f);
    }
    for (int i = 0; i < env->n_zones; i++) {
        const AreaZone* z = &env->zones[i];
        int cell = c26_mirror_cell(world_to_ego_cell(owner, z->x, z->y), mx);
        c26_obs_add(&grid[7 * GRID_CELLS + cell], (z->owner == owner) ? 0.75f : -0.75f);
    }
    for (int i = 0; i < env->n_pending; i++) {
        const PendingPlay* pp = &env->pending[i];
        if (pp->owner != owner) {
            continue;
        }
        int cell = c26_mirror_cell(world_to_ego_cell(owner, pp->wx, pp->wy), mx);
        c26_obs_add(&grid[7 * GRID_CELLS + cell], 0.25f);
    }

    // v4.6 tail: own cycle after the next card, then the time left in a drill.
    obs_t* tail = obs + OBS_TAIL_OFF;
    for (int j = 0; j < 3; j++) {
        int cid = me->deck[5 + j];
        if (me->played_mask[cid]) {
            write_card_sem_features(tail + j * CARD_SEM_FEAT, env, owner, cid);
        }
    }
    if (env->drill_end > 0.0f) {
        tail[OBS_CYCLE] = c26_obs(c26_clamp((env->drill_end - env->match_time) / 20.0f, 0.0f, 1.0f));
    }
#ifdef CLASH26_V6
    {
        // Privileged opponent state (84 floats) — read ONLY by the v6 Asymmetric Critic!
        obs_t* priv = obs + OBS_BASE_SIZE;
        float opp_pend_cnt = 0.0f, opp_pend_elix = 0.0f;
        for (int i = 0; i < env->n_pending; i++) {
            if (env->pending[i].owner == 1 - owner) {
                opp_pend_cnt += 1.0f;
                opp_pend_elix += env->pending[i].cost;
            }
        }
        priv[0] = c26_obs(opp->elixir / MAX_ELIXIR);
        priv[1] = c26_obs(c26_clamp(opp->overflow_timer / 4.0f, 0.0f, 1.0f));
        priv[2] = c26_obs(opp_pend_cnt / 4.0f);
        priv[3] = c26_obs(opp_pend_elix / MAX_ELIXIR);
        for (int s = 0; s < 5; s++) {
            write_card_sem_features(priv + 4 + s * CARD_SEM_FEAT, env, 1 - owner, opp->deck[s]);
        }
    }
#endif
}

static void sync_obs_and_masks(Clash26* env) {
    for (int i = 0; i < env->num_agents; i++) {
        compute_obs_for_side(env, i, env->agents[i].observations);
        compute_action_mask(env, i, env->agents[i].action_mask);
    }
}

// --- Deck-aware Meta Bot Ladder (plays ALL 9 competitive meta decks!) ---
static int find_hand_slot(const Side* s, int card_id) {
    for (int i = 0; i < HAND_N; i++) {
        if (s->deck[i] == card_id) {
            return i;
        }
    }
    return -1;
}

static inline int try_play_bot_cell(const Clash26* env, int owner, int slot, int row, int col) {
    if (slot < 0 || row < 0 || row >= GRID_Y || col < 0 || col >= GRID_X) {
        return 0;
    }
    int cid = env->sides[owner].deck[slot];
    int cell = row * GRID_X + col;
    if (env->sides[owner].elixir + 1e-4f >= c26_card_cost(&env->sides[owner], cid)
            && cell_legal_for_card(env, owner, cid, cell)) {
        return 1 + slot * GRID_CELLS + cell;
    }
    return 0;
}

static int bot_action_for(Clash26* env, int owner) {
    const Side* me = &env->sides[owner];
    if (me->elixir < 1.0f) {
        return 0;
    }
    const Side* opp = &env->sides[1 - owner];
    int policy = env->active_bot_policy;

    if (policy == BOT_RANDOM) {
        if (me->elixir < 4.5f && (rand_r(&env->rng) % 5 != 0)) {
            return 0;
        }
        unsigned char bot_mask[MASK_SIZE];
        compute_action_mask(env, owner, bot_mask);
        int legal_slots[HAND_N];
        int ns = 0;
        for (int s = 0; s < HAND_N; s++) {
            if (bot_mask[1 + s]) {
                legal_slots[ns++] = s;
            }
        }
        if (ns == 0) {
            return 0;
        }
        int s = legal_slots[rand_r(&env->rng) % (unsigned int)ns];
        unsigned char bit = (unsigned char)(1u << s);
        int legal_cells[GRID_CELLS];
        int nc = 0;
        for (int c = 0; c < GRID_CELLS; c++) {
            if (bot_mask[CARD_ACT_N + c] & bit) {
                legal_cells[nc++] = c;
            }
        }
        return nc > 0 ? (1 + s * GRID_CELLS + legal_cells[rand_r(&env->rng) % (unsigned int)nc]) : 0;
    }

    int ml = (owner == 0) ? TOWER_LEFT : TOWER_RIGHT;
    int mr = (owner == 0) ? TOWER_RIGHT : TOWER_LEFT;
    int tgt_left = env->bot_pref_lane == 0;
    if (opp->towers[ml].alive && !opp->towers[mr].alive) {
        tgt_left = 1;
    } else if (!opp->towers[ml].alive && opp->towers[mr].alive) {
        tgt_left = 0;
    } else if (opp->towers[ml].alive && opp->towers[mr].alive
            && fabsf(opp->towers[ml].hp - opp->towers[mr].hp) > 1.0f) {
        tgt_left = (opp->towers[ml].hp < opp->towers[mr].hp);
    }
    int tgt_col = tgt_left ? 3 : 14; // Exact 1x1 bridge columns (x=3.5 / x=14.5)

    // BOT_BRIDGE_SPAM: drops any affordable non-spell at bridge (or spell on tower).
    if (policy == BOT_BRIDGE_SPAM) {
        if (me->elixir < 4.5f) {
            return 0;
        }
        int col = (rand_r(&env->rng) & 1u) ? 14 : 3;
        for (int s = 0; s < HAND_N; s++) {
            int cid = me->deck[s];
            if (me->elixir < CARDS[cid].cost) {
                continue;
            }
            int row = (CARDS[cid].flags & F_ANYWHERE) ? 25 : 14;
            int a = try_play_bot_cell(env, owner, s, row, col);
            if (a) {
                return a;
            }
        }
        return 0;
    }

    // Single pass over active pending + units[0..units_hi]: builds O(1) active card bitmask,
    // closest threat, spell-value target, and own marching tank simultaneously!
    uint64_t own_mask = 0;
    for (int i = 0; i < env->n_pending; i++) {
        const PendingPlay* pp = &env->pending[i];
        if (pp->owner == owner) {
            own_mask |= (1ULL << pp->card);
        }
    }
    int threat_ui = -1;
    float threat_ey = 99.0f;
    float threat_ex = 9.0f;
    int threat_air = 0;
    int threat_tank = 0;
    int threat_swarm_cnt = 0;
    float swarm_ex = 9.0f;
    float swarm_ey = 12.0f;
    int spell_tgt_cell = -1;
    int tank_lcol = -1;

    for (int i = 0; i < env->units_hi; i++) {
        const Unit* u = &env->units[i];
        if (!u->alive) {
            continue;
        }
        if (u->owner == owner) {
            own_mask |= (1ULL << u->card);
            if (tank_lcol < 0 && CARDS[u->card].hp >= 1500.0f) {
                float ex, ey;
                world_to_ego(owner, u->x, u->y, &ex, &ey);
                if (ey >= 8.0f && ey <= 19.0f) {
                    tank_lcol = (ex < ARENA_W * 0.5f) ? 3 : 14;
                }
            }
            continue;
        }
        if (u->hidden) {
            continue;
        }
        float ex, ey;
        world_to_ego(owner, u->x, u->y, &ex, &ey);
        if (ey < 18.5f) {
            if (CARDS[u->card].hp <= 340.0f) {
                threat_swarm_cnt++;
                swarm_ex = ex;
                swarm_ey = ey;
            }
            if (ey < threat_ey) {
                threat_ey = ey;
                threat_ex = ex;
                threat_ui = i;
                threat_air = (CARDS[u->card].flags & F_AIR) != 0;
                threat_tank = (CARDS[u->card].hp >= 1500.0f) || (CARDS[u->card].flags & F_TGT_BLDG);
            }
        } else if (spell_tgt_cell < 0 && CARDS[u->card].cost >= 3.0f
                && ey >= 22.0f && ey <= 27.5f && fabsf(ex - 9.0f) >= 3.2f) {
            spell_tgt_cell = world_to_ego_cell(owner, u->x, u->y);
        }
    }

    // DEFENSE (BOT_DEFENSIVE / BOT_META_PRO): exact 1x1-tile pro geometry!
    if (threat_ui >= 0) {
        int t_left = (threat_ex < ARENA_W * 0.5f);
        int pull_col = t_left ? 10 : 7;  // Exact 4-3 center building pull into BOTH Princess Towers!
        int kite_col = t_left ? 9 : 8;   // Exact 1-tile cross-lane kite across midline x=9.0!
        int aa_col   = t_left ? 6 : 11;  // Anti-Fireball spacing (>3 tiles from Princess Tower!)
        int near_col = (int)c26_clamp(threat_ex, 1.0f, 16.0f);
        int near_row = (int)c26_clamp(threat_ey - 1.5f, 4.0f, 13.0f);

        // 1. Cheap spell vs swarms (Log / Zap / Arrows) at exact 1x1 tile.
        if (threat_swarm_cnt >= 2) {
            static const int spells[3] = {CARD_ARROWS, CARD_LOG, CARD_ZAP};
            for (int k = 0; k < 3; k++) {
                int cid = spells[k];
                if (threat_air && cid == CARD_LOG) {
                    continue;
                }
                int s = find_hand_slot(me, cid);
                if (s >= 0 && me->elixir >= CARDS[cid].cost
                        && !(own_mask & (1ULL << cid))) {
                    int row = (int)c26_clamp(swarm_ey, 3.0f, 14.0f);
                    int col = (int)c26_clamp(swarm_ex, 0.0f, 17.0f);
                    int a = try_play_bot_cell(env, owner, s, row, col);
                    if (a) {
                        return a;
                    }
                }
            }
        }

        // 2. Defensive building at exact 4-3 center pull (row=11, col=10/7) vs building-targeters!
        if (threat_tank) {
            static const int blds[5] = {CARD_INFERNO, CARD_TESLA, CARD_CANNON, CARD_BTOWER, CARD_TOMB};
            for (int k = 0; k < 5; k++) {
                int cid = blds[k];
                if (threat_air && !(CARDS[cid].flags & F_ATK_AIR)
                        && env->units[threat_ui].card != CARD_BALLOON
                        && env->units[threat_ui].card != CARD_LAVA) {
                    continue;
                }
                int s = find_hand_slot(me, cid);
                if (s >= 0 && me->elixir >= CARDS[cid].cost
                        && !(own_mask & (1ULL << cid))) {
                    int a = try_play_bot_cell(env, owner, s, 11, pull_col);
                    if (a) {
                        return a;
                    }
                }
            }
        }

        // 3. Anti-air unit with anti-spell spacing (row=8, col=6/11)!
        if (threat_air) {
            static const int aa[9] = {CARD_MUSK, CARD_WIZARD, CARD_WITCH, CARD_MMINION,
                CARD_ARCHERS, CARD_MINIONS, CARD_BABYDRAG, CARD_BATS, CARD_ISPIRIT};
            for (int k = 0; k < 9; k++) {
                int cid = aa[k];
                int s = find_hand_slot(me, cid);
                if (s >= 0 && me->elixir >= CARDS[cid].cost
                        && !(own_mask & (1ULL << cid))) {
                    int a = try_play_bot_cell(env, owner, s, 8, aa_col);
                    if (a) {
                        return a;
                    }
                }
            }
        } else {
            // Ground defense: exact cross-lane kite (row=12, col=9/8) vs melee fighters,
            // anti-spell ranged (row=8, col=aa_col), and exact 1x1 surround/intercept!
            int tcid = env->units[threat_ui].card;
            if (policy == BOT_META_PRO && (tcid == CARD_PEKKA || tcid == CARD_PRINCE
                    || tcid == CARD_MPEKKA || tcid == CARD_VALK)) {
                int sig = find_hand_slot(me, CARD_IGOLEM);
                if (sig >= 0 && me->elixir >= 2.0f && !(own_mask & (1ULL << CARD_IGOLEM))) {
                    int a = try_play_bot_cell(env, owner, sig, 12, kite_col);
                    if (a) {
                        return a;
                    }
                }
            }
            static const int defs[15] = {CARD_PEKKA, CARD_MPEKKA, CARD_VALK, CARD_BARBS,
                CARD_SKARMY, CARD_KNIGHT, CARD_WIZARD, CARD_WITCH, CARD_BOMBER, CARD_MUSK,
                CARD_DPRINCE, CARD_GGANG, CARD_SKEL, CARD_IGOLEM, CARD_ISPIRIT};
            for (int k = 0; k < 15; k++) {
                int cid = defs[k];
                if (cid == CARD_PEKKA && !threat_tank) {
                    continue;
                }
                int s = find_hand_slot(me, cid);
                if (s >= 0 && me->elixir >= CARDS[cid].cost
                        && !(own_mask & (1ULL << cid))) {
                    int row, col;
                    if (CARDS[cid].flags & F_RANGED) {
                        row = 8;
                        col = aa_col;
                    } else if (cid == CARD_SKEL || cid == CARD_IGOLEM || cid == CARD_ISPIRIT) {
                        row = 10;
                        col = kite_col;
                    } else {
                        row = near_row;
                        col = near_col;
                    }
                    int a = try_play_bot_cell(env, owner, s, row, col);
                    if (!a) {
                        a = try_play_bot_cell(env, owner, s, 9, kite_col);
                    }
                    if (a) {
                        return a;
                    }
                }
            }
        }
        // Fallback: predictive Fireball onto high-value enemy cluster at exact 1x1 tile!
        if (policy == BOT_META_PRO && threat_ey < 14.5f) {
            int sfb = find_hand_slot(me, CARD_FIREBALL);
            if (sfb >= 0 && me->elixir >= 4.0f && !(own_mask & (1ULL << CARD_FIREBALL))) {
                const Unit* tu = &env->units[threat_ui];
                float vsign = (owner == 0) ? 1.0f : -1.0f;
                float pex = c26_clamp(threat_ex + tu->vx * vsign * 1.4f, 0.5f, ARENA_W - 0.5f);
                float pey = c26_clamp(threat_ey + tu->vy * vsign * 1.4f, 3.5f, 15.5f);
                float cluster_val = 0.0f;
                for (int j = 0; j < env->units_hi; j++) {
                    const Unit* eu = &env->units[j];
                    if (!eu->alive || eu->hidden || eu->owner == owner) continue;
                    float ex2, ey2;
                    world_to_ego(owner, eu->x, eu->y, &ex2, &ey2);
                    float pex2 = ex2 + eu->vx * vsign * 1.4f;
                    float pey2 = ey2 + eu->vy * vsign * 1.4f;
                    float rr = CARDS[CARD_FIREBALL].splash_rad + CARDS[eu->card].radius;
                    if (c26_dist2(pex, pey, pex2, pey2) <= rr * rr) {
                        cluster_val += (eu->eq_value > 0.0f) ? eu->eq_value : 0.5f;
                    }
                }
                if (cluster_val >= 3.5f) {
                    int row = (int)c26_clamp(pey, 3.0f, 15.0f);
                    int col = (int)c26_clamp(pex, 0.0f, 17.0f);
                    int a = try_play_bot_cell(env, owner, sfb, row, col);
                    if (a) {
                        return a;
                    }
                }
            }
        }
    }

    // OFFENSE (deck-aware win conditions + spell value, never waking sleeping King!).
    if (policy == BOT_META_PRO && me->elixir >= 5.0f && spell_tgt_cell >= 0) {
        static const int hspells[4] = {CARD_FIREBALL, CARD_POISON, CARD_LIGHTNING, CARD_ROCKET};
        for (int k = 0; k < 4; k++) {
            int cid = hspells[k];
            int s = find_hand_slot(me, cid);
            if (s >= 0 && me->elixir >= CARDS[cid].cost + 0.5f
                    && !(own_mask & (1ULL << cid))) {
                return 1 + s * GRID_CELLS + spell_tgt_cell;
            }
        }
    }

    // Main win-condition pushes when elixir >= 6.2 (or >= 8.5 for heavy beatdown).
    if (me->elixir >= 6.2f) {
        // 1. Heavy tanks behind King/Princess (row=1, col=tgt_col)
        static const int tanks[4] = {CARD_GOLEM, CARD_LAVA, CARD_GIANT, CARD_PEKKA};
        for (int k = 0; k < 4; k++) {
            int cid = tanks[k];
            int s = find_hand_slot(me, cid);
            if (s >= 0 && me->elixir >= fmaxf(CARDS[cid].cost + 1.0f, 8.5f)
                    && !(own_mask & (1ULL << cid))) {
                int a = try_play_bot_cell(env, owner, s, 1, tgt_col);
                if (a) {
                    return a;
                }
            }
        }
        // 2. Support behind our own tank already marching up-lane!
        if (tank_lcol >= 0) {
            static const int sups[13] = {CARD_BALLOON, CARD_WITCH, CARD_WIZARD, CARD_BABYDRAG,
                CARD_PRINCE, CARD_DPRINCE, CARD_MUSK, CARD_BOMBER, CARD_BARBS,
                CARD_MMINION, CARD_ARCHERS, CARD_VALK, CARD_MINIONS};
            for (int k = 0; k < 13; k++) {
                int cid = sups[k];
                int s = find_hand_slot(me, cid);
                if (s >= 0 && me->elixir >= CARDS[cid].cost
                        && !(own_mask & (1ULL << cid))) {
                    int a = try_play_bot_cell(env, owner, s, 11, tank_lcol);
                    if (a) {
                        return a;
                    }
                }
            }
        }
        // 3. Direct tower punishers: Goblin Barrel & Miner (exact tower row=25 / safe corner)!
        static const int direct[2] = {CARD_GBARREL, CARD_MINER};
        for (int k = 0; k < 2; k++) {
            int cid = direct[k];
            int s = find_hand_slot(me, cid);
            if (s >= 0 && me->elixir >= 5.5f && !(own_mask & (1ULL << cid))) {
                int row = (cid == CARD_GBARREL) ? 25 : 27;
                int a = try_play_bot_cell(env, owner, s, row, tgt_col);
                if (a) {
                    return a;
                }
            }
        }
        // 4. Bridge win-conditions: X-Bow (row=13), Hog/RG/Ram/WB/Princess (row=14)!
        int sig = find_hand_slot(me, CARD_IGOLEM);
        if (policy == BOT_META_PRO && sig >= 0 && me->elixir >= 6.8f
                && find_hand_slot(me, CARD_HOG) >= 0
                && !(own_mask & (1ULL << CARD_IGOLEM))) {
            int a = try_play_bot_cell(env, owner, sig, 14, tgt_col);
            if (a) {
                return a;
            }
        }
        static const int bridge[6] = {CARD_XBOW, CARD_HOG, CARD_RG, CARD_BRAM, CARD_WBREAK, CARD_PRINCESS};
        for (int k = 0; k < 6; k++) {
            int cid = bridge[k];
            int s = find_hand_slot(me, cid);
            if (s >= 0 && me->elixir >= CARDS[cid].cost + 0.5f
                    && !(own_mask & (1ULL << cid))) {
                int row = (cid == CARD_XBOW) ? 13 : 14;
                int a = try_play_bot_cell(env, owner, s, row, tgt_col);
                if (a) {
                    return a;
                }
            }
        }
        // 5. Disciplined 9.2+ elixir opening: cycle Skeletons behind King (row=0, col=8/9),
        // split Archers behind King (row=0, col=8/9), or cheapest non-spell safely in back!
        if (me->elixir >= 9.2f) {
            int split_col = tgt_left ? 8 : 9;
            int ssk = find_hand_slot(me, CARD_SKEL);
            if (ssk >= 0 && !(own_mask & (1ULL << CARD_SKEL))) {
                int a = try_play_bot_cell(env, owner, ssk, 0, split_col);
                if (a) {
                    return a;
                }
            }
            int sarc = find_hand_slot(me, CARD_ARCHERS);
            if (sarc >= 0 && !(own_mask & (1ULL << CARD_ARCHERS))) {
                int a = try_play_bot_cell(env, owner, sarc, 0, split_col);
                if (a) {
                    return a;
                }
            }
            int best_s = -1;
            float best_cost = 99.0f;
            for (int s = 0; s < HAND_N; s++) {
                int cid = me->deck[s];
                if ((CARDS[cid].flags & F_SPELL) && cid != CARD_LOG) {
                    continue;
                }
                if (CARDS[cid].cost < best_cost) {
                    best_cost = CARDS[cid].cost;
                    best_s = s;
                }
            }
            if (best_s >= 0) {
                int cid = me->deck[best_s];
                int row = (CARDS[cid].flags & F_BUILDING) ? 10 : 1;
                int col = (CARDS[cid].flags & F_BUILDING) ? split_col : tgt_col;
                int a = try_play_bot_cell(env, owner, best_s, row, col);
                if (a) {
                    return a;
                }
            }
        }
    }
    return 0;
}

// A randomly drawn deck: a procedural one with prob proc_deck_frac, else a meta deck.
static int rand_deck(Clash26* env) {
    float u = (float)(rand_r(&env->rng) % 10000u) / 10000.0f;
    if (u < env->proc_deck_frac) {
        return DECK_PROC;
    }
    return (int)(rand_r(&env->rng) % NUM_DECKS);
}

static int rand_hard_arch_deck(Clash26* env) {
    // 5 hardest competitive meta decks vs GIANTBEAT: PEKKABS(5), ARENAWITCH(13), ARENABAIT(11), XBOW30(2), LOGBAIT(1)
    static const int HARD[5] = { 5, 13, 11, 2, 1 };
    return HARD[rand_r(&env->rng) % 5u];
}

static void pick_match_decks(Clash26* env, int* d0, int* d1) {
    if (env->p0_deck >= 0 && env->p1_deck >= 0) {
        *d0 = env->p0_deck;
        *d1 = env->p1_deck;
        return;
    }
    if (env->p0_deck >= 0) {
        *d0 = env->p0_deck;
        *d1 = (env->p1_deck == -2) ? rand_hard_arch_deck(env) : rand_deck(env);
        return;
    }
    if (env->p1_deck >= 0) {
        *d0 = (env->p0_deck == -2) ? rand_hard_arch_deck(env) : rand_deck(env);
        *d1 = env->p1_deck;
        return;
    }
    // Both -1: symmetric General+focus self-play with configurable hog26_bias; focus_side
    // pins which side gets the focus deck (-1: either).
    float u = (float)(rand_r(&env->rng) % 10000u) / 10000.0f;
    if (u < env->hog26_bias) {
        int other = rand_deck(env);
        if (env->opp_mix) {
            // Our deck vs everything: 15% mirror, 30% counters, 35% random, 20% meta decks.
            unsigned int r = rand_r(&env->rng) % 100u;
            other = (r < 15u) ? env->focus_deck
                : (r < 45u) ? DECK_COUNTER
                : (r < 80u) ? DECK_PROC
                : (int)(rand_r(&env->rng) % NUM_DECKS);
        }
        int side = env->focus_side >= 0 ? env->focus_side : (int)(rand_r(&env->rng) & 1u);
        if (side == 0) {
            *d0 = env->focus_deck;
            *d1 = other;
        } else {
            *d0 = other;
            *d1 = env->focus_deck;
        }
    } else {
        *d0 = rand_deck(env);
        *d1 = rand_deck(env);
    }
}

static void pick_match_levels(Clash26* env, int d0, int d1, int* l0, int* l1) {
    if (env->p0_level == -3 && env->p1_level == -3) {
        // Symmetrized asymmetric-level self-play: whichever side holds focus_deck
        // plays the exact Lv 1-5 underdog profile (-1) vs overleveled Lv 4-8 (-2)!
        // Non-focus matches play Lv 4-8 vs Lv 4-8 so the enemy side masters all 40 cards.
        // The non-focus side uses focus_opp_level (-2 overleveled, -4 randomized around
        // the user's levels).
        int opp = env->focus_opp_level;
        if (d0 == env->focus_deck && d1 != env->focus_deck) {
            *l0 = -1;
            *l1 = opp;
        } else if (d1 == env->focus_deck && d0 != env->focus_deck) {
            *l0 = opp;
            *l1 = -1;
        } else if (d0 == env->focus_deck && d1 == env->focus_deck) {
            int side = env->focus_side >= 0 ? env->focus_side : (int)(rand_r(&env->rng) & 1u);
            *l0 = (side == 0) ? -1 : opp;
            *l1 = (side == 0) ? opp : -1;
        } else {
            *l0 = opp;
            *l1 = opp;
        }
        return;
    }
    *l0 = env->p0_level;
    *l1 = env->p1_level;
}

// ---------------------------------------------------------------- scenario starts
// Matches start from a sampled situation instead of the opening, mixed every episode with
// normal starts so nothing is forgotten. Which scenario is drawn adapts per env: weight =
// 0.25 + (1 - EMA score of the focus side in it), so situations it loses come up more often
// while every one keeps at least a quarter of the weight of the hardest.
static inline float c26_frand(Clash26* env) {
    return (float)(rand_r(&env->rng) % 100000u) / 100000.0f;
}

static void c26_card_to_back(Side* s, int cid) {
    for (int i = 0; i < DECK_N; i++) {
        if (s->deck[i] == cid) {
            for (int j = i; j < DECK_N - 1; j++) {
                s->deck[j] = s->deck[j + 1];
            }
            s->deck[DECK_N - 1] = (int8_t)cid;
            s->played_mask[cid] = 1;
            return;
        }
    }
}

static void c26_ready_side_units(Clash26* env, int owner) {
    for (int i = 0; i < env->units_hi; i++) {
        Unit* u = &env->units[i];
        if (u->alive && u->owner == owner && u->deploy_timer > 0.0f && u->fuse <= 0.0f) {
            u->deploy_timer = 0.0f;
        }
    }
}

// Move `cid` into `s`'s 4-card hand (deck[0..3]) if it is currently in the cycle queue.
static void c26_scen_to_hand(Clash26* env, Side* s, int cid) {
    for (int i = HAND_N; i < DECK_N; i++) {
        if (s->deck[i] == cid) {
            int h = (int)(rand_r(&env->rng) % HAND_N);
            s->deck[i] = s->deck[h];
            s->deck[h] = (int8_t)cid;
            return;
        }
    }
}

// Mark `cid` as just played by `actor`: send it to the back of `actor`'s cycle and update
// the opponent's FAIR cycle tracker (`opp_revealed = 1`, `opp_cycle_dist = 4`).
static void c26_scen_mark_played(Clash26* env, int actor, int cid) {
    if (cid < 0 || cid >= NUM_CARDS) {
        return;
    }
    c26_card_to_back(&env->sides[actor], cid);
    Side* obs_side = &env->sides[1 - actor];
    for (int c = 0; c < NUM_CARDS; c++) {
        if (obs_side->opp_cycle_dist[c] > 0) {
            obs_side->opp_cycle_dist[c] -= 1;
        }
    }
    if (!obs_side->opp_revealed[cid]) {
        obs_side->opp_revealed[cid] = 1;
        if (obs_side->opp_rev_cnt < DECK_N) {
            obs_side->opp_rev_cnt += 1;
        }
    }
    obs_side->opp_cycle_dist[cid] = 4;
}

// Spawn a card for `owner` at ego (ex, ey), already deployed, and send it to the back of the
// cycle (it was "just played").
static void c26_scen_place(Clash26* env, int owner, int cid, float ex, float ey) {
    float wx, wy, p0 = 0.0f, p1 = 0.0f;
    ego_to_world(owner, ex, ey, &wx, &wy);
    execute_card_spawn(env, owner, cid, wx, wy, &p0, &p1);
    c26_ready_side_units(env, owner);
    c26_card_to_back(&env->sides[owner], cid);
}

// c26_scen_place, then the units it created keep only `frac` of their HP and shield.
static void c26_scen_place_hp(Clash26* env, int owner, int cid, float ex, float ey, float frac) {
    uint8_t was[MAX_UNITS];
    for (int u = 0; u < MAX_UNITS; u++) {
        was[u] = env->units[u].alive;
    }
    c26_scen_place(env, owner, cid, ex, ey);
    for (int u = 0; u < env->units_hi; u++) {
        Unit* un = &env->units[u];
        if (un->alive && !was[u]) {
            un->hp *= frac;
            un->shield *= frac;
        }
    }
}

static int c26_is_troop_card(int cid) {
    return !(CARDS[cid].flags & (F_SPELL | F_BUILDING)) && !CARD_EXT[cid].champion
        && CARD_EXT[cid].kind != CK_MIRROR;
}

static int c26_bait_pair_matches(int punish, int counter) {
    const CardSpec* cp = &CARDS[punish];
    const CardSpec* cc = &CARDS[counter];
    // 1. Air swarms / air punish (Minions, Minion Horde, Bats): countered by air-hitting spells.
    if (punish == CARD_MINIONS || punish == CARD_MINION_HORDE || punish == CARD_BATS) {
        return (counter == CARD_ARROWS || counter == CARD_ZAP || counter == CARD_GIANT_SNOWBALL
            || counter == CARD_FIREBALL || counter == CARD_POISON || counter == CARD_TORNADO
            || ((cc->flags & (F_SPELL | F_ATK_AIR)) == (F_SPELL | F_ATK_AIR) && cc->cost <= 4.0f));
    }
    // 2. Ground spell-bait (Goblin Barrel, Gob Gang, Skarmy, Princess, Wall Breakers, swarms).
    if (punish == CARD_GBARREL || punish == CARD_GGANG || punish == CARD_SKARMY
            || punish == CARD_PRINCESS || punish == CARD_WBREAK
            || (!(cp->flags & (F_SPELL | F_BUILDING | F_AIR)) && cp->count >= 3 && cp->cost >= 2.0f)) {
        return (counter == CARD_LOG || counter == CARD_ARROWS || counter == CARD_ZAP
            || counter == CARD_GIANT_SNOWBALL || counter == CARD_FIREBALL || counter == CARD_POISON
            || ((cc->flags & F_SPELL) && cc->cost <= 4.0f));
    }
    // 3. Building-targeters (Giant, Hog, Balloon, RG, Ram, Golem): countered by buildings or heavy tank killers.
    if ((cp->flags & F_TGT_BLDG) && c26_is_troop_card(punish)) {
        return ((cc->flags & F_BUILDING)
            || counter == CARD_PEKKA || counter == CARD_MPEKKA || counter == CARD_BARBS
            || counter == CARD_SKARMY || counter == CARD_TORNADO);
    }
    // 4. Ranged support glass cannons (Musketeer, Wizard, Witch, Archers): countered by medium/heavy spells.
    if ((cp->flags & F_RANGED) && c26_is_troop_card(punish) && cp->cost >= 3.0f && cp->hp < 1200.0f) {
        return (counter == CARD_FIREBALL || counter == CARD_POISON
            || counter == CARD_LIGHTNING || counter == CARD_ROCKET);
    }
    return 0;
}

static void c26_kill_tower(Clash26* env, int victim, int t) {
    Tower* tw = &env->sides[victim].towers[t];
    if (!tw->alive) {
        return;
    }
    tw->hp = 0.0f;
    tw->alive = 0;
    env->sides[1 - victim].crowns += 1;
    env->sides[victim].towers[TOWER_KING].active = 1;
}

// Push archetypes for the push scenario (front to back, -1 ends a row).
#define C26_N_PUSH_ARCH 14
static const int8_t C26_PUSH_ARCH[C26_N_PUSH_ARCH][4] = {
    {CARD_HOG, CARD_MUSK, CARD_ISPIRIT, -1},
    {CARD_HOG, CARD_IGOLEM, CARD_SKEL, -1},
    {CARD_BALLOON, CARD_LUMBERJACK, -1, -1},
    {CARD_GOLEM, CARD_NIGHT_WITCH, CARD_BABYDRAG, -1},
    {CARD_LAVA, CARD_BALLOON, CARD_MMINION, -1},
    {CARD_GIANT, CARD_MUSK, CARD_MINIONS, -1},
    {CARD_RG, CARD_DART_GOBLIN, -1, -1},
    {CARD_PEKKA, CARD_RAM_RIDER, CARD_ELECTRO_WIZARD, -1},
    {CARD_ELITE_BARBARIANS, CARD_GOBLINS, -1, -1},
    {CARD_GOBLIN_GIANT, CARD_SPARKY, -1, -1},
    {CARD_ELECTRO_GIANT, CARD_BOWLER, -1, -1},
    {CARD_GIANT_SKELETON, CARD_WITCH, -1, -1},
    {CARD_ROYAL_HOGS, CARD_FIRECRACKER, -1, -1},
    {CARD_MEGA_KNIGHT, CARD_BANDIT, CARD_BATS, -1},
};

static int c26_pick_scenario(Clash26* env) {
    float w[C26_N_SCEN], tot = 0.0f;
    for (int k = 1; k < C26_N_SCEN; k++) {
        w[k] = 0.25f + (1.0f - env->scen_score[k]);
        tot += w[k];
    }
    float u = c26_frand(env) * tot;
    for (int k = 1; k < C26_N_SCEN; k++) {
        u -= w[k];
        if (u <= 0.0f) {
            return k;
        }
    }
    return C26_N_SCEN - 1;
}

static void c26_apply_scenario(Clash26* env) {
    env->scen_type = 0;
    if (env->scen_force <= 0
            && (env->scenario_frac <= 0.0f || c26_frand(env) >= env->scenario_frac)) {
        return;
    }
    int k = env->scen_force > 0 ? env->scen_force : c26_pick_scenario(env);
    env->scen_type = k;
    int a = env->scen_side >= 0 ? env->scen_side : (int)(rand_r(&env->rng) & 1u);   // the side the scenario is "about"
    int d = 1 - a;
    Side* sa = &env->sides[a];
    Side* sd = &env->sides[d];
    if (k == 1) {
        // A push already at the bridge: the tank in front, support behind, defender short.
        // Half the time it is built from a's own cycle; otherwise it is a common push
        // archetype from the whole card pool (Hog, Balloon, Golem beatdown, Lava, Royal
        // Giant, Elite Barbarians...), sometimes split over both lanes.
        float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
        int placed = 0;
        float ey = 14.0f;
        int from_deck = c26_frand(env) >= 0.5f;
        if (!from_deck) {
            const int8_t* arch = C26_PUSH_ARCH[rand_r(&env->rng) % C26_N_PUSH_ARCH];
            int split = c26_frand(env) < 0.25f;
            float ey2 = 14.0f;
            for (int i = 0; i < 4 && arch[i] >= 0; i++) {
                int other = split && i > 0 && (i & 1);
                float lx = other ? ARENA_W - lane : lane;
                float* y = other ? &ey2 : &ey;
                c26_scen_place(env, a, arch[i], lx + (c26_frand(env) - 0.5f) * 1.5f, *y);
                *y -= 1.2f + c26_frand(env);
                placed++;
            }
        }
        for (int i = 0; from_deck && i < DECK_N && placed < 4; i++) {
            int cid = sa->deck[(i + 4) % DECK_N];   // cards from the whole cycle
            if (!c26_is_troop_card(cid)) {
                continue;
            }
            if (placed >= 2 && c26_frand(env) < 0.4f) {
                break;
            }
            c26_scen_place(env, a, cid, lane + (c26_frand(env) - 0.5f) * 1.5f, ey);
            ey -= 1.2f + c26_frand(env);
            placed++;
        }
        if (c26_frand(env) < 0.4f) {     // sometimes the defender has a troop out already
            for (int i = 0; i < DECK_N; i++) {
                int cid = sd->deck[(i + 4) % DECK_N];
                if (c26_is_troop_card(cid)) {
                    c26_scen_place(env, d, cid, ARENA_W - lane, 6.0f + 3.0f * c26_frand(env));
                    break;
                }
            }
        }
        sa->elixir = 1.0f + 3.0f * c26_frand(env);
        sd->elixir = 3.0f + 6.0f * c26_frand(env);
    } else if (k == 2) {
        // Damaged towers, sometimes one already down on either side.
        for (int s2 = 0; s2 < 2; s2++) {
            for (int t = 0; t < 2; t++) {
                Tower* tw = &env->sides[s2].towers[t];
                if (c26_frand(env) < 0.6f) {
                    tw->hp = tw->max_hp * (0.2f + 0.8f * c26_frand(env));
                }
            }
        }
        if (c26_frand(env) < 0.5f) {
            c26_kill_tower(env, a, (int)(rand_r(&env->rng) & 1u));
            if (c26_frand(env) < 0.35f) {
                c26_kill_tower(env, d, (int)(rand_r(&env->rng) & 1u));
            }
        }
        for (int s2 = 0; s2 < 2; s2++) {
            Tower* kt = &env->sides[s2].towers[TOWER_KING];
            if (kt->active && c26_frand(env) < 0.5f) {
                kt->hp = kt->max_hp * (0.5f + 0.5f * c26_frand(env));
            }
        }
        env->match_time = 150.0f * c26_frand(env);
    } else if (k == 3) {
        // Closing seconds of regulation, possibly a crown up or down.
        env->match_time = 150.0f + 28.0f * c26_frand(env);
        if (c26_frand(env) < 0.5f) {
            c26_kill_tower(env, a, (int)(rand_r(&env->rng) & 1u));
        }
        for (int s2 = 0; s2 < 2; s2++) {
            for (int t = 0; t < 2; t++) {
                Tower* tw = &env->sides[s2].towers[t];
                if (tw->alive && c26_frand(env) < 0.6f) {
                    tw->hp = tw->max_hp * (0.15f + 0.85f * c26_frand(env));
                }
            }
        }
    } else if (k == 4) {
        // Overtime with level crowns: either none down, or one each.
        env->match_time = 180.0f + 105.0f * c26_frand(env);
        if (c26_frand(env) < 0.4f) {
            c26_kill_tower(env, a, (int)(rand_r(&env->rng) & 1u));
            c26_kill_tower(env, d, (int)(rand_r(&env->rng) & 1u));
        }
        for (int s2 = 0; s2 < 2; s2++) {
            for (int t = 0; t < 2; t++) {
                Tower* tw = &env->sides[s2].towers[t];
                if (tw->alive && c26_frand(env) < 0.7f) {
                    tw->hp = tw->max_hp * (0.1f + 0.9f * c26_frand(env));
                }
            }
        }
    } else if (k == 5) {
        // Lopsided elixir: one side just over-committed.
        sa->elixir = 2.0f * c26_frand(env);
        sd->elixir = 8.0f + 2.0f * c26_frand(env);
        env->match_time = 170.0f * c26_frand(env);
    } else if (k == 6) {
        // A clump of `a`'s troops; `d` holds a damage spell and the elixir for it.
        int spell = -1;
        for (int i = 0; i < DECK_N; i++) {
            if (c26_spell_valued(sd->deck[i]) && sd->deck[i] != CARD_LOG) {
                spell = sd->deck[i];
                break;
            }
        }
        if (spell < 0) {
            env->scen_type = 0;
            return;
        }
        // Clump either around a's own princess tower (troops + tower in one spell) or
        // walking into d's half.
        int near_tower = c26_frand(env) < 0.5f;
        float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
        float cx = lane + (c26_frand(env) - 0.5f) * 2.0f;
        float cy = near_tower ? 8.0f + 1.5f * c26_frand(env) : 13.0f + 2.0f * c26_frand(env);
        int placed = 0;
        for (int i = 0; i < DECK_N && placed < 3; i++) {
            int cid = sa->deck[(i + 2) % DECK_N];
            if (!c26_is_troop_card(cid) || CARDS[cid].hp > 2500.0f) {
                continue;
            }
            float ang = 6.2831853f * (float)placed / 3.0f;
            c26_scen_place(env, a, cid, cx + 0.8f * cosf(ang), cy + 0.6f * sinf(ang));
            placed++;
        }
        if (placed < 2) {
            env->scen_type = 0;
            return;
        }
        // The spell is in d's hand with enough elixir.
        for (int i = 4; i < DECK_N; i++) {
            if (sd->deck[i] == spell) {
                int h = (int)(rand_r(&env->rng) % HAND_N);
                sd->deck[i] = sd->deck[h];
                sd->deck[h] = (int8_t)spell;
            }
        }
        sd->elixir = fminf(MAX_ELIXIR, CARDS[spell].cost + 3.0f * c26_frand(env));
        sa->elixir = 3.0f * c26_frand(env);
    } else if (k == 7) {
        // Counterpush: `a` just defended. One or two of its defenders are left with part of
        // their HP near its princess tower, its tank / win condition is in hand with the
        // elixir to play it, and `d` spent its elixir on the push that failed (sometimes a
        // damaged remnant of it is still there).
        float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
        int tank = -1;
        float tank_hp = 0.0f;
        for (int i = 0; i < DECK_N; i++) {
            int cid = sa->deck[i];
            if (!c26_is_troop_card(cid)) {
                continue;
            }
            float w = CARDS[cid].hp * ((CARDS[cid].flags & F_TGT_BLDG) ? 2.0f : 1.0f);
            if (w > tank_hp) {
                tank_hp = w;
                tank = cid;
            }
        }
        int placed = 0;
        int want = 1 + (c26_frand(env) < 0.6f);
        for (int i = 0; i < DECK_N && placed < want; i++) {
            int cid = sa->deck[(i + 2) % DECK_N];
            if (cid == tank || !c26_is_troop_card(cid) || (CARDS[cid].flags & F_TGT_BLDG)) {
                continue;
            }
            float ex = lane + (c26_frand(env) - 0.5f) * 2.0f;
            float ey = 6.0f + 4.0f * c26_frand(env);
            c26_scen_place_hp(env, a, cid, ex, ey, 0.35f + 0.55f * c26_frand(env));
            placed++;
        }
        if (tank < 0 || placed == 0) {
            env->scen_type = 0;
            return;
        }
        for (int i = HAND_N; i < DECK_N; i++) {
            if (sa->deck[i] == tank) {
                int h = (int)(rand_r(&env->rng) % HAND_N);
                sa->deck[i] = sa->deck[h];
                sa->deck[h] = (int8_t)tank;
            }
        }
        sa->elixir = fminf(MAX_ELIXIR, fmaxf(CARDS[tank].cost, 5.0f) + 3.0f * c26_frand(env));
        sd->elixir = 3.0f * c26_frand(env);
        if (c26_frand(env) < 0.4f) {     // a damaged remnant of d's push in a's half
            for (int i = 0; i < DECK_N; i++) {
                int cid = sd->deck[(i + 4) % DECK_N];
                if (!c26_is_troop_card(cid) || CARDS[cid].cost > 4) {
                    continue;
                }
                float ey = ARENA_H - 9.0f - 3.0f * c26_frand(env);
                c26_scen_place_hp(env, d, cid, ARENA_W - lane, ey, 0.2f + 0.3f * c26_frand(env));
                break;
            }
        }
        // a's tower on that lane took some of the push; d's is often untouched.
        // lane is a's ego x; convert to world x so a==1 damages the same lane its defenders sit in.
        float wx_lane = (a == 0) ? lane : (ARENA_W - lane);
        int t_lane = (wx_lane < ARENA_W * 0.5f) ? TOWER_LEFT : TOWER_RIGHT;
        Tower* at = &sa->towers[t_lane];
        if (c26_frand(env) < 0.6f) {
            at->hp = at->max_hp * (0.4f + 0.6f * c26_frand(env));
        }
        env->match_time = 165.0f * c26_frand(env);
    } else if (k == C26_SCEN_BAIT) {
        // Bait / Counter-Out-of-Cycle Punish: `d` just spent a key counter spell or building
        // (e.g. Arrows on Archers, Log on Princess, Cannon/PEKKA out of cycle), so `counter`
        // sits at the very back of `d`'s cycle (visible in `a`'s fair tracker at dist=4),
        // while `a` holds the matching punish card in hand (e.g. Minions, Goblin Barrel,
        // Giant/Hog) with elixir ready to punish immediately.
        int pairs_p[32], pairs_c[32], np = 0;
        for (int i = 0; i < DECK_N && np < 32; i++) {
            int p_cid = sa->deck[i];
            for (int j = 0; j < DECK_N && np < 32; j++) {
                int c_cid = sd->deck[j];
                if (c26_bait_pair_matches(p_cid, c_cid)) {
                    pairs_p[np] = p_cid;
                    pairs_c[np] = c_cid;
                    np++;
                }
            }
        }
        if (np == 0) {
            env->scen_type = 0;
            return;
        }
        int pick = (int)(rand_r(&env->rng) % (unsigned)np);
        int punish = pairs_p[pick];
        int counter = pairs_c[pick];
        // Reveal 2-3 other cards of `d` first so `a`'s mid-game cycle tracker looks natural.
        int n_rev = 2 + (int)(rand_r(&env->rng) & 1u);
        for (int r = 0; r < n_rev; r++) {
            int oc = sd->deck[(r + 1) % DECK_N];
            if (oc != counter) {
                c26_scen_mark_played(env, d, oc);
            }
        }
        // `d` JUST spent `counter`: send to back of `d`'s cycle and mark dist=4 in `a`'s tracker.
        c26_scen_mark_played(env, d, counter);
        c26_scen_to_hand(env, sa, punish);
        // Optional live push/remnant (45%): damaged friendly tank/mini-tank crossing mid-lane
        // so the agent learns BOTH naked bridge punish (Barrel/Minions) and supported punish.
        if (c26_frand(env) < 0.45f) {
            int tank = -1;
            float best_hp = 0.0f;
            for (int i = 0; i < DECK_N; i++) {
                int cid = sa->deck[i];
                if (cid == punish || !c26_is_troop_card(cid) || CARDS[cid].hp < 1200.0f) {
                    continue;
                }
                if (CARDS[cid].hp > best_hp) {
                    best_hp = CARDS[cid].hp;
                    tank = cid;
                }
            }
            if (tank >= 0) {
                float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
                c26_scen_place_hp(env, a, tank, lane + (c26_frand(env) - 0.5f) * 1.5f,
                    12.5f + 3.0f * c26_frand(env), 0.45f + 0.40f * c26_frand(env));
                c26_scen_mark_played(env, a, tank);
            }
        }
        sa->elixir = fminf(MAX_ELIXIR,
            fmaxf(CARDS[punish].cost + 1.5f, 4.5f) + 3.5f * c26_frand(env));
        sd->elixir = c26_clamp(
            sa->elixir - CARDS[counter].cost + (c26_frand(env) - 0.5f) * 3.0f, 0.5f, 7.5f);
        env->match_time = 20.0f + 150.0f * c26_frand(env);
    } else if (k == C26_SCEN_PUNISH) {
        // Overcommit / Elixir-Advantage Punish: `d` just invested heavily (dropped an
        // expensive unit in the back) leaving `d` at 0.5-3.0 elixir, while `a` holds
        // 7.5-10.0 elixir (+5..+9 lead) and an offensive threat in hand to punish now.
        int heavy = -1;
        float best_cost = 0.0f;
        for (int i = 0; i < DECK_N; i++) {
            int cid = sd->deck[i];
            if (!c26_is_troop_card(cid)) {
                continue;
            }
            float w = CARDS[cid].cost + (CARDS[cid].hp > 2000.0f ? 2.0f : 0.0f);
            if (CARDS[cid].cost >= 3.0f && w > best_cost) {
                best_cost = w;
                heavy = cid;
            }
        }
        if (heavy < 0) {
            env->scen_type = 0;
            return;
        }
        float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
        c26_scen_place(env, d, heavy, lane + (c26_frand(env) - 0.5f) * 1.5f,
            2.5f + 2.5f * c26_frand(env));
        c26_scen_mark_played(env, d, heavy);
        // Put an offensive win-con / punish troop in `a`'s hand if available.
        int threat = -1;
        for (int i = 0; i < DECK_N; i++) {
            int cid = sa->deck[i];
            if ((CARDS[cid].flags & F_TGT_BLDG) || cid == CARD_GBARREL
                    || cid == CARD_MINIONS || cid == CARD_MINER) {
                threat = cid;
                if (CARDS[cid].flags & F_TGT_BLDG) {
                    break;
                }
            }
        }
        if (threat >= 0) {
            c26_scen_to_hand(env, sa, threat);
        }
        sd->elixir = 0.5f + 2.5f * c26_frand(env);
        sa->elixir = 7.5f + 2.5f * c26_frand(env);
        env->match_time = 25.0f + 145.0f * c26_frand(env);
    }
    // Beliefs about the opponent's elixir: roughly right after a visible situation.
    for (int s2 = 0; s2 < 2; s2++) {
        float e = env->sides[1 - s2].elixir;
        env->sides[s2].belief_elixir_lo = fmaxf(0.0f, e - 1.0f);
        env->sides[s2].belief_elixir_hi = fminf(MAX_ELIXIR, e + 1.0f);
    }
}

// End of a scenario match: update the focus side's EMA score for that scenario.
static void c26_scenario_result(Clash26* env, int outcome) {
    int k = env->scen_type;
    if (k <= 0 || k >= C26_N_SCEN) {
        return;
    }
    int fs = (env->sides[1].deck_id == env->focus_deck && env->sides[0].deck_id != env->focus_deck) ? 1 : 0;
    float sc = (outcome > 0) ? 1.0f : (outcome < 0 ? 0.0f : 0.5f);
    if (fs == 1) {
        sc = 1.0f - sc;
    }
    env->scen_score[k] = 0.95f * env->scen_score[k] + 0.05f * sc;
}

// ---------------------------------------------------------------- interaction drills
// A short episode (12-20 s) built around one interaction: a threat (any troop card of the
// 109, plus sometimes support from the attacker's deck) at the bridge, and a defender with a
// random hand of its own deck and random elixir (30% of the time 0-3: caught after spending).
// Both sides keep playing; at the end the defender scores by the elixir it traded minus the
// tower HP it lost (C26_DRILL_TOWER_VALUE = 20 elixir per princess tower, more than the 12 of
// the spell reward: a defence is judged first by the damage it lets through):
// s = sigmoid(value / 3), and
// the episode ends with a zero-sum terminal of 0.5 x (2s - 1). Threats the focus deck defends
// badly come up more often (EMA per threat card, weight 0.25 + (1 - score)). The time left in
// the drill is in the observation tail, so the value head knows the episode is short.
#define C26_DRILL_TERM 0.5f
#define C26_DRILL_TOWER_VALUE 20.0f

static int c26_focus_side(const Clash26* env) {
    int f0 = env->sides[0].deck_id == env->focus_deck;
    int f1 = env->sides[1].deck_id == env->focus_deck;
    return (f0 && !f1) ? 0 : ((f1 && !f0) ? 1 : -1);
}

static void c26_shuffle_deck(Clash26* env, Side* s) {
    for (int i = DECK_N - 1; i > 0; i--) {
        int j = (int)(rand_r(&env->rng) % (unsigned)(i + 1));
        int8_t t = s->deck[i];
        s->deck[i] = s->deck[j];
        s->deck[j] = t;
    }
}

static int c26_pick_threat(Clash26* env) {
    if (env->drill_force >= 0) {
        return env->drill_force;
    }
    float tot = 0.0f;
    for (int c = 0; c < NUM_CARDS; c++) {
        if (c26_is_troop_card(c)) {
            tot += 0.25f + (1.0f - env->drill_score[c]);
        }
    }
    float u = c26_frand(env) * tot;
    int last = CARD_GIANT;
    for (int c = 0; c < NUM_CARDS; c++) {
        if (!c26_is_troop_card(c)) {
            continue;
        }
        last = c;
        u -= 0.25f + (1.0f - env->drill_score[c]);
        if (u <= 0.0f) {
            return c;
        }
    }
    return last;
}

// Drill equity: banked elixir in full, what is on the board (units, pending plays) at
// drill_board of its value. Elixir in hand answers anything; a troop on the board is
// committed, so a defence that leaves 9 elixir of troops behind is not as good as one that
// spent 3 and kept 6.
static float c26_drill_equity(const Clash26* env, int side) {
    float e = env->sides[side].elixir;
    return e + env->drill_board * (side_resource_equity(env, side) - e);
}

static float c26_drill_lead(const Clash26* env) {
    int d = env->drill_def;
    return c26_drill_equity(env, d) - c26_drill_equity(env, 1 - d);
}

// Where a drill threat is deployed (attacker's ego y): before the river (RIVER_Y0 = 15), as a
// player deploys at the bridge, so the defender sees it come. Threats spawned up to y 18.5
// (over the river) made Royal Giant cost 45% of a tower instead of 27% (h2h H2H_SPLIT,
// 2026-11-29). Heavy cards (7+ elixir) and heavy air (5+ elixir) start further back, as they
// are usually played behind.
static float c26_drill_spawn_y(Clash26* env, int cid) {
    int heavy = CARDS[cid].cost >= 7.0f || ((CARDS[cid].flags & F_AIR) && CARDS[cid].cost >= 5.0f);
    return heavy ? 9.0f + 5.0f * c26_frand(env) : 11.0f + 3.5f * c26_frand(env);
}

// Extra drill time for a threat deployed at ego y: the walk to y 16 (where the old spawns
// were on average), so the contact part of the drill keeps its length (Golem ~6 s).
static float c26_drill_travel(int cid, float ey) {
    return fmaxf(0.0f, 16.0f - ey) / fmaxf(0.5f, CARDS[cid].speed);
}

// Second wave: another threat for the attacker, half the time in the other lane. Its units
// are free, so the drill baseline and the trade potential absorb them (no reward for the
// spawn itself); what counts is how much of it the defender can still stop.
static void c26_drill_wave2(Clash26* env) {
    int a = 1 - env->drill_def;
    float before = c26_drill_lead(env);
    int k = c26_pick_threat(env);
    float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
    float ey = c26_drill_spawn_y(env, k);
    c26_scen_place(env, a, k, lane + (c26_frand(env) - 0.5f) * 2.0f, ey);
    env->drill_end += c26_drill_travel(k, ey);
    env->drill_eq0 += c26_drill_lead(env) - before;
    env->last_trade = c26_trade_potential(env);
    env->drill_wave2_t = 0.0f;
}

static void c26_apply_drill(Clash26* env) {
    int fs = c26_focus_side(env);
    int d;
    if (env->drill_side >= 0) {
        d = env->drill_side;
    } else if (fs >= 0) {
        d = (c26_frand(env) < 0.75f) ? fs : 1 - fs;
    } else {
        d = (int)(rand_r(&env->rng) & 1u);
    }
    int a = 1 - d;
    Side* sa = &env->sides[a];
    Side* sd = &env->sides[d];
    c26_shuffle_deck(env, sa);
    c26_shuffle_deck(env, sd);
    env->match_time = 170.0f * c26_frand(env);
    int threat = c26_pick_threat(env);
    float lane = (rand_r(&env->rng) & 1u) ? 3.5f : 14.5f;
    float ey = c26_drill_spawn_y(env, threat);
    float ey0 = ey;
    c26_scen_place(env, a, threat, lane + (c26_frand(env) - 0.5f) * 2.0f, ey);
    if (env->drill_force < 0 && c26_frand(env) < 0.5f) {
        int want = 1 + (c26_frand(env) < 0.4f), placed = 0;
        for (int i = 0; i < DECK_N && placed < want; i++) {
            int cid = sa->deck[i];
            if (cid == threat || !c26_is_troop_card(cid) || CARDS[cid].cost > 5) {
                continue;
            }
            ey -= 1.5f + 1.5f * c26_frand(env);
            c26_scen_place(env, a, cid, lane + (c26_frand(env) - 0.5f) * 2.0f, ey);
            placed++;
        }
    }
    float cov_p = (env->drill_covered_frac > 0.0f) ? env->drill_covered_frac : 0.25f;
    if (c26_frand(env) < cov_p) {        // a defender troop already out near its tower
        int covered_zero = (env->drill_covered_frac > 0.251f && env->drill_force < 0
            && c26_frand(env) < 0.50f);
        if (covered_zero) {
            // Trim incoming threat HP (40%..75%) so existing defender + tower can cleanly handle it
            // at 0 extra elixir if the policy avoids over-defending.
            for (int ui = 0; ui < env->units_hi; ui++) {
                Unit* u = &env->units[ui];
                if (u->alive && u->owner == a) {
                    float f = 0.40f + 0.35f * c26_frand(env);
                    u->hp = fmaxf(1.0f, u->hp * f);
                    u->shield *= f;
                }
            }
        }
        int picked = -1;
        for (int pass = 0; pass < 2 && picked < 0; pass++) {
            int off = (int)(rand_r(&env->rng) % DECK_N);
            for (int i = 0; i < DECK_N; i++) {
                int cid = sd->deck[(i + off) % DECK_N];
                if (!c26_is_troop_card(cid) || CARDS[cid].cost > 5) {
                    continue;
                }
                if (pass == 0 && (CARDS[cid].flags & F_TGT_BLDG)) {
                    continue;
                }
                picked = cid;
                break;
            }
        }
        if (picked >= 0) {
            float hp_f = covered_zero ? (0.75f + 0.25f * c26_frand(env))
                                      : (0.4f + 0.6f * c26_frand(env));
            float def_y = covered_zero ? (5.5f + 3.0f * c26_frand(env))
                                       : (4.0f + 5.0f * c26_frand(env));
            c26_scen_place_hp(env, d, picked, ARENA_W - lane + (c26_frand(env) - 0.5f) * 3.0f,
                def_y, hp_f);
        }
    }
    sd->elixir = (c26_frand(env) < 0.3f) ? 3.0f * c26_frand(env) : 3.0f + 7.0f * c26_frand(env);
    sa->elixir = 7.0f * c26_frand(env);
    if (c26_frand(env) < 0.35f) {        // the defender's tower on that lane is damaged
        float wx = (a == 0) ? lane : ARENA_W - lane;
        int t = fabsf(sd->towers[0].x - wx) < fabsf(sd->towers[1].x - wx) ? 0 : 1;
        sd->towers[t].hp = sd->towers[t].max_hp * (0.4f + 0.6f * c26_frand(env));
    }
    for (int s2 = 0; s2 < 2; s2++) {
        float e = env->sides[1 - s2].elixir;
        env->sides[s2].belief_elixir_lo = fmaxf(0.0f, e - 1.0f);
        env->sides[s2].belief_elixir_hi = fminf(MAX_ELIXIR, e + 1.0f);
    }
    for (int t = 0; t < 3; t++) {
        env->drill_hp0[t] = sd->towers[t].hp;
    }
    env->drill_def = d;
    env->drill_threat = threat;
    env->drill_eq0 = c26_drill_lead(env);
    env->drill_end = env->match_time + 12.0f + 8.0f * c26_frand(env) + c26_drill_travel(threat, ey0);
    env->drill_wave2_t = 0.0f;
    env->drill_spent = 0.0f;
    if (env->drill_wave2 > 0.0f && c26_frand(env) < env->drill_wave2) {
        env->drill_wave2_t = env->match_time + 6.0f + 4.0f * c26_frand(env)
            + c26_drill_travel(threat, ey0);
        env->drill_end = env->drill_wave2_t + 10.0f + 5.0f * c26_frand(env);
    }
    env->scen_type = 0;
}

// Defender's drill score in [0, 1] (also kept for evaluation).
static float c26_drill_score(Clash26* env) {
    int d = env->drill_def;
    const Side* sd = &env->sides[d];
    float unit = sd->towers[TOWER_LEFT].max_hp;
    float dmg = 0.0f;
    for (int t = 0; t < 3; t++) {
        dmg += fmaxf(0.0f, env->drill_hp0[t] - sd->towers[t].hp) / unit;
    }
    float eq = c26_drill_lead(env) - env->drill_eq0;
    float value = eq - C26_DRILL_TOWER_VALUE * dmg;
    env->last_drill_dmg = dmg;
    env->last_drill_eq = eq;
    env->last_drill_s = 1.0f / (1.0f + expf(-value / 3.0f));
    env->last_drill_spent = env->drill_spent;
    return env->last_drill_s;
}

static float c26_mean_drill_score(const Clash26* env) {
    float sum = 0.0f;
    int n = 0;
    for (int c = 0; c < NUM_CARDS; c++) {
        if (c26_is_troop_card(c)) {
            sum += env->drill_score[c];
            n++;
        }
    }
    return n ? sum / (float)n : 0.5f;
}

static void reset_match(Clash26* env) {
    if (env->units_hi > 0) {
        memset(env->units, 0, (size_t)env->units_hi * sizeof(Unit));
        env->units_hi = 0;
    }
    env->n_projs = 0;
    env->n_logs = 0;
    env->n_zones = 0;
    env->n_pending = 0;
    env->next_log_id = 0;
    env->match_time = 0.0f;
    env->tick = 0;
    env->invalids = 0;
    env->bot_pref_lane = (int)(rand_r(&env->rng) & 1u);
    env->episode_return[0] = 0.0f;
    env->episode_return[1] = 0.0f;
    int d0 = 0;
    int d1 = 0;
    pick_match_decks(env, &d0, &d1);
    int l0 = 11;
    int l1 = 11;
    pick_match_levels(env, d0, d1, &l0, &l1);
    if (env->bot_policy < 0) {
        // Mixed curriculum: 10% RND, 20% SPAM, 30% DEF, 40% META-PRO.
        unsigned int r = rand_r(&env->rng) % 10u;
        if (r == 0u) {
            env->active_bot_policy = BOT_RANDOM;
        } else if (r <= 2u) {
            env->active_bot_policy = BOT_BRIDGE_SPAM;
        } else if (r <= 5u) {
            env->active_bot_policy = BOT_DEFENSIVE;
        } else {
            env->active_bot_policy = BOT_META_PRO;
        }
    } else {
        env->active_bot_policy = env->bot_policy;
    }
    init_side_level(env, 0, d0, l0);
    init_side_level(env, 1, d1, l1);
    for (int sd = 0; sd < 2; sd++) {
        float u = (float)(rand_r(&env->rng) % 10000u) / 10000.0f;
        env->side_delay[sd] = env->deploy_delay_min
            + u * (env->deploy_delay_max - env->deploy_delay_min);
        env->mirror_x[sd] = (env->mirror_aug && !env->client && sd < env->num_agents)
            ? (int)(rand_r(&env->rng) & 1u) : 0;
    }
    env->drill_end = 0.0f;
    if (env->drill_force >= 0 || (env->drill_frac > 0.0f && c26_frand(env) < env->drill_frac)) {
        c26_apply_drill(env);
    } else {
        c26_apply_scenario(env);
    }
    env->last_potential[0] = state_potential(env, 0);
    env->last_potential[1] = state_potential(env, 1);
    env->last_trade = c26_trade_potential(env);
    env->trade_sum0 = 0.0f;
    env->s0_spell_casts = 0;
    env->s0_spell_whiffs = 0;
    env->s0_spell_net = 0.0f;
    if (env->client) {
        env->client->pending_action = -1;
        memset(env->client->fx_t, 0, sizeof(env->client->fx_t));
    }
}

void puf_reset(Clash26* env) {
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].rewards[0] = 0.0f;
        env->agents[i].terminals[0] = 0.0f;
    }
    reset_match(env);
    sync_obs_and_masks(env);
}

static float total_tower_hp(const Side* s) {
    return s->towers[0].hp + s->towers[1].hp + s->towers[2].hp;
}

static float lowest_alive_tower_hp(const Side* s) {
    float lo = 1e9f;
    for (int t = 0; t < 3; t++) {
        if (s->towers[t].alive && s->towers[t].hp < lo) {
            lo = s->towers[t].hp;
        }
    }
    return lo;
}

static void end_match(Clash26* env, int outcome, float pen0, float pen1) {
    float term0 = (outcome > 0) ? 1.0f : ((outcome < 0) ? -1.0f : 0.0f);
    float term1 = -term0;
    float sh0 = PBRS_BETA * (0.0f - env->last_potential[0]);
    float sh1 = PBRS_BETA * (0.0f - env->last_potential[1]);
    float trade = env->combat_trade_scale * env->sides[0].combat_trade;
    env->sides[0].combat_trade = 0.0f;
    env->sides[1].combat_trade = 0.0f;
    float anti = 0.5f * ((term0 + sh0) - (term1 + sh1)) + trade;
    anti += env->trade_value_scale * (0.0f - env->last_trade);

    env->agents[0].rewards[0] = anti + pen0;
    env->episode_return[0] += anti + pen0;
    if (env->num_agents == 2) {
        env->agents[1].rewards[0] = -anti + pen1;
        env->episode_return[1] += -anti + pen1;
    }

    c26_scenario_result(env, outcome);
    float s0_score = (outcome > 0) ? 1.0f : (outcome < 0) ? 0.0f : 0.5f;
    env->log.policy_0_score += s0_score * env->num_agents;
    env->log.policy_1_score += (1.0f - s0_score) * env->num_agents;
    if (outcome == 0) {
        env->log.draw_rate += env->num_agents;
    }
    if (env->tag > 0) {
        env->boundary_reached = 1;
    }
    env->log.perf += s0_score * env->num_agents;
    env->log.score += (float)(env->sides[0].crowns - env->sides[1].crowns) * env->num_agents;
    env->log.crowns_0 += (float)env->sides[0].crowns * env->num_agents;
    env->log.crowns_1 += (float)env->sides[1].crowns * env->num_agents;
    env->log.cards_played += (float)(env->sides[0].cards_played + env->sides[1].cards_played)
        * 0.5f * env->num_agents;
    env->log.invalids += (float)env->invalids * env->num_agents;
    env->log.trade_0 += env->trade_sum0 * env->num_agents;
    env->log.scen_push += env->scen_score[C26_SCEN_PUSH] * env->num_agents;
    env->log.scen_counter += env->scen_score[C26_SCEN_COUNTER] * env->num_agents;
    env->log.drill_def += c26_mean_drill_score(env) * env->num_agents;
    env->log.spell_casts += (float)env->s0_spell_casts * env->num_agents;
    env->log.spell_whiffs += (float)env->s0_spell_whiffs * env->num_agents;
    env->log.spell_net += env->s0_spell_net * env->num_agents;
    env->log.drill_s += env->drill_s_ema * env->num_agents;
    env->log.drill_spent += env->drill_spent_ema * env->num_agents;

    for (int i = 0; i < env->num_agents; i++) {
        env->log.episode_return += env->episode_return[i];
        env->log.episode_length += (float)env->tick;
        env->log.n += 1.0f;
        env->agents[i].terminals[0] = 1.0f;
    }

    reset_match(env);
    sync_obs_and_masks(env);
}

// End of a drill: zero-sum terminal from the defender's score, PBRS potentials back to 0,
// the threat's EMA updated when the focus deck defended. Not counted in the match log.
static void c26_end_drill(Clash26* env, float pen0, float pen1) {
    int d = env->drill_def;
    float sd = c26_drill_score(env);
    float s0 = (d == 0) ? sd : 1.0f - sd;
    float term0 = C26_DRILL_TERM * (2.0f * s0 - 1.0f);
    float sh0 = PBRS_BETA * (0.0f - env->last_potential[0]);
    float sh1 = PBRS_BETA * (0.0f - env->last_potential[1]);
    float trade = env->combat_trade_scale * env->sides[0].combat_trade;
    env->sides[0].combat_trade = 0.0f;
    env->sides[1].combat_trade = 0.0f;
    float anti = 0.5f * ((term0 + sh0) - (-term0 + sh1)) + trade;
    anti += env->trade_value_scale * (0.0f - env->last_trade);
    env->agents[0].rewards[0] = anti + pen0;
    if (env->num_agents == 2) {
        env->agents[1].rewards[0] = -anti + pen1;
    }
    int fs = c26_focus_side(env);
    if (fs < 0 || fs == d) {
        int k = env->drill_threat;
        env->drill_score[k] = 0.97f * env->drill_score[k] + 0.03f * sd;
        env->drill_s_ema = 0.95f * env->drill_s_ema + 0.05f * sd;
        env->drill_spent_ema = 0.95f * env->drill_spent_ema + 0.05f * env->drill_spent;
    }
    env->drills_done++;
    if (env->tag > 0) {
        env->boundary_reached = 1;
    }
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].terminals[0] = 1.0f;
    }
    reset_match(env);
    sync_obs_and_masks(env);
}

static void apply_player_card_tile(Clash26* env, int owner, int card_act, int tile_act,
        float* penalty_p0, float* penalty_p1) {
    if (card_act == 0) {
        return;
    }
    if (card_act == CARD_ACT_ABILITY) {
        c26x_use_ability(env, owner, penalty_p0, penalty_p1);
        return;
    }
    if (card_act < 0 || card_act > HAND_N || tile_act < 0 || tile_act >= GRID_CELLS) {
        env->invalids += 1;
        return;
    }
    int slot = card_act - 1;
    int cell = c26_mirror_cell(tile_act, env->mirror_x[owner]);
    int cid = env->sides[owner].deck[slot];
    if (env->sides[owner].elixir + 1e-4f < c26_card_cost(&env->sides[owner], cid)
            || !cell_legal_for_card(env, owner, cid, cell)) {
        env->invalids += 1;
        return;
    }
    play_card(env, owner, slot, cell, penalty_p0, penalty_p1);
}

void puf_step(Clash26* env) {
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].rewards[0] = 0.0f;
        env->agents[i].terminals[0] = 0.0f;
    }

    int c_act[2] = {0, 0};
    int t_act[2] = {0, 0};
    c_act[0] = (int)env->agents[0].actions[0];
    t_act[0] = (int)env->agents[0].actions[1];
    if (env->client != NULL && (IsKeyDown(KEY_LEFT_SHIFT) || env->client->human_mode)) {
        int flat = (env->client->pending_action >= 0) ? env->client->pending_action : 0;
        env->client->pending_action = -1;
        if (flat == FLAT_ABILITY) {
            c_act[0] = CARD_ACT_ABILITY;
        } else if (flat > 0 && flat < NUM_ACTIONS) {
            c_act[0] = 1 + (flat - 1) / GRID_CELLS;
            t_act[0] = (flat - 1) % GRID_CELLS;
        } else {
            c_act[0] = 0;
            t_act[0] = 0;
        }
    }
    if (env->num_agents == 2) {
        c_act[1] = (int)env->agents[1].actions[0];
        t_act[1] = (int)env->agents[1].actions[1];
    } else {
        int flat = bot_action_for(env, 1);
        if (flat == FLAT_ABILITY) {
            c_act[1] = CARD_ACT_ABILITY;
        } else if (flat > 0 && flat < NUM_ACTIONS) {
            c_act[1] = 1 + (flat - 1) / GRID_CELLS;
            t_act[1] = (flat - 1) % GRID_CELLS;
        }
    }

    float pen0 = 0.0f;
    float pen1 = 0.0f;
    int first = (int)(rand_r(&env->rng) & 1u);
    apply_player_card_tile(env, first, c_act[first], t_act[first], &pen0, &pen1);
    apply_player_card_tile(env, 1 - first, c_act[1 - first], t_act[1 - first], &pen0, &pen1);

    for (int s = 0; s < SUBSTEPS; s++) {
        env->match_time += PHYS_DT;
        step_physics(env, PHYS_DT, &pen0, &pen1);
        if (!env->sides[0].towers[TOWER_KING].alive
                || !env->sides[1].towers[TOWER_KING].alive) {
            break;
        }
    }
    env->tick += 1;

    if (env->sides[0].overflow_timer > env->overflow_grace_sec + 1e-4f) {
        pen0 -= OVERFLOW_PENALTY_STEP;
    }
    if (env->sides[1].overflow_timer > env->overflow_grace_sec + 1e-4f) {
        pen1 -= OVERFLOW_PENALTY_STEP;
    }

    int c0 = env->sides[0].crowns;
    int c1 = env->sides[1].crowns;
    int done = 0;
    int outcome = 0;

    if (!env->sides[1].towers[TOWER_KING].alive && !env->sides[0].towers[TOWER_KING].alive) {
        done = 1;
        outcome = 0;
    } else if (!env->sides[1].towers[TOWER_KING].alive) {
        done = 1;
        outcome = 1;
    } else if (!env->sides[0].towers[TOWER_KING].alive) {
        done = 1;
        outcome = -1;
    } else if (env->match_time >= REG_TIME && c0 != c1) {
        done = 1;
        outcome = (c0 > c1) ? 1 : -1;
    } else if (env->match_time >= MAX_MATCH_TIME) {
        done = 1;
        float lo0 = lowest_alive_tower_hp(&env->sides[0]);
        float lo1 = lowest_alive_tower_hp(&env->sides[1]);
        if (fabsf(lo0 - lo1) > 1.0f) {
            outcome = (lo0 > lo1) ? 1 : -1;
        } else {
            float hp0 = total_tower_hp(&env->sides[0]);
            float hp1 = total_tower_hp(&env->sides[1]);
            if (fabsf(hp0 - hp1) > 1.0f) {
                outcome = (hp0 > hp1) ? 1 : -1;
            } else {
                outcome = 0;
            }
        }
    }

    if (done) {
        end_match(env, outcome, pen0, pen1);
        return;
    }
    if (env->drill_wave2_t > 0.0f && env->match_time >= env->drill_wave2_t) {
        c26_drill_wave2(env);
    }
    if (env->drill_end > 0.0f && env->match_time >= env->drill_end) {
        c26_end_drill(env, pen0, pen1);
        return;
    }

    float cur0 = state_potential(env, 0);
    float cur1 = state_potential(env, 1);
    float g = c26_pbrs_gamma(env);
    float sh0 = PBRS_BETA * (g * cur0 - env->last_potential[0]);
    float sh1 = PBRS_BETA * (g * cur1 - env->last_potential[1]);
    env->last_potential[0] = cur0;
    env->last_potential[1] = cur1;
    float trade = env->combat_trade_scale * env->sides[0].combat_trade;
    env->sides[0].combat_trade = 0.0f;
    env->sides[1].combat_trade = 0.0f;
    float anti = 0.5f * (sh0 - sh1) + trade;
    if (env->trade_value_scale > 0.0f) {
        float tp = c26_trade_potential(env);
        anti += env->trade_value_scale * (g * tp - env->last_trade);
        env->trade_sum0 += tp - env->last_trade;
        env->last_trade = tp;
    }

    env->agents[0].rewards[0] = anti + pen0;
    env->episode_return[0] += anti + pen0;
    if (env->num_agents == 2) {
        env->agents[1].rewards[0] = -anti + pen1;
        env->episode_return[1] += -anti + pen1;
    }
    sync_obs_and_masks(env);
}

// --- Raylib 2D Multi-Deck Renderer + Interactive Controls ---
static inline int wx_to_px(const Client* cl, float wx) {
    return cl->arena_x + (int)(wx * cl->tile_px);
}

static inline int wy_to_px(const Client* cl, float wy) {
    return cl->arena_y + (int)((ARENA_H - wy) * cl->tile_px);
}

static Color card_color(int cid) {
    const CardSpec* cs = &CARDS[cid];
    if (cid == CARD_FIREBALL || cid == CARD_ROCKET) {
        return (Color){255, 118, 36, 255};
    }
    if (cid == CARD_POISON) {
        return (Color){116, 212, 74, 255};
    }
    if (cid == CARD_ZAP || cid == CARD_LIGHTNING || cid == CARD_TESLA) {
        return (Color){106, 210, 255, 255};
    }
    if (cid == CARD_LOG || cid == CARD_BRAM) {
        return (Color){158, 102, 54, 255};
    }
    if (cid == CARD_IGOLEM || cid == CARD_ISPIRIT) {
        return (Color){130, 224, 250, 255};
    }
    if (cid == CARD_PEKKA || cid == CARD_MPEKKA || cid == CARD_DPRINCE || cid == CARD_MUSK) {
        return (Color){166, 98, 224, 255};
    }
    if (cid == CARD_LAVA || cid == CARD_INFERNO || cid == TOK_LAVAPUP) {
        return (Color){232, 82, 52, 255};
    }
    if (cid == CARD_GBARREL || cid == CARD_GGANG || cid == TOK_GOBLIN || cid == TOK_SPEARGOB) {
        return (Color){96, 198, 84, 255};
    }
    if (cid == CARD_SKEL || cid == CARD_TOMB || cid == CARD_WBREAK) {
        return (Color){236, 232, 220, 255};
    }
    if (cs->flags & F_AIR) {
        return (Color){118, 178, 245, 255};
    }
    if (cs->flags & F_BUILDING) {
        return (Color){132, 140, 152, 255};
    }
    if (cs->flags & F_SPELL) {
        return (Color){246, 186, 62, 255};
    }
    return (Color){218, 148, 76, 255};
}

static void clash26_human_input(Clash26* env, int* out_hover_cell) {
    Client* cl = env->client;
    *out_hover_cell = -1;

    if (IsKeyPressed(KEY_H)) {
        cl->human_mode = !cl->human_mode;
    }
    if (IsKeyPressed(KEY_R)) {
        reset_match(env);
        sync_obs_and_masks(env);
    }
    if (IsKeyPressed(KEY_B) && env->num_agents == 1) {
        env->bot_policy = (env->bot_policy + 1) % NUM_BOT_POLICIES;
        env->active_bot_policy = env->bot_policy;
    }
    if (IsKeyPressed(KEY_D)) {
        // Cycle Red opponent deck (0..9 -> -1 random) and restart cleanly!
        env->p1_deck = (env->p1_deck + 2) % (NUM_DECKS + 1) - 1;
        reset_match(env);
        sync_obs_and_masks(env);
    }
    if (IsKeyPressed(KEY_U)) {
        // Cycle Blue player deck (0..9) and restart cleanly!
        env->p0_deck = (env->p0_deck < 0) ? 0 : ((env->p0_deck + 1) % NUM_DECKS);
        reset_match(env);
        sync_obs_and_masks(env);
    }

    int active = IsKeyDown(KEY_LEFT_SHIFT) || cl->human_mode;
    if (!active) {
        return;
    }
    if (IsKeyPressed(KEY_ONE)) {
        cl->selected_slot = 0;
    }
    if (IsKeyPressed(KEY_TWO)) {
        cl->selected_slot = 1;
    }
    if (IsKeyPressed(KEY_THREE)) {
        cl->selected_slot = 2;
    }
    if (IsKeyPressed(KEY_FOUR)) {
        cl->selected_slot = 3;
    }

    Vector2 m = GetMousePosition();
    int arena_w_px = (int)(ARENA_W * cl->tile_px);
    int arena_h_px = (int)(ARENA_H * cl->tile_px);
    int tray_y = cl->arena_y + arena_h_px + 28;
    int card_w = (arena_w_px - 70) / HAND_N;

    if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON) && m.y >= tray_y && m.y <= tray_y + 72) {
        int s = ((int)m.x - cl->arena_x) / card_w;
        if (s >= 0 && s < HAND_N) {
            cl->selected_slot = s;
        }
        return;
    }

    if (m.x >= cl->arena_x && m.x < cl->arena_x + arena_w_px
            && m.y >= cl->arena_y && m.y < cl->arena_y + arena_h_px) {
        float wx = (m.x - cl->arena_x) / cl->tile_px;
        float wy = ARENA_H - (m.y - cl->arena_y) / cl->tile_px;
        int cell = world_to_ego_cell(0, wx, wy);
        *out_hover_cell = cell;
        if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON)) {
            int s = cl->selected_slot;
            int cid = env->sides[0].deck[s];
            if (env->sides[0].elixir + 1e-4f >= CARDS[cid].cost
                    && cell_legal_for_card(env, 0, cid, cell)) {
                cl->pending_action = 1 + s * GRID_CELLS + cell;
            }
        }
    }
}

void puf_render(Clash26* env) {
    if (!env->client) {
        Client* cl = (Client*)calloc(1, sizeof(Client));
        cl->tile_px = 20.0f;
        cl->arena_x = 30;
        cl->arena_y = 54;
        cl->win_w = (int)(ARENA_W * cl->tile_px) + 60;
        cl->win_h = (int)(ARENA_H * cl->tile_px) + 195;
        cl->selected_slot = 0;
        cl->pending_action = -1;
        env->client = cl;
        InitWindow(cl->win_w, cl->win_h, "PufferLib Clash Royale Multi-Deck (v15.535)");
        SetTargetFPS(60);
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }

    int hover_cell = -1;
    clash26_human_input(env, &hover_cell);

    Client* cl = env->client;
    int tp = (int)cl->tile_px;
    int aw = (int)(ARENA_W * cl->tile_px);
    int ah = (int)(ARENA_H * cl->tile_px);

    BeginDrawing();
    ClearBackground((Color){24, 32, 48, 255});

    // Top HUD: matchup decks, crowns, clock, elixir mult.
    float rem = (env->match_time < REG_TIME)
        ? (REG_TIME - env->match_time) : (MAX_MATCH_TIME - env->match_time);
    if (rem < 0.0f) {
        rem = 0.0f;
    }
    int mins = (int)rem / 60;
    int secs = (int)rem % 60;
    const char* mult = env->match_time >= TRIPLE_ELIXIR_TIME ? "3x OT"
        : (env->match_time >= REG_TIME ? "2x OT"
        : (env->match_time >= DOUBLE_ELIXIR_TIME ? "2x" : "1x"));
    DrawText(TextFormat("%s(L%d) %d-%d %s(L%d)",
        env->sides[0].deck_id < NUM_DECKS ? DECK_NAMES[env->sides[0].deck_id] : "PROC",
        env->sides[0].tower_level, env->sides[0].crowns, env->sides[1].crowns,
        env->sides[1].deck_id < NUM_DECKS ? DECK_NAMES[env->sides[1].deck_id] : "PROC",
        env->sides[1].tower_level),
        cl->arena_x, 8, 16, WHITE);
    const char* clk = TextFormat("%d:%02d [%s]", mins, secs, mult);
    DrawText(clk, cl->arena_x + aw - MeasureText(clk, 16), 8, 16,
        env->match_time >= DOUBLE_ELIXIR_TIME ? (Color){255, 192, 64, 255} : WHITE);

    static const char* BOT_NAMES[NUM_BOT_POLICIES] = {"RND", "SPAM", "DEF", "META-PRO"};
    const char* sub = (env->num_agents == 2) ? "SELF-PLAY 2P"
        : TextFormat("RED BOT: %s  (Red Deck: %s)", BOT_NAMES[env->active_bot_policy],
            env->p1_deck < 0 ? "RANDOM" : DECK_NAMES[env->p1_deck]);
    DrawText(sub, cl->arena_x, 30, 12, LIGHTGRAY);

    // Checkerboard grass.
    for (int gy = 0; gy < (int)ARENA_H; gy++) {
        for (int gx = 0; gx < (int)ARENA_W; gx++) {
            Color gc = ((gx + gy) & 1)
                ? (Color){84, 152, 66, 255} : (Color){92, 162, 72, 255};
            DrawRectangle(cl->arena_x + gx * tp, cl->arena_y + gy * tp, tp, tp, gc);
        }
    }

    // River & wooden bridges.
    int ry = wy_to_px(cl, RIVER_Y1);
    DrawRectangle(cl->arena_x, ry, aw, 2 * tp, (Color){44, 142, 212, 255});
    int b1x = wx_to_px(cl, BRIDGE_L_X - BRIDGE_HALF_W);
    int b2x = wx_to_px(cl, BRIDGE_R_X - BRIDGE_HALF_W);
    int bw = (int)(2.0f * BRIDGE_HALF_W * cl->tile_px);
    DrawRectangle(b1x, ry - 2, bw, 2 * tp + 4, (Color){166, 118, 66, 255});
    DrawRectangle(b2x, ry - 2, bw, 2 * tp + 4, (Color){166, 118, 66, 255});

    // Exact 18x32 1x1-tile Clash Royale grid.
    for (int gx = 1; gx < GRID_X; gx++) {
        int px = cl->arena_x + (int)(gx * (ARENA_W / GRID_X) * cl->tile_px);
        DrawLine(px, cl->arena_y, px, cl->arena_y + ah, (Color){255, 255, 255, 18});
    }
    for (int gy = 1; gy < GRID_Y; gy++) {
        int py = cl->arena_y + (int)(gy * (ARENA_H / GRID_Y) * cl->tile_px);
        DrawLine(cl->arena_x, py, cl->arena_x + aw, py, (Color){255, 255, 255, 18});
    }

    // Active Area Zones (Poison green clouds & Death Bombs).
    for (int i = 0; i < env->n_zones; i++) {
        const AreaZone* z = &env->zones[i];
        int px = wx_to_px(cl, z->x);
        int py = wy_to_px(cl, z->y);
        if (z->kind == 0) {
            DrawCircle(px, py, z->radius * cl->tile_px,
                z->owner == 0 ? (Color){80, 220, 90, 75} : (Color){190, 80, 140, 75});
            DrawCircleLines(px, py, z->radius * cl->tile_px,
                z->owner == 0 ? GREEN : MAGENTA);
        } else {
            DrawCircleLines(px, py, z->radius * cl->tile_px, (Color){255, 80, 40, 130});
            DrawCircle(px, py, 8.0f, BLACK);
            DrawText(TextFormat("%.0f", ceilf(z->timer)), px - 3, py - 5, 10, ORANGE);
        }
    }

    // Hover preview in human mode.
    int human_active = IsKeyDown(KEY_LEFT_SHIFT) || cl->human_mode;
    if (human_active && hover_cell >= 0) {
        int cid = env->sides[0].deck[cl->selected_slot];
        const CardSpec* cs = &CARDS[cid];
        int ok = (env->sides[0].elixir + 1e-4f >= cs->cost)
            && cell_legal_for_card(env, 0, cid, hover_cell);
        float ex, ey;
        cell_to_ego_xy(hover_cell, &ex, &ey);
        int px = wx_to_px(cl, ex);
        int py = wy_to_px(cl, ey);
        Color hc = ok ? (Color){120, 240, 255, 95} : (Color){240, 60, 60, 95};
        if (cid == CARD_LOG) {
            int lw = (int)(2.0f * cs->radius * cl->tile_px);
            int lh = (int)(cs->range * cl->tile_px);
            DrawRectangle(px - lw / 2, py - lh, lw, lh, (Color){210, 150, 90, 90});
        } else if (cs->flags & F_SPELL) {
            DrawCircle(px, py, cs->splash_rad * cl->tile_px, hc);
        } else if (cs->flags & F_BUILDING) {
            int fp = (int)(cs->footprint * cl->tile_px);
            if (cs->range > 0.0f) {
                DrawCircleLines(px, py, cs->range * cl->tile_px, (Color){255, 255, 255, 130});
            }
            DrawRectangle(px - fp / 2, py - fp / 2, fp, fp, hc);
        } else {
            DrawCircle(px, py, 14.0f, hc);
        }
    }

    // Pending 1.0s server-delay drop ghosts.
    for (int i = 0; i < env->n_pending; i++) {
        const PendingPlay* pp = &env->pending[i];
        int px = wx_to_px(cl, pp->wx);
        int py = wy_to_px(cl, pp->wy);
        Color gc = (pp->owner == 0) ? (Color){100, 220, 255, 130} : (Color){255, 110, 110, 90};
        DrawCircleLines(px, py, 12.0f + pp->timer * 8.0f, gc);
        DrawText(CARDS[pp->card].tag, px - 9, py - 5, 9, gc);
    }

    // Towers.
    for (int p = 0; p < 2; p++) {
        Color tc = (p == 0) ? (Color){52, 128, 245, 255} : (Color){226, 62, 62, 255};
        for (int t = 0; t < 3; t++) {
            const Tower* tw = &env->sides[p].towers[t];
            int px = wx_to_px(cl, tw->x);
            int py = wy_to_px(cl, tw->y);
            int sz = (int)(tw->footprint * cl->tile_px);
            if (!tw->alive) {
                DrawRectangle(px - sz / 2, py - sz / 2, sz, sz, (Color){70, 74, 68, 170});
                continue;
            }
            DrawRectangle(px - sz / 2, py - sz / 2, sz, sz, tc);
            DrawRectangleLines(px - sz / 2, py - sz / 2, sz, sz,
                tw->active ? WHITE : (Color){180, 180, 180, 180});
            if (tw->freeze_timer > 0.0f) {
                DrawRectangle(px - sz / 2, py - sz / 2, sz, sz, (Color){120, 230, 255, 130});
            }
            int bw_hp = sz + 6;
            int bx = px - bw_hp / 2;
            int by = py - sz / 2 - 10;
            DrawRectangle(bx, by, bw_hp, 6, (Color){20, 20, 20, 220});
            DrawRectangle(bx, by, (int)(bw_hp * (tw->hp / tw->max_hp)), 6,
                p == 0 ? (Color){88, 210, 255, 255} : (Color){255, 96, 96, 255});
            DrawText(TextFormat("%d", (int)tw->hp), bx, by - 11, 10, WHITE);
        }
    }

    // Rolling Logs.
    for (int i = 0; i < env->n_logs; i++) {
        const LogWave* lw = &env->logs[i];
        int px = wx_to_px(cl, lw->x);
        int py = wy_to_px(cl, lw->y);
        int w = (int)(2.0f * CARDS[CARD_LOG].radius * cl->tile_px);
        DrawRectangle(px - w / 2, py - 6, w, 12, (Color){138, 82, 42, 255});
        DrawRectangleLines(px - w / 2, py - 6, w, 12, lw->owner == 0 ? SKYBLUE : RED);
    }

    // Units & Buildings (pass 0 = ground/buildings, pass 1 = air units on top with shadow!).
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < env->units_hi; i++) {
            const Unit* u = &env->units[i];
            if (!u->alive) {
                continue;
            }
            const CardSpec* cs = &CARDS[u->card];
            int is_air = (cs->flags & F_AIR) != 0;
            if (is_air != pass) {
                continue;
            }
            int px = wx_to_px(cl, u->x);
            int py = wy_to_px(cl, u->y);
            float rad = cs->radius * cl->tile_px;
            if (rad < 7.0f) {
                rad = 7.0f;
            }
            if (is_air) {
                DrawEllipse(px, py + 10, rad * 0.9f, rad * 0.45f, (Color){0, 0, 0, 85});
                py -= 6;
            }
            Color ring = (u->owner == 0) ? (Color){64, 156, 255, 255} : (Color){245, 72, 72, 255};
            Color fill = card_color(u->card);
            if (u->deploy_timer > 0.0f || u->hidden) {
                fill.a = 120;
            }
            if (cs->flags & F_BUILDING) {
                int s = (int)(cs->footprint * cl->tile_px * 0.65f);
                DrawRectangle(px - s / 2, py - s / 2, s, s, fill);
                DrawRectangleLinesEx((Rectangle){(float)(px - s / 2), (float)(py - s / 2),
                    (float)s, (float)s}, 2.5f, ring);
                // Inferno Tower glowing ramping beam!
                if ((cs->flags & F_INFERNO) && u->target_kind > 0) {
                    float tx = (u->target_kind == 1) ? env->units[u->target_idx].x
                        : env->sides[1 - u->owner].towers[u->target_idx].x;
                    float ty = (u->target_kind == 1) ? env->units[u->target_idx].y
                        : env->sides[1 - u->owner].towers[u->target_idx].y;
                    float thick = (u->ramp_time >= 4.0f) ? 5.0f : ((u->ramp_time >= 2.0f) ? 3.0f : 1.5f);
                    Color bc = (u->ramp_time >= 4.0f) ? YELLOW : ORANGE;
                    DrawLineEx((Vector2){(float)px, (float)py},
                        (Vector2){(float)wx_to_px(cl, tx), (float)wy_to_px(cl, ty)}, thick, bc);
                }
            } else {
                DrawCircle(px, py, rad + 2.0f, ring);
                DrawCircle(px, py, rad, fill);
                if (is_air) {
                    DrawCircleLines(px, py, rad + 4.0f, WHITE);
                }
                if ((cs->flags & F_CHARGE) && u->charge_dist >= CHARGE_DIST_REQ) {
                    DrawCircleLines(px, py, rad + 4.0f, GOLD);
                }
            }
            if (u->freeze_timer > 0.0f) {
                DrawCircle(px, py, rad + 2.0f, (Color){120, 236, 255, 145});
            } else if (u->slow_timer > 0.0f) {
                DrawCircleLines(px, py, rad + 3.0f, (Color){110, 210, 255, 255});
            }
            DrawText(cs->tag, px - 9, py - 5, 9, BLACK);

            int bw_hp = (int)(rad * 2.2f);
            if (bw_hp < 14) {
                bw_hp = 14;
            }
            int bx = px - bw_hp / 2;
            int by = py - (int)rad - 8;
            DrawRectangle(bx, by, bw_hp, 4, (Color){20, 20, 20, 200});
            DrawRectangle(bx, by, (int)(bw_hp * c26_clamp(u->hp / u->max_hp, 0.0f, 1.0f)), 4,
                u->owner == 0 ? (Color){88, 224, 255, 255} : (Color){255, 96, 96, 255});
            if (u->shield > 0.0f) {
                DrawRectangle(bx, by - 4,
                    (int)(bw_hp * c26_clamp(u->shield / u->max_shield, 0.0f, 1.0f)), 3, WHITE);
            }
        }
    }

    // Projectiles & FX.
    for (int i = 0; i < env->n_projs; i++) {
        const Projectile* pr = &env->projs[i];
        int px = wx_to_px(cl, pr->x);
        int py = wy_to_px(cl, pr->y);
        if (pr->kind == 1) {
            DrawCircle(px, py, (pr->src_card == CARD_ROCKET) ? 11.0f : 8.0f,
                (pr->src_card == CARD_ARROWS) ? SKYBLUE : (Color){255, 128, 32, 255});
            DrawCircle(px, py, 4.0f, YELLOW);
        } else if (pr->kind == 4) {
            DrawCircle(px, py, 8.0f, (Color){148, 96, 48, 255});
            DrawCircleLines(px, py, 8.0f, GREEN);
        } else if (pr->kind == 2) {
            DrawCircle(px, py, 6.0f, (Color){90, 230, 255, 255});
        } else {
            DrawCircle(px, py, 3.0f, pr->owner == 0 ? SKYBLUE : ORANGE);
        }
    }
    for (int i = 0; i < 16; i++) {
        if (cl->fx_t[i] <= 0.0f) {
            continue;
        }
        unsigned char a = (unsigned char)(cl->fx_t[i] / 0.45f * 160.0f);
        Color fc = (Color){255, 120, 30, a};
        if (cl->fx_kind[i] == 2) {
            fc = (Color){140, 220, 255, a};
        } else if (cl->fx_kind[i] == 3) {
            fc = (Color){80, 240, 255, a};
        } else if (cl->fx_kind[i] == 4) {
            fc = (Color){120, 215, 255, a};
        } else if (cl->fx_kind[i] == 5) {
            fc = (Color){230, 230, 120, a};
        }
        DrawCircle(wx_to_px(cl, cl->fx_x[i]), wy_to_px(cl, cl->fx_y[i]),
            cl->fx_r[i] * cl->tile_px, fc);
    }

    // Bottom UI: Elixir bar + 4 hand cards + Next card.
    int bar_y = cl->arena_y + ah + 8;
    float el = env->sides[0].elixir;
    DrawRectangle(cl->arena_x, bar_y, aw, 14, (Color){40, 22, 58, 255});
    DrawRectangle(cl->arena_x, bar_y, (int)(aw * (el / MAX_ELIXIR)), 14,
        (Color){214, 72, 232, 255});
    for (int k = 1; k < 10; k++) {
        int lx = cl->arena_x + (aw * k) / 10;
        DrawLine(lx, bar_y, lx, bar_y + 14, (Color){24, 16, 36, 200});
    }
    DrawText(TextFormat("%.1f / 10", el), cl->arena_x + 6, bar_y + 1, 12, WHITE);

    int tray_y = bar_y + 20;
    int card_w = (aw - 70) / HAND_N;
    for (int s = 0; s < HAND_N; s++) {
        int cid = env->sides[0].deck[s];
        const CardSpec* cs = &CARDS[cid];
        int cx = cl->arena_x + s * card_w;
        int afford = (el + 1e-4f >= cs->cost);
        Color bg = afford ? card_color(cid) : (Color){70, 72, 82, 255};
        Rectangle rec = {(float)(cx + 2), (float)tray_y, (float)(card_w - 6), 72.0f};
        DrawRectangleRounded(rec, 0.14f, 6, bg);
        if (human_active && cl->selected_slot == s) {
            DrawRectangleRoundedLinesEx(rec, 0.14f, 6, 3.0f, YELLOW);
        } else {
            DrawRectangleRoundedLinesEx(rec, 0.14f, 6, 1.5f, WHITE);
        }
        DrawText(TextFormat("%d", (int)cs->cost), cx + 8, tray_y + 6, 16,
            (Color){245, 160, 255, 255});
        DrawText(cs->tag, cx + 14, tray_y + 28, 17, BLACK);
        DrawText(TextFormat("[%d]", s + 1), cx + card_w - 26, tray_y + 52, 12, DARKGRAY);
    }
    int ncid = env->sides[0].deck[4];
    int nx = cl->arena_x + HAND_N * card_w + 6;
    DrawText("NEXT", nx + 8, tray_y + 4, 11, LIGHTGRAY);
    DrawRectangleRounded((Rectangle){(float)nx, (float)(tray_y + 20), 58.0f, 52.0f},
        0.15f, 6, card_color(ncid));
    DrawText(CARDS[ncid].tag, nx + 10, tray_y + 38, 15, BLACK);

    const char* footer = human_active
        ? "[1-4] card  [Click] drop  [D] opp deck  [U] my deck  [H] AI  [R] reset"
        : "[H] play  [D] opp deck  [U] my deck  [B] bot rung  [R] reset";
    DrawText(footer, cl->arena_x, cl->win_h - 20, 11, LIGHTGRAY);

    EndDrawing();
    puf_web_vsync();
}

void puf_close(Clash26* env) {
    if (IsWindowReady()) {
        CloseWindow();
    }
    free(env->client);
    env->client = NULL;
}

void puf_init(Env* env, Dict* kwargs) {
    c26_init_tables();
    env->num_agents = (int)dict_get(kwargs, "num_agents");
    env->num_bots = (int)dict_get(kwargs, "num_bots");
    env->bot_policy = (int)dict_get(kwargs, "bot_policy");
    DictItem* dd = dict_find(kwargs, "deploy_delay");
    env->deploy_delay = dd ? dd->value : 1.0f;
    DictItem* p0d = dict_find(kwargs, "p0_deck");
    env->p0_deck = p0d ? (int)p0d->value : -1;
    DictItem* p1d = dict_find(kwargs, "p1_deck");
    env->p1_deck = p1d ? (int)p1d->value : -1;
    DictItem* p0l = dict_find(kwargs, "p0_level");
    env->p0_level = p0l ? (int)p0l->value : 11;
    DictItem* p1l = dict_find(kwargs, "p1_level");
    env->p1_level = p1l ? (int)p1l->value : 11;
    DictItem* hb = dict_find(kwargs, "hog26_bias");
    env->hog26_bias = hb ? hb->value : 0.5f;
    DictItem* fd = dict_find(kwargs, "focus_deck");
    env->focus_deck = fd ? (int)fd->value : DECK_HOG26;
    DictItem* fs = dict_find(kwargs, "focus_side");
    env->focus_side = fs ? (int)fs->value : -1;
    DictItem* fol = dict_find(kwargs, "focus_opp_level");
    env->focus_opp_level = fol ? (int)fol->value : -2;
    DictItem* pdf = dict_find(kwargs, "proc_deck_frac");
    env->proc_deck_frac = pdf ? pdf->value : 0.0f;
    DictItem* om = dict_find(kwargs, "opp_mix");
    env->opp_mix = om ? (int)om->value : 0;
    DictItem* scf = dict_find(kwargs, "scenario_frac");
    env->scenario_frac = scf ? scf->value : 0.0f;
    DictItem* svs = dict_find(kwargs, "spell_value_scale");
    env->spell_value_scale = svs ? svs->value : 0.0f;
    DictItem* swp = dict_find(kwargs, "spell_whiff_penalty");
    env->spell_whiff_penalty = swp ? swp->value : SPELL_WHIFF_PENALTY;
    DictItem* tvs = dict_find(kwargs, "trade_value_scale");
    env->trade_value_scale = tvs ? tvs->value : 0.0f;
    DictItem* cts = dict_find(kwargs, "combat_trade_scale");
    env->combat_trade_scale = cts ? cts->value : TRADE_REWARD_SCALE;
    DictItem* ogs = dict_find(kwargs, "overflow_grace_sec");
    env->overflow_grace_sec = ogs ? ogs->value : OVERFLOW_GRACE_SEC;
    DictItem* ma = dict_find(kwargs, "mirror_aug");
    env->mirror_aug = ma ? (int)ma->value : 0;
    env->mirror_x[0] = env->mirror_x[1] = 0;
    DictItem* pg = dict_find(kwargs, "pbrs_gamma");
    env->pbrs_gamma = pg ? pg->value : 0.0f;
    assert(env->combat_trade_scale >= 0.0f && "clash26 combat_trade_scale must be >= 0");
    assert(env->overflow_grace_sec >= 0.0f && "clash26 overflow_grace_sec must be >= 0");
    DictItem* dfr = dict_find(kwargs, "drill_frac");
    env->drill_frac = dfr ? dfr->value : 0.0f;
    DictItem* dw2 = dict_find(kwargs, "drill_wave2");
    env->drill_wave2 = dw2 ? dw2->value : 0.0f;
    DictItem* dbd = dict_find(kwargs, "drill_board");
    env->drill_board = dbd ? dbd->value : 1.0f;
    DictItem* dcf = dict_find(kwargs, "drill_covered_frac");
    env->drill_covered_frac = dcf ? dcf->value : 0.25f;
    env->drill_s_ema = 0.5f;
    env->drill_spent_ema = 3.0f;
    DictItem* dfo = dict_find(kwargs, "drill_force");
    env->drill_force = dfo ? (int)dfo->value : -1;
    DictItem* dsi = dict_find(kwargs, "drill_side");
    env->drill_side = dsi ? (int)dsi->value : -1;
    for (int c = 0; c < NUM_CARDS; c++) {
        env->drill_score[c] = 0.5f;
    }
    DictItem* sfo = dict_find(kwargs, "scen_force");
    env->scen_force = sfo ? (int)sfo->value : 0;
    DictItem* ssi = dict_find(kwargs, "scen_side");
    env->scen_side = ssi ? (int)ssi->value : -1;
    assert(env->scen_force >= 0 && env->scen_force < C26_N_SCEN
        && "clash26 scen_force must be in [0, C26_N_SCEN)");
    for (int k = 0; k < C26_N_SCEN; k++) {
        env->scen_score[k] = 0.5f;
    }
    assert(env->scenario_frac >= 0.0f && env->scenario_frac <= 1.0f
        && "clash26 scenario_frac must be in [0, 1]");
    DictItem* ddmin = dict_find(kwargs, "deploy_delay_min");
    DictItem* ddmax = dict_find(kwargs, "deploy_delay_max");
    env->deploy_delay_min = ddmin ? ddmin->value : env->deploy_delay;
    env->deploy_delay_max = ddmax ? ddmax->value : env->deploy_delay;
    env->side_delay[0] = env->side_delay[1] = env->deploy_delay;

    assert(env->num_agents + env->num_bots == 2
        && "clash26 is 1v1: env.num_agents + env.num_bots must be 2");
    assert(env->bot_policy >= -1 && env->bot_policy < NUM_BOT_POLICIES
        && "clash26 bot_policy must be -1..3");
    env->active_bot_policy = (env->bot_policy >= 0) ? env->bot_policy : BOT_META_PRO;
    assert(env->p0_deck >= -2 && env->p0_deck < NUM_DECKS
        && "clash26 p0_deck must be -2..NUM_DECKS-1");
    assert(env->p1_deck >= -2 && env->p1_deck < NUM_DECKS
        && "clash26 p1_deck must be -2..NUM_DECKS-1");
    assert(((env->p0_level >= 1 && env->p0_level <= 15) || (env->p0_level <= -1 && env->p0_level >= -4))
        && "clash26 p0_level must be 1..15, -1 (custom underdog), -2 (overleveled rand), -3 (symmetrized self-play) or -4 (randomized around the user)");
    assert(((env->p1_level >= 1 && env->p1_level <= 15) || (env->p1_level <= -1 && env->p1_level >= -4))
        && "clash26 p1_level must be 1..15, -1 (custom underdog), -2 (overleveled rand), -3 (symmetrized self-play) or -4 (randomized around the user)");
    assert(((env->focus_opp_level >= 1 && env->focus_opp_level <= 15) || env->focus_opp_level == -1
            || env->focus_opp_level == -2 || env->focus_opp_level == -4)
        && "clash26 focus_opp_level must be 1..15, -1, -2 or -4");
    assert(env->focus_side >= -1 && env->focus_side <= 1 && "clash26 focus_side must be -1, 0 or 1");
    assert(env->proc_deck_frac >= 0.0f && env->proc_deck_frac <= 1.0f
        && "clash26 proc_deck_frac must be in [0, 1]");
    assert(env->deploy_delay_min >= 0.0f && env->deploy_delay_max <= 3.0f
            && env->deploy_delay_min <= env->deploy_delay_max
        && "clash26 deploy_delay_min/max must satisfy 0 <= min <= max <= 3");
    assert(env->focus_deck >= 0 && env->focus_deck < NUM_DECKS
        && "clash26 focus_deck must be 0..NUM_DECKS-1");
    assert(env->deploy_delay >= 0.0f && env->deploy_delay <= 3.0f
        && "clash26 deploy_delay must be in [0, 3] seconds");
    for (int i = 0; i < env->num_agents; i++) {
        env->agents[i].policy = i;
        env->agents[i].action_mask = NULL;
    }
    env->client = NULL;
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "policy_0_score", log->policy_0_score);
    dict_set(out, "policy_1_score", log->policy_1_score);
    dict_set(out, "draw_rate", log->draw_rate);
    dict_set(out, "crowns_0", log->crowns_0);
    dict_set(out, "crowns_1", log->crowns_1);
    dict_set(out, "cards_played", log->cards_played);
    dict_set(out, "invalids", log->invalids);
    dict_set(out, "trade_0", log->trade_0);
    dict_set(out, "scen_push", log->scen_push);
    dict_set(out, "scen_counter", log->scen_counter);
    dict_set(out, "drill_def", log->drill_def);
    dict_set(out, "spell_casts", log->spell_casts);
    dict_set(out, "spell_whiffs", log->spell_whiffs);
    dict_set(out, "spell_net", log->spell_net);
    dict_set(out, "drill_s", log->drill_s);
    dict_set(out, "drill_spent", log->drill_spent);
    dict_set(out, "n", log->n);
}
