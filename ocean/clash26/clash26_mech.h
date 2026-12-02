// v4.4 mechanics for the 64 generated cards (clash26_cards_gen.h), driven by the game's own
// tables: projectiles (homing / splash / piercing / chain / boomerang / hook), area effects
// (Rage, Freeze, Tornado, Earthquake, Clone, Graveyard, heals, deploy zaps), buffs (slow, stun,
// rage, invisibility, heal, curse), spawners, attached riders, dashes and jumps, ramping and
// combo damage, death bombs / projectiles / elixir, Mirror, and the 5 champion abilities.
// Included by clash26.h after the core helpers (spawn / damage / AoE) and before step_physics.
// The hand-tuned 45 keep their own code paths; buffs and zones from the new cards apply to
// every unit.
#ifndef CLASH26_MECH_H
#define CLASH26_MECH_H

#define C26_KILL_DMG C26_KILL_DMG_CORE
#define C26X_TORNADO_PULL 3.6f      // tiles/s toward the centre (AttractPercentage 360)
#define C26X_SK_MIN_SKELS 6
#define C26X_SK_MAX_SOULS 10
#define C26X_SOUL_RADIUS 5.0f
#define C26X_AXE_TRAVEL 4.5f
#define C26X_HUNTER_SPREAD 0.55f    // half-angle (rad) of the Hunter's 10-pellet fan
#define C26X_FIRECRACKER_SPREAD 0.35f
#define C26X_HOOK_LAND 1.0f         // a hooked troop lands this far in front of the Fisherman
#define C26X_MONK_DMG_TAKEN 0.2f
#define C26X_MM_BURROW 1.0f

static inline int c26x_gen(int t) {
    return (t >= LEGACY_NUM_CARDS && t < NUM_CARDS) || t >= NUM_CARDS + 5;
}

static inline int c26x_is_spell_card(int cid) {
    return (CARDS[cid].flags & F_SPELL) != 0;
}

// Elixir cost of playing cid now (Mirror costs the copied card + 1).
static inline float c26_card_cost(const Side* s, int cid) {
    if (cid == CARD_MIRROR) {
        return (s->last_card >= 0) ? CARDS[s->last_card].cost + 1.0f : 99.0f;
    }
    return CARDS[cid].cost;
}

// Champion card in hand while its champion is alive: not playable (it stays out of rotation).
static inline int c26_card_blocked(const Clash26* env, int owner, int cid) {
    if (cid < NUM_CARDS && CARD_EXT[cid].champion && env->sides[owner].champ_unit >= 0) {
        return 1;
    }
    if (cid == CARD_MIRROR && env->sides[owner].last_card < 0) {
        return 1;
    }
    return 0;
}

// The card whose placement rules apply (Mirror uses the copied card's).
static inline int c26_placement_card(const Side* s, int cid) {
    return (cid == CARD_MIRROR && s->last_card >= 0) ? s->last_card : cid;
}

static inline float c26x_dmg_taken_mul(const Unit* u) {
    float m = 1.0f;
    if (u->card == CARD_MONK && u->abil_t > 0.0f) {
        m *= C26X_MONK_DMG_TAKEN;
    }
    for (int b = 0; b < C26_UNIT_BUFFS; b++) {
        if (u->buff_id[b] >= 0 && BUFF_SPECS[u->buff_id[b]].dmg_red > 0.0f) {
            m *= 1.0f - BUFF_SPECS[u->buff_id[b]].dmg_red;
        }
    }
    return m;
}

static inline int c26x_is_stun_buff(int bid) {
    const BuffSpec* b = &BUFF_SPECS[bid];
    return b->speed_mul <= -0.999f && b->hit_mul <= -0.999f && b->dps <= 0.0f && !b->clone;
}

// Apply a buff to a unit (refresh if already active). Pure stuns reuse the Zap freeze timer.
static void c26x_apply_buff(Clash26* env, int ui, int bid, float dur, float scale, int src_owner) {
    if (bid < 0 || dur <= 0.0f) {
        return;
    }
    Unit* u = &env->units[ui];
    if (!u->alive) {
        return;
    }
    if (c26x_is_stun_buff(bid)) {
        if (!(CARDS[u->card].flags & F_BUILDING) || u->card == CARD_INFERNO) {
            u->freeze_timer = fmaxf(u->freeze_timer, dur);
            interrupt_unit(u);
        } else {
            u->freeze_timer = fmaxf(u->freeze_timer, dur);
        }
        return;
    }
    if (bid == BF_VOODOOCURSE) {
        if (!(CARDS[u->card].flags & F_BUILDING)) {
            u->cursed_by = (int8_t)src_owner;
        }
    }
    int slot = -1;
    for (int b = 0; b < C26_UNIT_BUFFS; b++) {
        if (u->buff_id[b] == bid) {
            slot = b;
            break;
        }
        if (slot < 0 && u->buff_id[b] < 0) {
            slot = b;
        }
    }
    if (slot < 0) {
        // Replace the buff closest to expiring.
        slot = 0;
        for (int b = 1; b < C26_UNIT_BUFFS; b++) {
            if (u->buff_t[b] < u->buff_t[slot]) {
                slot = b;
            }
        }
    }
    if (u->buff_id[slot] != bid) {
        u->buff_tick[slot] = 0.0f;
    }
    u->buff_id[slot] = (int16_t)bid;
    u->buff_t[slot] = fmaxf(u->buff_id[slot] == bid ? u->buff_t[slot] : 0.0f, dur);
    u->buff_scale[slot] = scale;
    u->buff_src[slot] = (int8_t)src_owner;
}

static void c26x_apply_buff_tower(Tower* tw, int bid, float dur) {
    if (bid < 0 || dur <= 0.0f) {
        return;
    }
    if (c26x_is_stun_buff(bid)) {
        tw->freeze_timer = fmaxf(tw->freeze_timer, dur);
        tw->target_unit = -1;
    } else if (BUFF_SPECS[bid].hit_mul < 0.0f) {
        tw->slow_timer = fmaxf(tw->slow_timer, dur);
    }
}

// Per-substep buff bookkeeping: timers, heal ticks, movement / attack multipliers, cloak.
static void c26x_update_buffs(Clash26* env, int ui, float dt) {
    Unit* u = &env->units[ui];
    float spd = 1.0f;
    float hit = 1.0f;
    int invis = 0;
    for (int b = 0; b < C26_UNIT_BUFFS; b++) {
        int bid = u->buff_id[b];
        if (bid < 0) {
            continue;
        }
        const BuffSpec* bs = &BUFF_SPECS[bid];
        u->buff_t[b] -= dt;
        if (bs->heal_ps > 0.0f) {
            u->hp = fminf(u->max_hp, u->hp + bs->heal_ps * u->buff_scale[b] * dt);
        }
        if (u->buff_t[b] <= 0.0f) {
            u->buff_id[b] = -1;
            continue;
        }
        spd *= c26_mul(bs->speed_mul);
        hit *= c26_mul(bs->hit_mul);
        invis |= bs->invisible;
    }
    u->spd_mul = spd;
    u->hit_mul = hit;
    u->invisible = (int8_t)invis;
}

static int c26x_spawn(Clash26* env, int owner, int type, float wx, float wy, float eq, float scale);

static void c26x_kill(Clash26* env, int ui, float* p0, float* p1) {
    Unit* u = &env->units[ui];
    if (!u->alive) {
        return;
    }
    u->hidden = 0;
    u->fuse = 0.0f;
    u->parent = -1;
    u->immune_t = 0.0f;
    u->shield = 0.0f;
    damage_unit(env, 1 - u->owner, ui, C26_KILL_DMG, p0, p1);
}

// ---------- area helpers ----------

static inline int c26x_unit_in(const Clash26* env, int j, float cx, float cy, float rad) {
    const Unit* e = &env->units[j];
    float rr = rad + CARDS[e->card].radius;
    return c26_dist2(cx, cy, e->x, e->y) <= rr * rr;
}

// Damage + pushback + buff over a disc, honouring air / ground filters. Returns hits.
static int c26x_area_hit(Clash26* env, int owner, float cx, float cy, float rad, float dmg,
        float ct, float push, int hit_air, int hit_gnd, int bid, float btime, float bscale,
        int towers, int from_spell, float* p0, float* p1) {
    int enemy = 1 - owner;
    int hits = 0;
    for (int j = 0; j < env->units_hi; j++) {
        Unit* e = &env->units[j];
        if (!e->alive || e->hidden || e->owner != enemy || e->fuse > 0.0f || e->parent >= 0) {
            continue;
        }
        int air = (CARDS[e->card].flags & F_AIR) != 0;
        if ((air && !hit_air) || (!air && !hit_gnd)) {
            continue;
        }
        if (!c26x_unit_in(env, j, cx, cy, rad)) {
            continue;
        }
        if (push > 0.0f && !UNIT_EXT[e->card].ignore_push && CARDS[e->card].mass <= 5.0f
                && !(CARDS[e->card].flags & F_BUILDING)) {
            apply_knockback(e, cx, cy, push);
        }
        if (bid >= 0) {
            c26x_apply_buff(env, j, bid, btime, bscale, owner);
        }
        if (dmg > 0.0f) {
            damage_unit(env, owner, j, dmg, p0, p1);
        }
        hits++;
    }
    if (towers && hit_gnd) {
        for (int t = 0; t < 3; t++) {
            Tower* tw = &env->sides[enemy].towers[t];
            if (!tw->alive) {
                continue;
            }
            float rr = rad + tw->radius;
            if (c26_dist2(cx, cy, tw->x, tw->y) <= rr * rr) {
                if (bid >= 0) {
                    c26x_apply_buff_tower(tw, bid, btime);
                }
                if (dmg > 0.0f) {
                    damage_tower(env, owner, enemy, t, dmg * ct, from_spell, p0, p1);
                }
                hits++;
            }
        }
    }
    return hits;
}

// ---------- spawning ----------

static int spawn_unit_sc(Clash26* env, int owner, int card, float wx, float wy, float eq_val,
        float scale);

static int c26x_spawn(Clash26* env, int owner, int type, float wx, float wy, float eq, float scale) {
    if (type < 0) {
        return -1;
    }
    return spawn_unit_sc(env, owner, type, wx, wy, eq, scale);
}

static void c26x_spawn_ring(Clash26* env, int owner, int type, int cnt, float cx, float cy,
        float rad, float eq_each, float scale) {
    float dir = (owner == 0) ? 1.0f : -1.0f;
    if (cnt == 1) {
        c26x_spawn(env, owner, type, cx, cy, eq_each, scale);
        return;
    }
    if (rad <= 0.0f) {
        rad = (cnt <= 3) ? 0.7f : 1.0f;
    }
    for (int k = 0; k < cnt; k++) {
        float ang = 1.5707963f + 6.2831853f * (float)k / (float)cnt;
        c26x_spawn(env, owner, type, cx + cosf(ang) * rad, cy + dir * sinf(ang) * rad, eq_each, scale);
    }
}

static void c26x_zone(Clash26* env, int owner, int kind, int spec, float wx, float wy,
        float delay, float scale, int follow);

// Unit just spawned: generated-card state (spawners, fuses, riders, deploy zaps, champion).
static void c26x_on_spawn(Clash26* env, int ui, float scale) {
    Unit* u = &env->units[ui];
    u->scale = scale;
    for (int b = 0; b < C26_UNIT_BUFFS; b++) {
        u->buff_id[b] = -1;
    }
    u->spd_mul = 1.0f;
    u->hit_mul = 1.0f;
    u->parent = -1;
    u->cursed_by = -1;
    if (!c26x_gen(u->card)) {
        return;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    const CardSpec* cs = &CARDS[u->card];
    if (cs->hp <= 0.0f) {
        // Death bombs / bottles / containers: untouchable, then their death effect fires.
        u->hp = u->max_hp = 1.0f;
        u->fuse = fmaxf(cs->deploy_time, 0.05f);
    }
    if (x->spawn_type >= 0 && !x->spawn_attach) {
        u->spawn_timer = (x->spawn_start > 0.0f) ? x->spawn_start : 0.5f;
        u->spawn_left = 0;
    }
    u->mana_t = x->mana_gen_time;
    if (x->spawn_area >= 0) {
        c26x_zone(env, u->owner, 2, x->spawn_area, u->x, u->y, cs->deploy_time, scale, -1);
    }
    if (u->card < NUM_CARDS && CARD_EXT[u->card].champion) {
        env->sides[u->owner].champ_unit = ui;
        u->abil_cd = 0.0f;
    }
    if (x->spawn_attach && x->spawn_type >= 0) {
        for (int k = 0; k < x->spawn_number; k++) {
            int c = c26x_spawn(env, u->owner, x->spawn_type, u->x, u->y, 0.0f, scale);
            if (c >= 0) {
                env->units[c].parent = (int16_t)ui;
                env->units[c].deploy_timer = cs->deploy_time;
            }
        }
    }
}

// ---------- projectiles ----------

static void c26x_fire(Clash26* env, int owner, int spec, int src_unit, int src_card,
        float sx, float sy, float tx, float ty, int target, float scale) {
    const ProjSpec* ps = &PROJ_SPECS[spec];
    if (env->n_projs >= MAX_PROJS) {
        return;
    }
    Projectile* pr = &env->projs[env->n_projs++];
    memset(pr, 0, sizeof(*pr));
    pr->x = sx;
    pr->y = sy;
    pr->tx = tx;
    pr->ty = ty;
    pr->speed = (ps->speed > 0.0f) ? ps->speed : 20.0f;
    pr->dmg = ps->dmg * scale;
    pr->tower_dmg = pr->dmg * ps->ct;
    pr->radius = ps->radius;
    pr->pushback = ps->pushback;
    pr->scale = scale;
    pr->spec = (int16_t)spec;
    pr->src_card = (int16_t)src_card;
    pr->src_unit = (int16_t)src_unit;
    pr->target_unit = (int16_t)target;
    pr->alive = 1;
    pr->owner = (int8_t)owner;
    pr->hits_air = ps->aoe_air;
    pr->chain_left = (int16_t)ps->chain_cnt;
    float dx = tx - sx;
    float dy = ty - sy;
    float d = sqrtf(dx * dx + dy * dy);
    if (d < 1e-4f) {
        dx = 0.0f;
        dy = (owner == 0) ? 1.0f : -1.0f;
        d = 1.0f;
    }
    pr->dir_x = dx / d;
    pr->dir_y = dy / d;
    if (spec == PJ_FISHERMANPROJECTILE) {
        pr->kind = 8;
    } else if (ps->chain_cnt > 0) {
        pr->kind = 7;
    } else if (ps->range > 0.0f && ps->width > 0.0f && !ps->homing) {
        pr->kind = 6;
        pr->dist_left = (spec == PJ_AXEMANPROJECTILE) ? C26X_AXE_TRAVEL : ps->range;
        pr->radius = ps->width;
    } else {
        pr->kind = 5;
    }
}

static void c26x_reflect(Clash26* env, int victim_ui, int attacker_ui, float* p0, float* p1) {
    if (victim_ui < 0 || attacker_ui < 0) {
        return;
    }
    const Unit* v = &env->units[victim_ui];
    if (v->card != CARD_ELECTRO_GIANT) {
        return;
    }
    Unit* a = &env->units[attacker_ui];
    if (!a->alive || a->owner == v->owner) {
        return;
    }
    const UnitExt* x = &UNIT_EXT[CARD_ELECTRO_GIANT];
    float rr = x->refl_rad + CARDS[a->card].radius + CARDS[v->card].radius;
    if (c26_dist2(v->x, v->y, a->x, a->y) > rr * rr) {
        return;
    }
    c26x_apply_buff(env, attacker_ui, x->refl_buff, x->refl_buff_time, v->scale, v->owner);
    damage_unit(env, v->owner, attacker_ui, x->refl_dmg * v->scale, p0, p1);
}

// What happens where a generated projectile lands.
static void c26x_proj_impact(Clash26* env, const Projectile* hit, float* p0, float* p1) {
    const ProjSpec* ps = &PROJ_SPECS[hit->spec];
    int enemy = 1 - hit->owner;
    int spell = (hit->src_card >= 0 && hit->src_card < NUM_CARDS && c26x_is_spell_card(hit->src_card));
    if (ps->radius > 0.0f) {
        add_fx(env, hit->tx, hit->ty, ps->radius, (hit->src_card == CARD_GIANT_SNOWBALL) ? 2 : 1);
        int hits = c26x_area_hit(env, hit->owner, hit->tx, hit->ty, ps->radius, hit->dmg, ps->ct,
            ps->pushback, ps->aoe_air, ps->aoe_ground, ps->buff,
            ps->buff_time, hit->scale, 1, spell, p0, p1);
        if (spell && hits == 0) {
            add_owner_penalty(hit->owner, -c26_spell_whiff_pen(env), p0, p1);
        }
    } else if (hit->target_unit >= 0) {
        if (env->units[hit->target_unit].alive) {
            if (ps->buff >= 0) {
                c26x_apply_buff(env, hit->target_unit, ps->buff, ps->buff_time, hit->scale, hit->owner);
            }
            if (ps->pushback > 0.0f) {
                Unit* e = &env->units[hit->target_unit];
                if (!UNIT_EXT[e->card].ignore_push && !(CARDS[e->card].flags & F_BUILDING)) {
                    apply_knockback(e, hit->x - hit->dir_x, hit->y - hit->dir_y, ps->pushback);
                }
            }
            damage_unit(env, hit->owner, hit->target_unit, hit->dmg, p0, p1);
            c26x_reflect(env, hit->target_unit, hit->src_unit, p0, p1);
        }
    } else if (hit->target_unit <= -1 && hit->target_unit >= -3) {
        int t = -(hit->target_unit + 1);
        if (ps->buff >= 0) {
            c26x_apply_buff_tower(&env->sides[enemy].towers[t], ps->buff, ps->buff_time);
        }
        damage_tower(env, hit->owner, enemy, t, hit->tower_dmg, spell, p0, p1);
    }
    // Sparky pushes what it hits back.
    if (hit->src_unit >= 0 && hit->src_card == CARD_SPARKY && UNIT_EXT[CARD_SPARKY].atk_pushback > 0.0f) {
        for (int j = 0; j < env->units_hi; j++) {
            Unit* e = &env->units[j];
            if (e->alive && e->owner == enemy && !(CARDS[e->card].flags & (F_BUILDING | F_AIR))
                    && !UNIT_EXT[e->card].ignore_push && CARDS[e->card].mass <= 5.0f
                    && c26x_unit_in(env, j, hit->tx, hit->ty, ps->radius)) {
                apply_knockback(e, hit->x - hit->dir_x, hit->y - hit->dir_y, UNIT_EXT[CARD_SPARKY].atk_pushback);
            }
        }
    }
    if (ps->spawn_type >= 0) {
        float eq = (hit->src_card == CARD_ROYAL_DELIVERY) ? CARDS[CARD_ROYAL_DELIVERY].cost : 0.0f;
        c26x_spawn_ring(env, hit->owner, ps->spawn_type, ps->spawn_cnt > 0 ? ps->spawn_cnt : 1,
            hit->tx, hit->ty, 0.6f, eq, hit->scale);
    }
    if (ps->spawn_proj >= 0) {
        // Firecracker: the rocket bursts into a forward fan of sparks.
        int n = ps->spawn_proj_cnt > 0 ? ps->spawn_proj_cnt : 1;
        float base = atan2f(hit->dir_y, hit->dir_x);
        for (int k = 0; k < n; k++) {
            float a = base + C26X_FIRECRACKER_SPREAD * ((n > 1) ? (2.0f * k / (n - 1) - 1.0f) : 0.0f);
            float r = PROJ_SPECS[ps->spawn_proj].range;
            c26x_fire(env, hit->owner, ps->spawn_proj, -1, hit->src_card, hit->tx, hit->ty,
                hit->tx + cosf(a) * r, hit->ty + sinf(a) * r, -10, hit->scale);
        }
    }
    if (hit->src_card == CARD_HEAL_SPIRIT) {
        c26x_zone(env, hit->owner, 2, AR_HEALSPIRIT, hit->tx, hit->ty, 0.0f, hit->scale, -1);
    }
}

// Move and resolve one generated projectile (kinds 5..8). Returns 1 when it is finished.
static int c26x_proj_step(Clash26* env, Projectile* pr, float dt, float* p0, float* p1) {
    const ProjSpec* ps = &PROJ_SPECS[pr->spec];
    int enemy = 1 - pr->owner;
    if (pr->kind == 6) {
        // Piercing line (Bowler, Magic Archer, Hunter pellets, Executioner axe, Barbarian Barrel,
        // Firecracker sparks): hits each enemy it passes once.
        float step = pr->speed * dt;
        pr->x += pr->dir_x * step;
        pr->y += pr->dir_y * step;
        pr->dist_left -= step;
        float wy = (ps->radius_y > 0.0f) ? ps->radius_y : pr->radius;
        for (int j = 0; j < env->units_hi; j++) {
            Unit* e = &env->units[j];
            if (!e->alive || e->hidden || e->owner != enemy || e->fuse > 0.0f || e->parent >= 0) {
                continue;
            }
            if (pr->hit_mask[j >> 5] & (1u << (j & 31))) {
                continue;
            }
            int air = (CARDS[e->card].flags & F_AIR) != 0;
            if ((air && !ps->aoe_air) || (!air && !ps->aoe_ground)) {
                continue;
            }
            float er = CARDS[e->card].radius;
            float hx = (ps->radius_y > 0.0f) ? pr->radius : pr->radius;
            if (ps->radius_y > 0.0f) {
                if (fabsf(e->x - pr->x) > hx + er || fabsf(e->y - pr->y) > wy + er) {
                    continue;
                }
            } else if (c26_dist2(e->x, e->y, pr->x, pr->y) > (pr->radius + er) * (pr->radius + er)) {
                continue;
            }
            pr->hit_mask[j >> 5] |= 1u << (j & 31);
            if (pr->pushback > 0.0f && !UNIT_EXT[e->card].ignore_push && !(CARDS[e->card].flags & F_BUILDING)
                    && CARDS[e->card].mass <= 5.0f) {
                e->x = c26_clamp(e->x + pr->dir_x * pr->pushback, 0.5f, ARENA_W - 0.5f);
                e->y = c26_clamp(e->y + pr->dir_y * pr->pushback, 0.5f, ARENA_H - 0.5f);
                interrupt_unit(e);
            }
            if (ps->buff >= 0) {
                c26x_apply_buff(env, j, ps->buff, ps->buff_time, pr->scale, pr->owner);
            }
            damage_unit(env, pr->owner, j, pr->dmg, p0, p1);
            if (ps->scatter && pr->spec == PJ_HUNTERPROJECTILE) {
                return 1;   // shotgun pellets stop at their first target
            }
        }
        if (ps->aoe_ground) {
            for (int t = 0; t < 3; t++) {
                Tower* tw = &env->sides[enemy].towers[t];
                if (!tw->alive || (pr->hit_tower_mask & (1u << t))) {
                    continue;
                }
                float rr = pr->radius + tw->radius;
                if (c26_dist2(tw->x, tw->y, pr->x, pr->y) <= rr * rr) {
                    pr->hit_tower_mask |= (uint8_t)(1u << t);
                    damage_tower(env, pr->owner, enemy, t, pr->tower_dmg, 0, p0, p1);
                    if (pr->spec == PJ_HUNTERPROJECTILE) {
                        return 1;
                    }
                }
            }
        }
        if (pr->dist_left <= 0.0f || pr->x < 0.0f || pr->x > ARENA_W || pr->y < 0.0f || pr->y > ARENA_H) {
            if (pr->spec == PJ_AXEMANPROJECTILE && !pr->returning) {
                pr->returning = 1;
                memset(pr->hit_mask, 0, sizeof(pr->hit_mask));
                pr->hit_tower_mask = 0;
                pr->dir_x = -pr->dir_x;
                pr->dir_y = -pr->dir_y;
                pr->dist_left = C26X_AXE_TRAVEL;
                return 0;
            }
            if (pr->spec == PJ_BARBLOGPROJECTILEROLLING && ps->spawn_type >= 0) {
                c26x_spawn(env, pr->owner, ps->spawn_type, pr->x - pr->dir_x * 0.5f,
                    pr->y - pr->dir_y * 0.5f, 0.0f, pr->scale);
            }
            return 1;
        }
        return 0;
    }
    // Homing / aimed projectiles (5), chain lightning (7), Fisherman hook (8).
    if (pr->target_unit >= 0 && env->units[pr->target_unit].alive
            && (ps->homing || pr->kind == 7 || pr->kind == 8)) {
        pr->tx = env->units[pr->target_unit].x;
        pr->ty = env->units[pr->target_unit].y;
    }
    float dx = pr->tx - pr->x;
    float dy = pr->ty - pr->y;
    float d2 = dx * dx + dy * dy;
    float step = pr->speed * dt;
    if (d2 > step * step) {
        float d = sqrtf(d2);
        pr->dir_x = dx / d;
        pr->dir_y = dy / d;
        pr->x += pr->dir_x * step;
        pr->y += pr->dir_y * step;
        return 0;
    }
    pr->x = pr->tx;
    pr->y = pr->ty;
    if (pr->kind == 8) {
        // Hook: pull a troop to the Fisherman, or the Fisherman to a building / tower.
        int src = pr->src_unit;
        if (src < 0 || !env->units[src].alive) {
            return 1;
        }
        Unit* f = &env->units[src];
        if (pr->target_unit >= 0 && env->units[pr->target_unit].alive) {
            Unit* e = &env->units[pr->target_unit];
            if (CARDS[e->card].flags & F_BUILDING) {
                f->x = e->x - pr->dir_x * (CARDS[e->card].radius + 0.6f);
                f->y = e->y - pr->dir_y * (CARDS[e->card].radius + 0.6f);
            } else {
                e->x = c26_clamp(f->x + pr->dir_x * C26X_HOOK_LAND, 0.5f, ARENA_W - 0.5f);
                e->y = c26_clamp(f->y + pr->dir_y * C26X_HOOK_LAND, 0.5f, ARENA_H - 0.5f);
                interrupt_unit(e);
                c26x_apply_buff(env, pr->target_unit, ps->buff, ps->buff_time, pr->scale, pr->owner);
            }
        } else if (pr->target_unit <= -1 && pr->target_unit >= -3) {
            Tower* tw = &env->sides[enemy].towers[-(pr->target_unit + 1)];
            f->x = tw->x - pr->dir_x * (tw->radius + 0.6f);
            f->y = tw->y - pr->dir_y * (tw->radius + 0.6f);
        }
        interrupt_unit(f);
        return 1;
    }
    if (pr->kind == 7) {
        // Chain: hit, stun, jump to the nearest enemy not hit yet.
        if (pr->target_unit >= 0 && env->units[pr->target_unit].alive) {
            int tu = pr->target_unit;
            pr->hit_mask[tu >> 5] |= 1u << (tu & 31);
            c26x_apply_buff(env, tu, ps->buff, ps->buff_time, pr->scale, pr->owner);
            damage_unit(env, pr->owner, tu, pr->dmg, p0, p1);
        } else if (pr->target_unit <= -1 && pr->target_unit >= -3) {
            int t = -(pr->target_unit + 1);
            pr->hit_tower_mask |= (uint8_t)(1u << t);
            c26x_apply_buff_tower(&env->sides[enemy].towers[t], ps->buff, ps->buff_time);
            damage_tower(env, pr->owner, enemy, t, pr->dmg, 0, p0, p1);
        }
        if (--pr->chain_left <= 0) {
            return 1;
        }
        float best = ps->chain_rad * ps->chain_rad;
        int nu = -1, nt = -1;
        for (int j = 0; j < env->units_hi; j++) {
            const Unit* e = &env->units[j];
            if (!e->alive || e->hidden || e->owner != enemy || e->fuse > 0.0f || e->parent >= 0
                    || (pr->hit_mask[j >> 5] & (1u << (j & 31)))) {
                continue;
            }
            float dd = c26_dist2(pr->x, pr->y, e->x, e->y);
            if (dd < best) {
                best = dd;
                nu = j;
            }
        }
        for (int t = 0; t < 3; t++) {
            const Tower* tw = &env->sides[enemy].towers[t];
            if (!tw->alive || (pr->hit_tower_mask & (1u << t))) {
                continue;
            }
            float dd = c26_dist2(pr->x, pr->y, tw->x, tw->y);
            if (dd < best) {
                best = dd;
                nu = -1;
                nt = t;
            }
        }
        if (nu < 0 && nt < 0) {
            return 1;
        }
        pr->target_unit = (int16_t)((nu >= 0) ? nu : -(nt + 1));
        pr->tx = (nu >= 0) ? env->units[nu].x : env->sides[enemy].towers[nt].x;
        pr->ty = (nu >= 0) ? env->units[nu].y : env->sides[enemy].towers[nt].y;
        return 0;
    }
    c26x_proj_impact(env, pr, p0, p1);
    return 1;
}

// Monk's deflect: enemy shots entering his bubble turn around toward their shooter.
static void c26x_deflect(Clash26* env, Projectile* pr) {
    if (pr->kind != 0 && pr->kind != 3 && pr->kind != 5) {
        return;
    }
    for (int i = 0; i < env->n_zones; i++) {
        const AreaZone* z = &env->zones[i];
        if (z->kind != 2 || z->spec != AR_DEFLECT || z->owner == pr->owner) {
            continue;
        }
        if (c26_dist2(z->x, z->y, pr->x, pr->y) <= z->radius * z->radius) {
            pr->owner = z->owner;
            if (pr->src_unit >= 0 && env->units[pr->src_unit].alive) {
                pr->target_unit = pr->src_unit;
            } else {
                pr->target_unit = -10;
            }
            pr->src_unit = -1;
            return;
        }
    }
}

// ---------- zones (area effects) ----------

static void c26x_zone(Clash26* env, int owner, int kind, int spec, float wx, float wy,
        float delay, float scale, int follow) {
    if (env->n_zones >= MAX_ZONES) {
        return;
    }
    AreaZone* z = &env->zones[env->n_zones++];
    memset(z, 0, sizeof(*z));
    z->x = wx;
    z->y = wy;
    z->owner = (int8_t)owner;
    z->kind = (int8_t)kind;
    z->spec = (int16_t)spec;
    z->scale = scale;
    z->follow = (int16_t)follow;
    z->src_card = -1;      // set by c26x_execute_card for spells (spell reward)
    z->active = 1;
    z->tick_cd = delay;   // start delay (deploy zaps land with their unit)
    z->age = 0.0f;
    z->hit_cd = 0.0f;
    if (kind == 2) {
        const AreaSpec* a = &AREA_SPECS[spec];
        z->radius = a->radius;
        z->life = fmaxf(a->life, 0.001f);
        z->timer = z->life + delay;
        z->spawn_cd = a->spawn_init_delay;
        z->spawn_left = (a->spawn_type >= 0) ? 999 : 0;
    } else {   // kind 4: delayed projectile impact at a point (Mega Knight landing, Royal Delivery)
        z->timer = delay;
        z->radius = PROJ_SPECS[spec].radius;
    }
}

static void c26x_clone_area(Clash26* env, const AreaZone* z) {
    int n = env->units_hi;
    for (int j = 0; j < n; j++) {
        Unit* e = &env->units[j];
        if (!e->alive || e->owner != z->owner || e->is_clone || e->parent >= 0 || e->fuse > 0.0f
                || (CARDS[e->card].flags & F_BUILDING)
                || (e->card < NUM_CARDS && CARD_EXT[e->card].champion)) {
            continue;
        }
        if (!c26x_unit_in(env, j, z->x, z->y, z->radius)) {
            continue;
        }
        float ox = e->x;
        e->x = c26_clamp(ox - 0.45f, 0.5f, ARENA_W - 0.5f);
        int c = c26x_spawn(env, e->owner, e->card, ox + 0.45f, e->y, 0.0f, e->scale);
        if (c >= 0) {
            Unit* k = &env->units[c];
            k->hp = k->max_hp = 1.0f;
            k->shield = k->max_shield = 0.0f;
            k->deploy_timer = 0.0f;
            k->is_clone = 1;
        }
    }
}

// Returns 1 when the zone is finished. Clock: tick_cd = start delay, age = time since start,
// hit_cd = time to the next periodic application (Rage / Earthquake / Tornado refresh).
static int c26x_zone_step(Clash26* env, AreaZone* z, float dt, float* p0, float* p1) {
    if (z->kind == 4) {
        z->timer -= dt;
        if (z->timer > 0.0f) {
            return 0;
        }
        Projectile hit;
        memset(&hit, 0, sizeof(hit));
        hit.x = hit.tx = z->x;
        hit.y = hit.ty = z->y;
        hit.dir_y = (z->owner == 0) ? 1.0f : -1.0f;
        hit.dmg = PROJ_SPECS[z->spec].dmg * z->scale;
        hit.tower_dmg = hit.dmg * PROJ_SPECS[z->spec].ct;
        hit.scale = z->scale;
        hit.spec = z->spec;
        hit.src_card = (z->spec == PJ_ROYALDELIVERYPROJECTILE) ? CARD_ROYAL_DELIVERY : CARD_MEGA_KNIGHT;
        hit.src_unit = -1;
        hit.target_unit = -10;
        hit.owner = z->owner;
        c26x_proj_impact(env, &hit, p0, p1);
        return 1;
    }
    const AreaSpec* a = &AREA_SPECS[z->spec];
    if (z->follow >= 0) {
        const Unit* f = &env->units[z->follow];
        if (!f->alive) {
            if (z->spec == AR_DEFLECT) {
                return 1;
            }
            z->follow = -1;
        } else {
            z->x = f->x;
            z->y = f->y;
        }
    }
    if (z->tick_cd > 0.0f) {
        z->tick_cd -= dt;
        return 0;
    }
    float prev_age = z->age;
    z->age += dt;
    if (a->clone) {
        c26x_clone_area(env, z);
        return 1;
    }
    const BuffSpec* bs = (a->buff >= 0) ? &BUFF_SPECS[a->buff] : NULL;
    // Tornado pulls enemies toward its centre every substep.
    if (a->controls_buff) {
        for (int j = 0; j < env->units_hi; j++) {
            Unit* e = &env->units[j];
            if (!e->alive || e->owner == z->owner || e->hidden || e->parent >= 0 || e->fuse > 0.0f
                    || (CARDS[e->card].flags & F_BUILDING) || !c26x_unit_in(env, j, z->x, z->y, z->radius)) {
                continue;
            }
            float dx = z->x - e->x;
            float dy = z->y - e->y;
            float d = sqrtf(dx * dx + dy * dy);
            if (d > 0.05f) {
                float pull = fminf(d, C26X_TORNADO_PULL * dt);
                e->x = c26_clamp(e->x + dx / d * pull, 0.5f, ARENA_W - 0.5f);
                e->y = c26_clamp(e->y + dy / d * pull, 0.5f, ARENA_H - 0.5f);
            }
        }
    }
    // Instant damage on the first substep; buff (re)applied every hit_speed.
    int first = (prev_age <= 0.0f);
    z->hit_cd -= dt;
    if (first || (a->hit_speed > 0.0f && z->hit_cd <= 0.0f)) {
        z->hit_cd = (a->hit_speed > 0.0f) ? a->hit_speed : 1e9f;
        if (a->only_own) {
            for (int j = 0; j < env->units_hi; j++) {
                Unit* e = &env->units[j];
                if (!e->alive || e->owner != z->owner || e->fuse > 0.0f || a->buff < 0) {
                    continue;
                }
                if (a->ignore_bld && (CARDS[e->card].flags & F_BUILDING)) {
                    continue;
                }
                int air = (CARDS[e->card].flags & F_AIR) != 0;
                if ((air && !a->hits_air) || (!air && !a->hits_ground)) {
                    continue;
                }
                if (c26x_unit_in(env, j, z->x, z->y, z->radius)) {
                    c26x_apply_buff(env, j, a->buff, a->buff_time, z->scale, z->owner);
                }
            }
        } else if (a->dmg > 0.0f || a->buff >= 0 || a->pushback > 0.0f) {
            float dmg = first ? a->dmg * z->scale : 0.0f;
            int hits = c26x_area_hit(env, z->owner, z->x, z->y, z->radius, dmg, a->ct,
                first ? a->pushback : 0.0f, a->hits_air, a->hits_ground, a->buff, a->buff_time,
                z->scale, !a->ignore_bld, 1, p0, p1);
            if (hits > 0) {
                z->hit_any |= 1;
            }
        }
    }
    // Damage over time from the zone's buff (Tornado, Earthquake): one tick per hit_frequency.
    if (bs && bs->dps > 0.0f && !a->only_own) {
        float freq = (bs->hit_freq > 0.0f) ? bs->hit_freq : 1.0f;
        // Ticks land at freq, 2*freq, ... up to the end (Earthquake 3 s -> 3 hits, Tornado 2).
        int ticks = (int)floorf(fminf(z->age, z->life + 1e-4f) / freq) - (int)floorf(prev_age / freq);
        int enemy = 1 - z->owner;
        for (int k = 0; k < ticks; k++) {
            float per = bs->dps * freq * z->scale;
            for (int j = 0; j < env->units_hi; j++) {
                Unit* e = &env->units[j];
                if (!e->alive || e->owner != enemy || e->hidden || e->fuse > 0.0f || e->parent >= 0) {
                    continue;
                }
                int air = (CARDS[e->card].flags & F_AIR) != 0;
                if ((air && !a->hits_air) || (!air && !a->hits_ground)) {
                    continue;
                }
                if (!c26x_unit_in(env, j, z->x, z->y, z->radius)) {
                    continue;
                }
                float m = (CARDS[e->card].flags & F_BUILDING) ? (1.0f + bs->bld_pct) : 1.0f;
                damage_unit(env, z->owner, j, per * m, p0, p1);
                z->hit_any |= 1;
            }
            if (a->hits_ground) {
                for (int t = 0; t < 3; t++) {
                    Tower* tw = &env->sides[enemy].towers[t];
                    float rr = z->radius + tw->radius;
                    if (tw->alive && c26_dist2(z->x, z->y, tw->x, tw->y) <= rr * rr) {
                        damage_tower(env, z->owner, enemy, t, per * bs->ct, 1, p0, p1);
                        z->hit_any |= 1;
                    }
                }
            }
        }
    }
    // Spawning zones (Graveyard, Skeleton King's souls).
    if (a->spawn_type >= 0 && z->spawn_left > 0) {
        z->spawn_cd -= dt;
        while (z->spawn_cd <= 0.0f && z->spawn_left > 0) {
            z->spawn_cd += (a->spawn_interval > 0.0f) ? a->spawn_interval : 0.5f;
            float ang = 6.2831853f * (float)(rand_r(&env->rng) % 1000u) / 1000.0f;
            float r = z->radius * sqrtf((float)(rand_r(&env->rng) % 1000u) / 1000.0f);
            c26x_spawn(env, z->owner, a->spawn_type, c26_clamp(z->x + cosf(ang) * r, 0.5f, ARENA_W - 0.5f),
                c26_clamp(z->y + sinf(ang) * r, 0.5f, ARENA_H - 0.5f), 0.0f, z->scale);
            z->spawn_left--;
        }
    }
    // Royal Delivery: the crate lands after its initial delay.
    if (a->proj >= 0 && !(z->hit_any & 4) && z->age >= fminf(a->spawn_init_delay, z->life) - 1e-4f) {
        z->hit_any |= 4;
        c26x_zone(env, z->owner, 4, a->proj, z->x, z->y, 0.0f, z->scale, -1);
    }
    if (z->age >= z->life || (a->spawn_type >= 0 && z->spawn_left <= 0)) {
        int offensive = !a->only_own && (a->dmg > 0.0f || (bs && bs->dps > 0.0f) || a->buff >= 0);
        if (offensive && !(z->hit_any & 1) && z->follow < 0 && a->proj < 0) {
            add_owner_penalty(z->owner, -c26_spell_whiff_pen(env), p0, p1);
        }
        return 1;
    }
    return 0;
}

// ---------- death ----------

static void c26x_on_death(Clash26* env, int ui, float* p0, float* p1) {
    // Work on a copy: death spawns may reuse this slot while we are still resolving.
    const Unit dead = env->units[ui];
    const Unit* u = &dead;
    int owner = u->owner;
    int enemy = 1 - owner;
    float ux = u->x, uy = u->y;
    if (env->sides[owner].champ_unit == ui) {
        env->sides[owner].champ_unit = -1;
    }
    // Riders die with their mount (Goblin Giant's spear goblins drop to the ground).
    for (int j = 0; j < env->units_hi; j++) {
        if (env->units[j].alive && env->units[j].parent == ui) {
            env->units[j].parent = -1;
            c26x_kill(env, j, p0, p1);
        }
    }
    int troop = !(CARDS[u->card].flags & F_BUILDING) && u->fuse <= 0.0f;
    if (troop && u->cursed_by >= 0 && u->cursed_by != owner && u->card != TOK_VOODOO_HOG) {
        c26x_spawn(env, u->cursed_by, TOK_VOODOO_HOG, ux, uy, 0.0f,
            env->sides[(int)u->cursed_by].card_scale[CARD_MOTHER_WITCH]);
    }
    if (troop && !u->is_clone) {
        // Skeleton King collects the souls of troops dying near him.
        for (int s = 0; s < 2; s++) {
            int k = env->sides[s].champ_unit;
            if (k >= 0 && k != ui && env->units[k].alive && env->units[k].card == CARD_SKELETON_KING
                    && c26_dist2(ux, uy, env->units[k].x, env->units[k].y) <= C26X_SOUL_RADIUS * C26X_SOUL_RADIUS
                    && env->units[k].souls < C26X_SK_MAX_SOULS) {
                env->units[k].souls++;
            }
        }
    }
    if (!c26x_gen(u->card)) {
        return;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    const CardSpec* cs = &CARDS[u->card];
    if (cs->death_dmg > 0.0f) {
        add_fx(env, ux, uy, cs->death_rad, 1);
        c26x_area_hit(env, owner, ux, uy, cs->death_rad, cs->death_dmg * u->scale, cs->tower_dmg_mul,
            x->death_push, (cs->flags & F_ATK_AIR) != 0, 1, -1, 0.0f, u->scale, 1, 0, p0, p1);
    }
    if (x->death_proj >= 0) {
        Projectile hit;
        memset(&hit, 0, sizeof(hit));
        hit.x = hit.tx = ux;
        hit.y = hit.ty = uy;
        hit.dir_y = (owner == 0) ? 1.0f : -1.0f;
        hit.spec = x->death_proj;
        hit.dmg = PROJ_SPECS[x->death_proj].dmg * u->scale;
        hit.tower_dmg = hit.dmg * PROJ_SPECS[x->death_proj].ct;
        hit.scale = u->scale;
        hit.src_card = u->card;
        hit.src_unit = -1;
        hit.target_unit = -10;
        hit.owner = (int8_t)owner;
        c26x_proj_impact(env, &hit, p0, p1);
    }
    if (x->mana_death_opp > 0.0f && !u->is_clone) {
        env->sides[enemy].elixir = fminf(MAX_ELIXIR, env->sides[enemy].elixir + x->mana_death_opp);
    }
    if (x->mana_death_self > 0.0f) {
        env->sides[owner].elixir = fminf(MAX_ELIXIR, env->sides[owner].elixir + x->mana_death_self);
    }
    if (u->card == TOK_RAGE_BARBARIAN_BOTTLE) {
        c26x_zone(env, owner, 2, AR_RAGE, ux, uy, 0.0f, u->scale, -1);
    }
}

// ---------- per-unit update ----------

static void c26x_start_dash(Unit* u, float tx, float ty) {
    const UnitExt* x = &UNIT_EXT[u->card];
    float d = sqrtf(c26_dist2(u->x, u->y, tx, ty));
    float spd = (x->jump_speed > 0.0f) ? x->jump_speed : 6.0f;
    u->dash_t = d / spd + x->dash_land;
    u->dash_tx = tx;
    u->dash_ty = ty;
    u->immune_t = fmaxf(u->immune_t, x->dash_immune > 0.0f ? u->dash_t : 0.0f);
    u->target_kind = 0;
    u->target_idx = -1;
}

static int c26x_nearest_enemy(const Clash26* env, const Unit* u, float max_d, int ground_only,
        int exclude) {
    int best = -1;
    float bd = max_d * max_d;
    for (int j = 0; j < env->units_hi; j++) {
        const Unit* e = &env->units[j];
        if (!e->alive || e->owner == u->owner || e->hidden || e->invisible || e->fuse > 0.0f
                || e->parent >= 0 || j == exclude) {
            continue;
        }
        if (ground_only && (CARDS[e->card].flags & F_AIR)) {
            continue;
        }
        float dd = c26_dist2(u->x, u->y, e->x, e->y);
        if (dd < bd) {
            bd = dd;
            best = j;
        }
    }
    return best;
}

static int c26x_dash_step(Clash26* env, int ui, float dt, float* p0, float* p1) {
    // Dash / jump in flight: move straight to the landing point, then hit.
    Unit* u = &env->units[ui];
    const UnitExt* x = &UNIT_EXT[u->card];
    {
        float spd = (x->jump_speed > 0.0f) ? x->jump_speed : 6.0f;
        float dx = u->dash_tx - u->x;
        float dy = u->dash_ty - u->y;
        float d = sqrtf(dx * dx + dy * dy);
        float step = spd * dt;
        if (d > step) {
            u->x += dx / d * step;
            u->y += dy / d * step;
        } else {
            u->x = u->dash_tx;
            u->y = u->dash_ty;
        }
        u->dash_t -= dt;
        if (u->dash_t <= 0.0f || d <= step) {
            u->dash_t = 0.0f;
            int enemy = 1 - u->owner;
            float dd = x->dash_dmg * u->scale;
            if (x->dash_rad > 0.0f) {
                add_fx(env, u->x, u->y, x->dash_rad, 1);
                c26x_area_hit(env, u->owner, u->x, u->y, x->dash_rad, dd, 1.0f, x->dash_push, 0, 1,
                    -1, 0.0f, u->scale, 1, 0, p0, p1);
            } else {
                int t = c26x_nearest_enemy(env, u, CARDS[u->card].radius + 1.6f, 1, -1);
                u->dash_last = (int16_t)t;
                if (t >= 0) {
                    if (x->dash_push > 0.0f && !UNIT_EXT[env->units[t].card].ignore_push
                            && CARDS[env->units[t].card].mass <= 5.0f) {
                        apply_knockback(&env->units[t], u->x, u->y, x->dash_push);
                    }
                    damage_unit(env, u->owner, t, dd, p0, p1);
                } else {
                    for (int k = 0; k < 3; k++) {
                        Tower* tw = &env->sides[enemy].towers[k];
                        float rr = tw->radius + CARDS[u->card].radius + 0.8f;
                        if (tw->alive && c26_dist2(u->x, u->y, tw->x, tw->y) <= rr * rr) {
                            damage_tower(env, u->owner, enemy, k, dd, 0, p0, p1);
                            break;
                        }
                    }
                }
            }
            u->dash_cd = x->dash_cd;
            u->attack_cd = fmaxf(u->attack_cd, CARDS[u->card].first_hit * 0.5f);
            if (u->chain_left > 0) {
                // Golden Knight ability: keep dashing through nearby enemies.
                u->chain_left--;
                int t = c26x_nearest_enemy(env, u, x->dash_secondary, 1, u->dash_last);
                if (t >= 0 && u->chain_left > 0) {
                    c26x_start_dash(u, env->units[t].x, env->units[t].y);
                } else {
                    u->chain_left = 0;
                }
            }
        }
        return 1;
    }
}

// Called every substep for every live unit before the core update. Returns 1 to skip the
// core movement / combat for this unit this substep.
static int c26x_unit_pre(Clash26* env, int ui, float dt, float* p0, float* p1) {
    Unit* u = &env->units[ui];
    int any_buff = u->buff_id[0] >= 0 || u->buff_id[1] >= 0 || u->buff_id[2] >= 0;
    if (any_buff || u->invisible || u->spd_mul != 1.0f || u->hit_mul != 1.0f) {
        c26x_update_buffs(env, ui, dt);
    }
    if (u->immune_t > 0.0f) {
        u->immune_t -= dt;
    }
    if (u->fuse > 0.0f) {
        u->fuse -= dt;
        if (u->fuse <= 0.0f) {
            c26x_kill(env, ui, p0, p1);
        }
        return 1;
    }
    if (u->parent >= 0) {
        const Unit* m = &env->units[u->parent];
        if (!m->alive) {
            u->parent = -1;
        } else {
            u->x = m->x;
            u->y = m->y;
        }
    }
    if (!c26x_gen(u->card) || u->deploy_timer > 0.0f || u->dash_t <= 0.0f) {
        return 0;
    }
    return c26x_dash_step(env, ui, dt, p0, p1);
}

// After the core's deploy / lifetime / freeze handling: timers, idle buffs, elixir, spawner
// waves. Returns 1 to skip movement and combat (pure spawners, collectors, cages).
static int c26x_unit_mid(Clash26* env, int ui, float dt, float* p0, float* p1) {
    Unit* u = &env->units[ui];
    if (!c26x_gen(u->card)) {
        return 0;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    (void)p0;
    (void)p1;
    if (u->abil_cd > 0.0f) {
        u->abil_cd -= dt;
    }
    if (u->abil_t > 0.0f) {
        u->abil_t -= dt;
    }
    if (u->dash_cd > 0.0f) {
        u->dash_cd -= dt;
    }
    if (u->special_cd > 0.0f) {
        u->special_cd -= dt;
    }
    u->idle_t += dt;
    if (x->buff_idle >= 0 && u->idle_t >= x->buff_idle_time && u->freeze_timer <= 0.0f) {
        c26x_apply_buff(env, ui, x->buff_idle, 0.3f, u->scale, u->owner);
    }
    if (x->mana_gen_time > 0.0f) {
        u->mana_t -= dt;
        if (u->mana_t <= 0.0f) {
            u->mana_t += x->mana_gen_time;
            Side* s = &env->sides[u->owner];
            s->elixir = fminf(MAX_ELIXIR, s->elixir + x->mana_gen_amt);
        }
    }
    // Generic spawner waves (huts, Furnace, Night Witch, Goblin Drill, Phoenix Egg).
    if (x->spawn_type >= 0 && !x->spawn_attach && u->freeze_timer <= 0.0f) {
        u->spawn_timer -= dt * (u->hit_mul > 0.0f ? u->hit_mul : 0.0f);
        if (u->spawn_timer <= 0.0f) {
            if (u->spawn_left <= 0) {
                u->spawn_left = (int16_t)(x->spawn_number > 0 ? x->spawn_number : 1);
            }
            float dir = (u->owner == 0) ? 1.0f : -1.0f;
            float r = (x->spawn_radius > 0.0f) ? x->spawn_radius : CARDS[u->card].radius + 0.4f;
            float ang = 1.5707963f + 6.2831853f * (float)u->spawned / 3.0f;
            c26x_spawn(env, u->owner, x->spawn_type, u->x + cosf(ang) * r * 0.6f,
                u->y + dir * fabsf(sinf(ang)) * r, 0.0f, u->scale);
            u->spawned++;
            u->spawn_left--;
            u->spawn_timer = (u->spawn_left > 0 && x->spawn_interval > 0.0f) ? x->spawn_interval
                : x->spawn_pause;
            if (x->spawn_limit > 0 && u->spawned >= x->spawn_limit && x->destroy_at_limit) {
                u->alive = 0;
                u->hp = 0.0f;
                return 1;
            }
        }
    }
    if (CARDS[u->card].dmg <= 0.0f && x->proj < 0 && !x->kamikaze && x->proj_special < 0
            && x->multi_targets <= 0) {
        return 1;   // pure spawners / collectors / cages do not fight
    }
    return 0;
}

// Before moving toward an out-of-range target: start a dash / jump / hook when in window.
static int c26x_try_dash(Clash26* env, int ui, int best_ui, int best_ti, float tx, float ty,
        float best_d) {
    Unit* u = &env->units[ui];
    if (!c26x_gen(u->card) || u->parent >= 0) {
        return 0;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    if (x->proj_special >= 0 && u->special_cd <= 0.0f && best_d >= x->special_min_range
            && best_d <= x->special_range) {
        int tgt = (best_ui >= 0) ? best_ui : -(best_ti + 1);
        c26x_fire(env, u->owner, x->proj_special, ui, u->card, u->x, u->y, tx, ty, tgt, u->scale);
        u->special_cd = 1e9f;   // one hook per life
        return 1;
    }
    if (x->dash_max > 0.0f && u->dash_cd <= 0.0f && best_d >= x->dash_min && best_d <= x->dash_max
            && (best_ui >= 0) && !(CARDS[env->units[best_ui].card].flags & F_AIR)) {
        float rr = CARDS[u->card].radius + CARDS[env->units[best_ui].card].radius;
        float dx = tx - u->x, dy = ty - u->y;
        float d = sqrtf(dx * dx + dy * dy);
        c26x_start_dash(u, tx - dx / d * rr, ty - dy / d * rr);
        return 1;
    }
    return 0;
}

// Attack of a generated unit whose target is in range. Returns 1 (handled) for every
// generated unit; the core handles the 45 hand-tuned ones.
static int c26x_attack(Clash26* env, int ui, int best_ui, int best_ti, float tx, float ty,
        float* p0, float* p1) {
    Unit* u = &env->units[ui];
    if (!c26x_gen(u->card)) {
        return 0;
    }
    if (u->attack_cd > 0.0f) {
        return 1;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    const CardSpec* cs = &CARDS[u->card];
    int enemy = 1 - u->owner;
    int tgt = (best_ui >= 0) ? best_ui : -(best_ti + 1);
    u->attack_cd = cs->hit_speed;
    u->idle_t = 0.0f;
    if (u->invisible && u->card == CARD_ROYAL_GHOST) {
        for (int b = 0; b < C26_UNIT_BUFFS; b++) {
            if (u->buff_id[b] == BF_INVISIBILITY) {
                u->buff_id[b] = -1;
            }
        }
        u->invisible = 0;
    }
    if (x->kamikaze) {
        if (x->proj >= 0) {
            c26x_fire(env, u->owner, x->proj, -1, u->card, u->x, u->y, tx, ty, tgt, u->scale);
        }
        c26x_kill(env, ui, p0, p1);
        return 1;
    }
    // Damage of this hit: ramping beams (Inferno Dragon, Mighty Miner) and Monk's combo.
    float dmg = cs->dmg;
    float push = 0.0f;
    if (x->var_d2 > 0.0f && x->var_t1 > 0.0f) {
        dmg = (u->ramp_time >= x->var_t1 + x->var_t2) ? x->var_d3
            : ((u->ramp_time >= x->var_t1) ? x->var_d2 : cs->dmg);
    } else if (x->var_d3 > 0.0f) {
        u->combo = (int8_t)((u->combo + 1) % 3);
        if (u->combo == 0) {
            dmg = x->var_d3;
            push = x->melee_push3;
        }
    }
    if ((cs->flags & F_CHARGE) && u->charge_dist >= CHARGE_DIST_REQ) {
        dmg = (x->dmg_special > 0.0f) ? x->dmg_special : 2.0f * dmg;
        u->charge_dist = 0.0f;
    }
    dmg *= u->scale;
    if (x->proj >= 0) {
        if (x->multi_proj > 1) {
            float base = atan2f(ty - u->y, tx - u->x);
            for (int k = 0; k < x->multi_proj; k++) {
                float a = base + C26X_HUNTER_SPREAD * (2.0f * (float)k / (float)(x->multi_proj - 1) - 1.0f);
                float r = PROJ_SPECS[x->proj].range;
                c26x_fire(env, u->owner, x->proj, ui, u->card, u->x, u->y, u->x + cosf(a) * r,
                    u->y + sinf(a) * r, -10, u->scale);
            }
        } else {
            c26x_fire(env, u->owner, x->proj, ui, u->card, u->x, u->y, tx, ty, tgt, u->scale);
        }
        if (u->card == CARD_FIRECRACKER && x->atk_pushback > 0.0f) {
            float dx = u->x - tx, dy = u->y - ty;
            float d = sqrtf(dx * dx + dy * dy);
            if (d > 1e-3f) {
                u->x = c26_clamp(u->x + dx / d * x->atk_pushback, 0.5f, ARENA_W - 0.5f);
                u->y = c26_clamp(u->y + dy / d * x->atk_pushback, 0.5f, ARENA_H - 0.5f);
            }
        }
    } else if (x->multi_targets > 1) {
        // Electro Wizard: zaps its target and the next closest enemy in range.
        int done[4] = {-99, -99, -99, -99};
        for (int k = 0; k < x->multi_targets && k < 4; k++) {
            int pick = (k == 0) ? tgt : -99;
            if (k > 0) {
                float bd = (cs->range + cs->radius + 1.0f) * (cs->range + cs->radius + 1.0f);
                for (int j = 0; j < env->units_hi; j++) {
                    const Unit* e = &env->units[j];
                    if (!e->alive || e->owner != enemy || !unit_can_hit(cs, e) || e->fuse > 0.0f
                            || e->parent >= 0 || j == done[0]) {
                        continue;
                    }
                    float dd = c26_dist2(u->x, u->y, e->x, e->y);
                    if (dd < bd) {
                        bd = dd;
                        pick = j;
                    }
                }
            }
            if (pick == -99) {
                break;
            }
            done[k] = pick;
            if (pick >= 0) {
                c26x_apply_buff(env, pick, x->buff_on_dmg, x->buff_on_dmg_time, u->scale, u->owner);
                damage_unit(env, u->owner, pick, dmg, p0, p1);
                c26x_reflect(env, pick, ui, p0, p1);
            } else {
                Tower* tw = &env->sides[enemy].towers[-(pick + 1)];
                c26x_apply_buff_tower(tw, x->buff_on_dmg, x->buff_on_dmg_time);
                damage_tower(env, u->owner, enemy, -(pick + 1), dmg * cs->tower_dmg_mul, 0, p0, p1);
            }
        }
    } else if (cs->splash_rad > 0.0f) {
        float cx = x->self_aoe ? u->x : tx;
        float cy = x->self_aoe ? u->y : ty;
        c26x_area_hit(env, u->owner, cx, cy, cs->splash_rad, dmg, cs->tower_dmg_mul, push, 0, 1,
            x->buff_on_dmg, x->buff_on_dmg_time, u->scale, 1, 0, p0, p1);
    } else if (best_ui >= 0) {
        if (x->buff_on_dmg >= 0) {
            c26x_apply_buff(env, best_ui, x->buff_on_dmg, x->buff_on_dmg_time, u->scale, u->owner);
        }
        if (push > 0.0f) {
            Unit* e = &env->units[best_ui];
            if (!UNIT_EXT[e->card].ignore_push && !(CARDS[e->card].flags & F_BUILDING)) {
                apply_knockback(e, u->x, u->y, push);
            }
        }
        damage_unit(env, u->owner, best_ui, dmg, p0, p1);
        c26x_reflect(env, best_ui, ui, p0, p1);
    } else {
        Tower* tw = &env->sides[enemy].towers[best_ti];
        if (x->buff_on_dmg >= 0) {
            c26x_apply_buff_tower(tw, x->buff_on_dmg, x->buff_on_dmg_time);
        }
        damage_tower(env, u->owner, enemy, best_ti, dmg * cs->tower_dmg_mul, 0, p0, p1);
    }
    if (u->card == CARD_BATTLE_HEALER) {
        c26x_zone(env, u->owner, 2, AR_BATTLEHEALERHEAL, u->x, u->y, 0.0f, u->scale, -1);
    }
    return 1;
}

// ---------- cards ----------

static void c26x_place_troops(Clash26* env, int owner, int cid, float wx, float wy, float scale) {
    const CardSpec* cs = &CARDS[cid];
    const CardExt* ce = &CARD_EXT[cid];
    float dir = (owner == 0) ? 1.0f : -1.0f;
    int n = cs->count;
    int total = n + ((ce->second >= 0) ? ce->second_cnt : 0);
    float eq = cs->cost / (float)(total > 0 ? total : 1);
    if (ce->full_lane) {
        // Royal Recruits: spread across the whole width at the chosen depth.
        for (int k = 0; k < n; k++) {
            float xx = 2.0f + (ARENA_W - 4.0f) * (float)k / (float)(n - 1);
            c26x_spawn(env, owner, cid, xx, wy, eq, scale);
        }
    } else if (cid == CARD_ROYAL_HOGS) {
        for (int k = 0; k < n; k++) {
            c26x_spawn(env, owner, cid, c26_clamp(wx - 1.5f + (float)k, 0.6f, ARENA_W - 0.6f), wy, eq, scale);
        }
    } else if (n == 2) {
        float r = (ce->radius > 0.0f) ? fminf(ce->radius, 0.8f) : 0.6f;
        c26x_spawn(env, owner, cid, wx - r, wy, eq, scale);
        c26x_spawn(env, owner, cid, wx + r, wy, eq, scale);
    } else if (n > 2) {
        c26x_spawn_ring(env, owner, cid, n, wx, wy, (ce->radius > 0.05f) ? ce->radius : 0.75f, eq, scale);
    } else {
        c26x_spawn(env, owner, cid, wx, wy, eq, scale);
    }
    if (ce->second >= 0 && ce->second_cnt > 0) {
        // Rascals: the girls stand behind the boy.
        for (int k = 0; k < ce->second_cnt; k++) {
            float off = (ce->second_cnt == 1) ? 0.0f : (-1.0f + 2.0f * (float)k / (float)(ce->second_cnt - 1));
            c26x_spawn(env, owner, ce->second, wx + off * 1.0f, wy - dir * 1.3f, eq, scale);
        }
    }
    if (ce->deploy_proj >= 0) {
        c26x_zone(env, owner, 4, ce->deploy_proj, wx, wy, cs->deploy_time, scale, -1);
    }
}

// A generated card resolves at (wx, wy) (after the deploy delay). Returns 1 if handled.
static int c26x_execute_card(Clash26* env, int owner, int cid, float wx, float wy, float scale,
        float* p0, float* p1) {
    (void)p0;
    (void)p1;
    if (cid < LEGACY_NUM_CARDS) {
        return 0;
    }
    const CardExt* ce = &CARD_EXT[cid];
    const CardSpec* cs = &CARDS[cid];
    Tower* k = &env->sides[owner].towers[TOWER_KING];
    switch (ce->kind) {
    case CK_TROOP:
    case CK_BUILDING:
        if (cs->flags & F_BUILDING) {
            c26x_spawn(env, owner, cid, wx, wy, cs->cost, scale);
        } else {
            c26x_place_troops(env, owner, cid, wx, wy, scale);
        }
        return 1;
    case CK_SPELL:
        if (cid == CARD_BARBARIAN_BARREL) {
            float dir = (owner == 0) ? 1.0f : -1.0f;
            c26x_fire(env, owner, PJ_BARBLOGPROJECTILEROLLING, -1, cid, wx, wy - dir * 0.5f, wx,
                wy + dir * 4.5f, -10, scale);
            return 1;
        }
        if (ce->proj >= 0) {
            c26x_fire(env, owner, ce->proj, -1, cid, k->x, k->y, wx, wy, -10, scale);
            return 1;
        }
        if (ce->area >= 0) {
            int nz = env->n_zones;
            c26x_zone(env, owner, 2, ce->area, wx, wy, 0.0f, scale, -1);
            if (env->n_zones > nz) {
                env->zones[nz].src_card = (int16_t)cid;
            }
            if (cid == CARD_RAGE) {
                c26x_zone(env, owner, 2, AR_RAGEDAMAGE, wx, wy, 0.0f, scale, -1);
            }
            add_fx(env, wx, wy, AREA_SPECS[ce->area].radius, (cid == CARD_FREEZE) ? 3 : 4);
        }
        return 1;
    default:
        return 1;
    }
}

// ---------- champion abilities ----------

static int c26x_ability_ready(const Clash26* env, int owner) {
    int k = env->sides[owner].champ_unit;
    if (k < 0) {
        return 0;
    }
    const Unit* u = &env->units[k];
    if (!u->alive || u->deploy_timer > 0.0f || u->abil_cd > 0.0f || u->abil_t > 0.0f
            || u->dash_t > 0.0f || u->freeze_timer > 0.0f) {
        return 0;
    }
    const UnitExt* x = &UNIT_EXT[u->card];
    if (x->ability == ABIL_NONE || env->sides[owner].elixir + 1e-4f < (float)x->abil_cost) {
        return 0;
    }
    if (x->ability == ABIL_GK_DASH && c26x_nearest_enemy(env, u, x->dash_secondary, 1, -1) < 0) {
        return 0;
    }
    return 1;
}

static void c26x_use_ability(Clash26* env, int owner, float* p0, float* p1) {
    if (!c26x_ability_ready(env, owner)) {
        env->invalids += 1;
        return;
    }
    Side* s = &env->sides[owner];
    int ui = s->champ_unit;
    Unit* u = &env->units[ui];
    const UnitExt* x = &UNIT_EXT[u->card];
    s->elixir -= (float)x->abil_cost;
    s->abilities_used++;
    u->abil_t = x->abil_dur;
    u->abil_cd = x->abil_cd + x->abil_dur;
    switch (x->ability) {
    case ABIL_AQ_CLOAK:
        c26x_apply_buff(env, ui, BF_ARCHERQUEENRAPID, x->abil_dur, u->scale, owner);
        u->target_kind = 0;
        u->target_idx = -1;
        break;
    case ABIL_GK_DASH: {
        int t = c26x_nearest_enemy(env, u, x->dash_secondary, 1, -1);
        if (t >= 0) {
            u->chain_left = (int16_t)x->dash_count;
            c26x_start_dash(u, env->units[t].x, env->units[t].y);
        }
        break;
    }
    case ABIL_SK_SOULS: {
        c26x_zone(env, owner, 2, AR_SKELETONKINGGRAVEYARD, u->x, u->y, 0.0f, u->scale, ui);
        AreaZone* z = &env->zones[env->n_zones - 1];
        if (env->n_zones > 0 && z->spec == AR_SKELETONKINGGRAVEYARD) {
            z->spawn_left = (int16_t)(C26X_SK_MIN_SKELS + u->souls);
        }
        u->souls = 0;
        break;
    }
    case ABIL_MM_ESCAPE:
        c26x_spawn(env, owner, TOK_MIGHTY_MINER_BOMB, u->x, u->y, 0.0f, u->scale);
        u->x = c26_clamp(ARENA_W - u->x, 1.0f, ARENA_W - 1.0f);
        u->immune_t = C26X_MM_BURROW;
        u->freeze_timer = fmaxf(u->freeze_timer, C26X_MM_BURROW);
        interrupt_unit(u);
        break;
    case ABIL_MONK_DEFLECT:
        c26x_zone(env, owner, 2, AR_DEFLECT, u->x, u->y, 0.0f, u->scale, ui);
        break;
    default:
        break;
    }
    (void)p0;
    (void)p1;
}

#endif
