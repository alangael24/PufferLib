"""Generate clash26_cards_gen.h: the 64 Clash Royale cards added on top of the hand-tuned 45.

    python3 ocean/clash26/gen_cards.py <data_dir>

<data_dir> holds RoyaleAPI's cr-api-data JSON (github.com/RoyaleAPI/cr-api-data, docs/json/):
cards.json and cards_stats.json (the game's own CSV tables: characters, buildings, area
effects, projectiles, buffs). Stats are converted to Tournament Standard (Level 11):
  - per-level arrays start at the rarity's first level (Common 1, Rare 3, Epic 6,
    Legendary 9, Champion 11), so Level 11 is index 11 - start;
  - single values (spell damage, death damage, buff DPS...) are the rarity's first level and
    get the official multiplier 256 / {100, 121, 160, 212, 256}[rarity].
Units: distances / 1000 -> tiles, times / 1000 -> s, troop speed / 60 -> tiles/s,
projectile speed / 50 -> tiles/s (same conventions as the hand-written CARDS[] rows).

The legacy 45 cards and 5 tokens keep their ids and hand-tuned rows; everything here is
appended (new cards 45..108, legacy tokens 109..113, new tokens 114..). Event-only cards
(Super *, Santa Hog Rider, Terry, Party Hut/Rocket, Raging Prince) are left out.
"""
import json
import os
import sys

EVENT = {"raging-prince", "terry", "super-witch", "super-lava-hound", "super-magic-archer",
         "santa-hog-rider", "super-ice-golem", "super-archers", "super-mini-pekka", "party-hut",
         "party-rocket"}
LEGACY = ["hog-rider", "musketeer", "ice-golem", "cannon", "skeletons", "ice-spirit", "fireball",
          "the-log", "knight", "archers", "tesla", "x-bow", "goblin-barrel", "princess", "goblin-gang",
          "inferno-tower", "rocket", "lava-hound", "balloon", "mega-minion", "minions", "tombstone",
          "zap", "golem", "baby-dragon", "mini-pekka", "lightning", "pekka", "battle-ram", "dark-prince",
          "prince", "poison", "royal-giant", "valkyrie", "giant", "arrows", "miner", "wall-breakers",
          "bats", "bomb-tower", "barbarians", "skeleton-army", "bomber", "wizard", "witch"]
# Characters the legacy engine already has, by game name -> enum name.
LEGACY_UNITS = {"Skeleton": "CARD_SKEL", "Goblin": "TOK_GOBLIN", "SpearGoblin": "TOK_SPEARGOB",
                "Barbarian": "TOK_BARB", "Minion": "CARD_MINIONS", "Bat": "CARD_BATS",
                "Golemite": "TOK_GOLEMITE", "LavaPups": "TOK_LAVAPUP"}
LEGACY_TOKENS = ["TOK_GOLEMITE", "TOK_LAVAPUP", "TOK_BARB", "TOK_GOBLIN", "TOK_SPEARGOB"]
START = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}
BASE = {"Common": 100, "Rare": 121, "Epic": 160, "Legendary": 212, "Champion": 256}
SC_ALIAS = {"Elixir Collector": "ElixirCollector", "BarbLog": "BarbLogProjectile",
            "Snowball": "SnowballSpell", "RoyalDelivery": "RoyalDeliveryArea"}
# Champion abilities (not in the CSV export): elixir cost, cooldown s, duration s.
ABILITY = {"archer-queen": ("ABIL_AQ_CLOAK", 1, 17.0, 3.6),
           "golden-knight": ("ABIL_GK_DASH", 1, 13.0, 0.0),
           "skeleton-king": ("ABIL_SK_SOULS", 2, 20.0, 0.0),
           "mighty-miner": ("ABIL_MM_ESCAPE", 1, 13.0, 0.0),
           "monk": ("ABIL_MONK_DEFLECT", 1, 17.0, 4.0)}
TAGS = {}


def cname(key):
    return "CARD_" + key.upper().replace("-", "_")


def tname(name):
    out = []
    for i, ch in enumerate(name):
        if ch.isupper() and i and not name[i - 1].isupper():
            out.append("_")
        out.append(ch.upper())
    return "TOK_" + "".join(out)


class Data:
    def __init__(self, d):
        self.cards = json.load(open(os.path.join(d, "cards.json")))
        s = json.load(open(os.path.join(d, "cards_stats.json")))
        self.sec = {k: {x["name"]: x for x in v if x.get("name")} for k, v in s.items()}
        self.chars = dict(self.sec["building"])
        self.chars.update(self.sec["characters"])
        self.is_building = {n for n in self.sec["building"] if n not in self.sec["characters"]}

    def char(self, n):
        return self.chars.get(n)


def lvl11(x, field, rarity):
    """Level-11 value of a stat: per-level array when present, else rarity multiplier."""
    arr = x.get(field + "_per_level") if field in ("hitpoints", "damage") else None
    r = x.get("rarity") or rarity
    if arr:
        i = 11 - START[r]
        if 0 <= i < len(arr):
            return float(arr[i])
    v = x.get(field) or 0
    return float(v) * 256.0 / BASE[r]


def scale(v, rarity):
    return float(v or 0) * 256.0 / BASE[rarity]


def ctmul(v):
    """Crown-tower damage multiplier: negative values are a reduction (-70 -> 0.30),
    positive ones the percentage itself (100 -> 1.0, 35 -> 0.35), 0 means full damage."""
    v = float(v or 0)
    if v == 0:
        return 1.0
    return v / 100.0 if v > 0 else 1.0 + v / 100.0


def ms(v):
    return float(v or 0) / 1000.0


def tiles(v):
    return float(v or 0) / 1000.0


class Gen:
    def __init__(self, data):
        self.d = data
        self.units = []          # (enum, char dict, card_key or None, rarity)
        self.unit_enum = {}      # char name -> enum
        self.projs = []          # (name, dict, rarity)
        self.proj_idx = {}
        self.areas = []
        self.area_idx = {}
        self.buffs = []
        self.buff_idx = {}
        self.cards = []          # (key, card dict, summary)

    # ---------- registries ----------
    def buff(self, name, rarity):
        if not name:
            return -1
        if name in self.buff_idx:
            return self.buff_idx[name]
        b = self.d.sec["character_buff"].get(name)
        if b is None:
            return -1
        self.buff_idx[name] = len(self.buffs)
        self.buffs.append((name, b, rarity))
        if b.get("death_spawn"):
            self.unit(b["death_spawn"], rarity)
        return self.buff_idx[name]

    def proj(self, name, rarity):
        if not name:
            return -1
        if name in self.proj_idx:
            return self.proj_idx[name]
        p = self.d.sec["projectile"].get(name)
        if p is None:
            return -1
        self.proj_idx[name] = len(self.projs)
        self.projs.append((name, p, rarity))
        self.buff(p.get("target_buff"), rarity)
        self.proj(p.get("spawn_projectile"), rarity)
        if p.get("spawn_character"):
            self.unit(p["spawn_character"], rarity)
        return self.proj_idx[name]

    def area(self, name, rarity):
        if not name:
            return -1
        if name in self.area_idx:
            return self.area_idx[name]
        a = self.d.sec["spell"].get(name)
        if a is None:
            return -1
        self.area_idx[name] = len(self.areas)
        self.areas.append((name, a, rarity))
        self.buff(a.get("buff"), rarity)
        self.proj(a.get("projectile"), rarity)
        if a.get("spawn_character"):
            self.unit(a["spawn_character"], rarity)
        return self.area_idx[name]

    def unit(self, name, rarity, enum=None, card_key=None):
        if name in self.unit_enum and enum is None:
            return self.unit_enum[name]
        if name in LEGACY_UNITS and enum is None:
            return LEGACY_UNITS[name]
        c = self.d.char(name)
        if c is None:
            raise KeyError(name)
        e = enum or tname(name)
        if e in [u[0] for u in self.units]:
            return e
        if enum is None:
            self.unit_enum[name] = e
        self.units.append((e, c, card_key, c.get("rarity") or rarity))
        # Pull in everything this character references.
        for f in ("projectile", "custom_first_projectile", "projectile_special", "death_spawn_projectile"):
            self.proj(c.get(f), rarity)
        for f in ("buff_on_damage", "buff_when_not_attacking", "reflected_attack_buff", "starting_buff"):
            self.buff(c.get(f), rarity)
        for f in ("spawn_area_object", "area_effect_on_hit", "area_effect_on_dash"):
            self.area(c.get(f), rarity)
        for f in ("spawn_character", "death_spawn_character", "death_spawn_character2"):
            if c.get(f) and c[f] != name:
                self.unit(c[f], rarity)
        return e

    # ---------- cards ----------
    def build(self):
        for c in self.d.cards:
            key = c["key"]
            if key in EVENT or key in LEGACY:
                continue
            self.card(c)

    def card(self, c):
        key, rar, sc = c["key"], c["rarity"], c["sc_key"]
        sc = SC_ALIAS.get(sc, sc)
        enum = cname(key)
        summ = {"kind": None, "second": None, "second_cnt": 0, "count": 1, "radius": 0.0,
                "area": -1, "proj": -1, "deploy_proj": -1, "full_lane": 0, "split": 0,
                "anywhere": 0, "ability": ABILITY.get(key), "cost": c["elixir"]}
        troop = self.d.sec["troop"].get(sc)
        if c["type"] == "Spell":
            summ["kind"] = "spell"
            if key == "mirror":
                summ["kind"] = "mirror"
            elif sc in self.d.sec["projectile"]:
                summ["proj"] = self.proj(sc, rar)
            elif sc == "Heal":            # Heal Spirit: a kamikaze troop that heals on impact
                summ["kind"] = "troop"
                self.unit("HealSpirit", rar, enum=enum, card_key=key)
                self.area("HealSpirit", rar)
            else:
                summ["area"] = self.area(sc, rar)
                a = self.d.sec["spell"][sc]
                if key == "rage":
                    self.area("RageDamage", rar)
            if key == "goblin-drill":
                summ["anywhere"] = 1
        elif c["type"] == "Building":
            summ["kind"] = "building"
            if key == "goblin-drill":
                self.unit("GoblinDrill", rar, enum=enum, card_key=key)
                summ["anywhere"] = 1
            else:
                self.unit(sc, rar, enum=enum, card_key=key)
        else:
            summ["kind"] = "troop"
            t = troop or {}
            main = t.get("summon_character") or sc
            if key == "ram-rider":
                main = "Ram"
            if key == "heal-spirit":      # a kamikaze troop that heals around its impact
                main = "HealSpirit"
                self.area("HealSpirit", rar)
            summ["count"] = int(t.get("summon_number") or 1)
            summ["radius"] = tiles(t.get("summon_radius"))
            summ["full_lane"] = 1 if t.get("full_lane_deploy") else 0
            summ["split"] = 1 if key in ("royal-recruits", "royal-hogs", "three-musketeers") else 0
            self.unit(main, rar, enum=enum, card_key=key)
            if t.get("summon_character_second"):
                summ["second"] = self.unit(t["summon_character_second"], rar)
                summ["second_cnt"] = int(t.get("summon_character_second_count") or 0)
            if t.get("projectile"):
                summ["deploy_proj"] = self.proj(t["projectile"], rar)
            if key == "monk":
                self.area("Deflect", rar)
            if key == "skeleton-king":
                self.area("SkeletonKingGraveyard", rar)
            if key == "mighty-miner":
                self.unit("MightyMinerBomb", rar)
            if key == "archer-queen":
                self.buff("ArcherQueenRapid", rar)
            if key == "battle-healer":
                self.area("BattleHealerHeal", rar)
            if key == "lumberjack":
                self.area("Rage", rar)
                self.area("RageDamage", rar)
        self.cards.append((key, c, summ))

    # ---------- emit ----------
    def emit(self, out):
        new_units = [u for u in self.units if u[2] is not None]
        tok_units = [u for u in self.units if u[2] is None]
        order = {u[2]: i for i, u in enumerate(new_units)}
        card_rows = []
        for key, c, summ in self.cards:
            enum = cname(key)
            if summ["kind"] in ("spell", "mirror"):
                card_rows.append((enum, None, key, c, summ))
            else:
                u = [x for x in new_units if x[0] == enum][0]
                card_rows.append((enum, u, key, c, summ))
        n_cards = 45 + len(card_rows)
        all_types = ([None] * 45 + [r[0] for r in card_rows] + LEGACY_TOKENS
                     + [u[0] for u in tok_units])
        L = []
        w = L.append
        w("// GENERATED by ocean/clash26/gen_cards.py from the game's CSV tables (RoyaleAPI")
        w("// cr-api-data). Do not edit by hand: change the generator and re-run it.")
        w("#ifndef CLASH26_CARDS_GEN_H")
        w("#define CLASH26_CARDS_GEN_H")
        w(f"#define C26_NUM_CARDS {n_cards}")
        w(f"#define C26_NUM_UNIT_TYPES {len(all_types)}")
        w(f"#define C26_N_PROJ_SPECS {max(1, len(self.projs))}")
        w(f"#define C26_N_AREA_SPECS {max(1, len(self.areas))}")
        w(f"#define C26_N_BUFF_SPECS {max(1, len(self.buffs))}")
        w("enum {")
        for i, r in enumerate(card_rows):
            w(f"    {r[0]} = {45 + i},")
        for i, t in enumerate(LEGACY_TOKENS):
            w(f"    {t} = {n_cards + i},")
        for i, u in enumerate(tok_units):
            w(f"    {u[0]} = {n_cards + 5 + i},")
        w("};")
        for i, (n, _, _) in enumerate(self.projs):
            w(f"#define PJ_{n.upper()} {i}")
        for i, (n, _, _) in enumerate(self.areas):
            w(f"#define AR_{n.upper()} {i}")
        for i, (n, _, _) in enumerate(self.buffs):
            w(f"#define BF_{n.upper()} {i}")
        w("#endif")
        w("")
        # CardSpec rows for new cards (included inside CARDS[] after row 44).
        w("#ifdef C26_GEN_CARD_ROWS")
        for enum, u, key, c, summ in card_rows:
            w(self.cardspec_row(enum, u, key, c, summ))
        w("#endif")
        w("#ifdef C26_GEN_TOKEN_ROWS")
        for u in tok_units:
            w(self.cardspec_row(u[0], u, None, None, None))
        w("#endif")
        # Extended tables.
        w("#ifdef C26_GEN_EXT_TABLES")
        w("static const UnitExt UNIT_EXT[C26_NUM_UNIT_TYPES] = {")
        by_enum = {u[0]: u for u in self.units}
        for t in all_types:
            if t is None or t in LEGACY_TOKENS or t not in by_enum:
                w("    " + self.unitext_row((t, {"name": ""}, None, "Common")) + ",")
            else:
                w("    " + self.unitext_row(by_enum[t]) + f", // {t}")
        w("};")
        w("static const CardExt CARD_EXT[C26_NUM_CARDS] = {")
        for i in range(45):
            w("    {CK_LEGACY, -1, 0, 0.0f, -1, -1, -1, 0, 0, 0, 0},")
        for enum, u, key, c, summ in card_rows:
            w("    " + self.cardext_row(enum, key, c, summ) + f", // {enum}")
        w("};")
        w("static const ProjSpec PROJ_SPECS[C26_N_PROJ_SPECS] = {")
        for n, p, r in self.projs:
            w("    " + self.proj_row(p, r) + f", // {n}")
        if not self.projs:
            w("    {0},")
        w("};")
        w("static const AreaSpec AREA_SPECS[C26_N_AREA_SPECS] = {")
        for n, a, r in self.areas:
            w("    " + self.area_row(a, r) + f", // {n}")
        w("};")
        w("static const BuffSpec BUFF_SPECS[C26_N_BUFF_SPECS] = {")
        for n, b, r in self.buffs:
            w("    " + self.buff_row(b, r) + f", // {n}")
        w("};")
        w("#endif")
        open(out, "w").write("\n".join(L) + "\n")
        return len(card_rows), len(tok_units)

    @staticmethod
    def f(v):
        s = f"{v:.4f}".rstrip("0").rstrip(".")
        return (s if "." in s else s + ".0") + "f" if s not in ("-0",) else "0.0f"

    def tag(self, name):
        letters = "".join(ch for ch in name if ch.isupper()) or name[:3].upper()
        t = (letters + name.upper())[:3]
        base, k = t, 0
        while t in TAGS and TAGS[t] != name:
            k += 1
            t = base[:2] + str(k)
        TAGS[t] = name
        return t

    def flags(self, c, building, air, anywhere, spell=False):
        fl = []
        if spell:
            fl.append("F_SPELL")
            if anywhere:
                fl.append("F_ANYWHERE")
            return fl
        if building:
            fl.append("F_BUILDING")
        if air:
            fl.append("F_AIR")
        if c.get("attacks_air"):
            fl.append("F_ATK_AIR")
        if c.get("attacks_ground"):
            fl.append("F_ATK_GND")
        if c.get("target_only_buildings"):
            fl.append("F_TGT_BLDG")
        if c.get("jump_enabled"):
            fl.append("F_JUMP_RIVER")
        if c.get("projectile") or c.get("range", 0) >= 2000:
            fl.append("F_RANGED")
        if anywhere:
            fl.append("F_ANYWHERE")
        if c.get("kamikaze"):
            fl.append("F_KAMIKAZE")
        if c.get("charge_range"):
            fl.append("F_CHARGE")
        if c.get("spawn_character") and c.get("spawn_pause_time"):
            fl.append("F_SPAWNER")
        if c.get("death_spawn_character") or c.get("death_damage") or c.get("death_spawn_projectile"):
            fl.append("F_DEATH_FX")
        if c.get("variable_damage2") and not c.get("variable_damage3") is None and c.get("variable_damage_time1"):
            fl.append("F_INFERNO")
        return fl

    def cardspec_row(self, enum, u, key, c, summ):
        if u is None:   # spell
            rar = c["rarity"]
            sc = SC_ALIAS.get(c["sc_key"], c["sc_key"])
            a = self.d.sec["spell"].get(sc) or {}
            p = self.d.sec["projectile"].get(sc) or {}
            dmg = scale(a.get("damage") or p.get("damage") or 0, rar)
            ctp = (a.get("crown_tower_damage_percent") or p.get("crown_tower_damage_percent") or 0)
            rad = tiles(a.get("radius") or p.get("radius") or 0)
            life = ms(a.get("life_duration"))
            psp = (p.get("speed") or 0) / 50.0
            anywhere = 0 if key == "royal-delivery" else 1
            fl = " | ".join(["F_SPELL"] + (["F_ANYWHERE"] if anywhere else []) + (["F_ATK_AIR"] if a.get("hits_air") or p.get("aoe_to_air") else [])
                            + (["F_ATK_GND"] if a.get("hits_ground") or p.get("aoe_to_ground") or key == "mirror" else []))
            return (f'    {{"{c["name"][:10]}", "{self.tag(c["sc_key"])}", {self.f(c["elixir"])}, 0.0f, 0.0f, '
                    f'{self.f(dmg)}, {self.f(ctmul(ctp))}, {self.f(ms(a.get("hit_speed")))}, 0.0f, '
                    f'{self.f(rad)}, 0.0f, {self.f(psp)}, {self.f(psp)}, {self.f(rad)}, {self.f(rad)}, 0.0f, 0.0f, '
                    f'0.0f, {self.f(life)}, 1, {fl}, 0.0f, 0.0f, -1, 0}}, // {enum}')
        e, ch, ckey, rar = u
        building = (c["type"] == "Building") if c else (ch["name"] in self.d.is_building)
        air = bool(ch.get("flying_height")) and not building
        anywhere = bool(summ and summ.get("anywhere"))
        hp = lvl11(ch, "hitpoints", rar)
        dmg = lvl11(ch, "damage", rar)
        pj = self.d.sec["projectile"].get(ch.get("projectile") or "")
        psp = 0.0
        splash = tiles(ch.get("area_damage_radius"))
        if pj:
            dmg = lvl11(pj, "damage", rar) if pj.get("damage_per_level") else scale(pj.get("damage"), pj.get("rarity") or rar)
            psp = (pj.get("speed") or 0) / 50.0
            splash = tiles(pj.get("radius"))
        ctp = ch.get("crown_tower_damage_percent") or (pj or {}).get("crown_tower_damage_percent") or 0
        rng = tiles(ch.get("range"))
        sight = tiles(ch.get("sight_range")) or 5.5
        speed = (ch.get("speed") or 0) / 60.0
        if ch.get("walking_speed_tweak_percentage"):
            pass  # visual only
        rad = tiles(ch.get("collision_radius")) or 0.5
        fp = 0.0
        if building:
            fp = 3.0 if rad >= 0.9 else 2.0
            if key == "goblin-drill":
                fp = 2.0
        mass = float(ch.get("mass") or (99.0 if building else 4.0))
        deploy = ms(ch.get("deploy_time")) or 1.0
        life = ms(ch.get("life_time"))
        count = int((summ or {}).get("count") or 1)
        fl = self.flags(ch, building, air, anywhere)
        ddmg = scale(ch.get("death_damage"), rar)
        drad = tiles(ch.get("death_damage_radius"))
        dtype = ch.get("death_spawn_character")
        dtype_e = self.unit(dtype, rar) if dtype else "-1"
        dcnt = int(ch.get("death_spawn_count") or (1 if dtype else 0))
        shield = scale(ch.get("shield_hitpoints"), rar) if ch.get("shield_hitpoints") else 0.0
        cost = float(c["elixir"]) if c else 0.0
        name = (c["name"] if c else ch["name"])[:10]
        return (f'    {{"{name}", "{self.tag(ch["name"])}", {self.f(cost)}, {self.f(hp)}, {self.f(shield)}, '
                f'{self.f(dmg)}, {self.f(ctmul(ctp))}, {self.f(ms(ch.get("hit_speed")))}, '
                f'{self.f(ms(ch.get("load_time")))}, {self.f(rng)}, {self.f(sight)}, {self.f(speed)}, '
                f'{self.f(psp)}, {self.f(rad)}, {self.f(splash)}, {self.f(fp)}, {self.f(mass)}, '
                f'{self.f(deploy)}, {self.f(life)}, {count}, {" | ".join(fl) or "0"}, {self.f(ddmg)}, '
                f'{self.f(drad)}, {dtype_e}, {dcnt}}}, // {e}')

    def pid(self, n):
        return self.proj_idx.get(n, -1) if n else -1

    def aid(self, n):
        return self.area_idx.get(n, -1) if n else -1

    def bid(self, n):
        return self.buff_idx.get(n, -1) if n else -1

    def uref(self, n, rar):
        return self.unit(n, rar) if n else "-1"

    def unitext_row(self, u):
        e, c, key, rar = u
        f = self.f
        abil = ABILITY.get(key or "")
        v = [
            self.pid(c.get("projectile")), self.pid(c.get("projectile_special")),
            f(tiles(c.get("special_min_range"))), f(tiles(c.get("special_range"))),
            f(ms(c.get("special_load_time"))), int(c.get("multiple_targets") or 0),
            int(c.get("multiple_projectiles") or 0), f(tiles(c.get("minimum_range"))),
            f(tiles(c.get("attack_push_back"))), self.bid(c.get("buff_on_damage")),
            f(ms(c.get("buff_on_damage_time"))),
            f(ms(c.get("variable_damage_time1"))), f(ms(c.get("variable_damage_time2"))),
            f(scale(c.get("variable_damage2"), rar)), f(scale(c.get("variable_damage3"), rar)),
            f(tiles(c.get("melee_pushback3"))),
            f(tiles(c.get("charge_range"))), f(lvl11({"damage": c.get("damage_special"), "rarity": rar}, "damage", rar)),
            f((c.get("charge_speed_multiplier") or 0) / 100.0),
            f(tiles(c.get("dash_min_range"))), f(tiles(c.get("dash_max_range"))),
            f(scale(c.get("dash_damage"), rar)), f(tiles(c.get("dash_radius"))),
            f(tiles(c.get("dash_push_back"))), f(ms(c.get("dash_immune_to_damage_time"))),
            f(ms(c.get("dash_cooldown"))), f((c.get("jump_speed") or 0) / 60.0),
            f(ms(c.get("dash_landing_time"))), int(c.get("dash_count") or 0),
            f(tiles(c.get("dash_secondary_range"))),
            1 if c.get("fly_direct_paths") else 0, 1 if c.get("ignore_pushback") else 0,
            1 if c.get("target_only_troops") else 0,
            self.uref(c.get("spawn_character") if c.get("spawn_character") != c["name"] else None, rar),
            int(c.get("spawn_number") or 0), f(ms(c.get("spawn_interval"))),
            f(ms(c.get("spawn_pause_time"))), f(ms(c.get("spawn_start_time"))),
            int(c.get("spawn_limit") or 0), 1 if c.get("destroy_at_limit") else 0,
            f(tiles(c.get("spawn_radius"))), 1 if c.get("spawn_attach") else 0,
            f(tiles(c.get("death_push_back"))), self.pid(c.get("death_spawn_projectile")),
            f(tiles(c.get("death_spawn_radius"))),
            f((c.get("mana_on_death_for_opponent") or 0) / 1000.0),
            f(float(c.get("mana_on_death") or 0)), f(float(c.get("mana_collect_amount") or 0)),
            f(ms(c.get("mana_generate_time_ms"))),
            self.aid(c.get("spawn_area_object")), 1 if c.get("kamikaze") else 0,
            f(ms(c.get("kamikaze_time"))),
            self.bid(c.get("buff_when_not_attacking")), f(ms(c.get("buff_when_not_attacking_time"))),
            f(scale(c.get("reflected_attack_damage"), rar)), f(tiles(c.get("reflected_attack_radius"))),
            self.bid(c.get("reflected_attack_buff")), f(ms(c.get("reflected_attack_buff_duration"))),
            f((c.get("reflect_attack_crown_tower_damage") or 0) / 100.0),
            1 if c.get("untargetable_when_spawned") else 0,
            abil[0] if abil else "ABIL_NONE", abil[1] if abil else 0,
            f(abil[2]) if abil else "0.0f", f(abil[3]) if abil else "0.0f",
            1 if c.get("hovering") else 0, 1 if c.get("self_as_aoe_center") else 0,
        ]
        return "{" + ", ".join(str(x) for x in v) + "}"

    def cardext_row(self, enum, key, c, s):
        kind = {"troop": "CK_TROOP", "building": "CK_BUILDING", "spell": "CK_SPELL",
                "mirror": "CK_MIRROR"}[s["kind"]]
        second = s["second"] or "-1"
        v = [kind, second, s["second_cnt"], self.f(s["radius"]), s["area"], s["proj"],
             s["deploy_proj"], s["full_lane"], s["split"], s["anywhere"],
             1 if c["rarity"] == "Champion" else 0]
        return "{" + ", ".join(str(x) for x in v) + "}"

    def proj_row(self, p, rar):
        f = self.f
        r = p.get("rarity") or rar
        dmg = lvl11(p, "damage", r) if p.get("damage_per_level") else scale(p.get("damage"), r)
        v = [f((p.get("speed") or 0) / 50.0), f(dmg),
             f(ctmul(p.get("crown_tower_damage_percent"))),
             f(tiles(p.get("pushback"))), f(tiles(p.get("radius"))), f(tiles(p.get("radius_y"))),
             f(tiles(p.get("projectile_range"))), f(tiles(p.get("projectile_radius"))),
             f(tiles(p.get("min_distance"))), 1 if p.get("homing") else 0,
             1 if p.get("aoe_to_air") else 0, 1 if p.get("aoe_to_ground") else 0,
             self.bid(p.get("target_buff")), f(ms(p.get("buff_time"))),
             int(p.get("chained_hit_count") or 0), f(tiles(p.get("chained_hit_radius"))),
             self.uref(p.get("spawn_character"), r), int(p.get("spawn_character_count") or (1 if p.get("spawn_character") else 0)),
             self.pid(p.get("spawn_projectile")), int(p.get("spawn_count") or (1 if p.get("spawn_projectile") else 0)),
             f((p.get("drag_back_speed") or 0) / 50.0), f((p.get("drag_self_speed") or 0) / 50.0),
             1 if p.get("scatter") else 0, 1 if "InvertDirection" in (p.get("deflect_behaviour") or "") else 0]
        return "{" + ", ".join(str(x) for x in v) + "}"

    def area_row(self, a, rar):
        f = self.f
        r = a.get("rarity") or rar
        v = [f(tiles(a.get("radius"))), f(ms(a.get("life_duration"))), f(ms(a.get("hit_speed"))),
             f(scale(a.get("damage"), r)), f(ctmul(a.get("crown_tower_damage_percent"))),
             f(tiles(a.get("pushback"))), self.bid(a.get("buff")), f(ms(a.get("buff_time"))),
             1 if a.get("only_own_troops") else 0, 1 if a.get("only_enemies") else 0,
             1 if a.get("ignore_buildings") else 0, 1 if a.get("hits_ground") else 0,
             1 if a.get("hits_air") else 0, 1 if a.get("clone") else 0,
             1 if a.get("controls_buff") else 0, 1 if a.get("deflect_projectiles_enabled") else 0,
             1 if a.get("follow_behaviour") == "FollowParent" else 0,
             self.uref(a.get("spawn_character"), r), f(ms(a.get("spawn_interval"))),
             f(ms(a.get("spawn_initial_delay"))), f(tiles(a.get("spawn_min_radius"))),
             self.pid(a.get("projectile"))]
        return "{" + ", ".join(str(x) for x in v) + "}"

    def buff_row(self, b, rar):
        f = self.f
        r = b.get("rarity") or rar
        v = [f((b.get("speed_multiplier") or 0) / 100.0), f((b.get("hit_speed_multiplier") or 0) / 100.0),
             f((b.get("spawn_speed_multiplier") or 0) / 100.0), f(scale(b.get("damage_per_second"), r)),
             f(ms(b.get("hit_frequency"))), f((b.get("building_damage_percent") or 0) / 100.0),
             f(ctmul(b.get("crown_tower_damage_percent"))), f(scale(b.get("heal_per_second"), r)),
             f((b.get("damage_reduction") or 0) / 100.0), f((b.get("attract_percentage") or 0) / 100.0),
             1 if b.get("invisible") else 0, 1 if b.get("clone") else 0,
             self.uref(b.get("death_spawn"), r), int(b.get("death_spawn_count") or 0),
             1 if b.get("death_spawn_is_enemy") else 0, 1 if b.get("enable_stacking") else 0]
        return "{" + ", ".join(str(x) for x in v) + "}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    g = Gen(Data(sys.argv[1]))
    g.build()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clash26_cards_gen.h")
    nc, nt = g.emit(out)
    print(f"wrote {out}: {nc} new cards, {nt} new token units, {len(g.projs)} projectiles, "
          f"{len(g.areas)} area effects, {len(g.buffs)} buffs")


if __name__ == "__main__":
    main()
