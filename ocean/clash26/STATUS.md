# clash26: estado actual (2026-12-02)

Resumen técnico de arquitectura, experimentos, búsqueda y resultados del entorno standalone `clash26` en PufferLib 5.0.

**Mejor política pura hoy: `V6_M5_h512_omega`** (`v6.0 MAX`, `4.72M` parámetros = `18.9 MB`, `horizon=512 = 128s BPTT`, Liga AlphaStar Rondas 1–4 + Precisión de Hechizos + Anti-Sobredefensa + Escenarios Bait/Castigo + etapa dedicada `Hard-5`).
- Le gana a **`V6_M3_precision`** **`54.8%`** en duelo simétrico (`748` partidas), a **`V6_M4_h512`** **`54.4%`** simétrico (`780` partidas), a **`N6`** **`99.5%`** (`438/440`), y alcanza **`92.7%`** de media contra los **15 mazos meta** (`vs M0`, 6 mazos al `100%`, 0 mazos por debajo de `75%`) y **`88.2%`** contra el Exploiter fresco `E10_meta_r4`.
- Con el buscador determinizado **2-Ply Beam + Apple AMX** (`clash26_search.h`, `--search`, `9.5 ms/búsqueda` en Apple A18 Pro, `0.0%` fuga de información del rival), el rendimiento sube adicionalmente **`+25%` a `+29%`** en duelos pareados (`71%` vs `M3` crudo, `75%` vs `M0`, `0.0%` whiffs).

Los pesos `.bin` no están en git (`checkpoints/` está en `.gitignore`; ver sección 7).

---

## 1. Arquitectura **`v6.0 MAX`** (`-DCLASH26_V6`)

A diferencia del MLP base de PufferLib, `clash26` usa una red espacial + entidades + recurrente diseñada a medida:

- **Entrenamiento CUDA:** [`ocean/clash26/clash26.cu`](clash26.cu) (kernels Phase-2 optimizados: **`433K–460K SPS`** en NVIDIA RTX PRO 6000 Blackwell `G4`, `65.2 GB` VRAM en `horizon=512` con `3,072` agentes).
- **Inferencia CPU + Apple AMX + Búsqueda:** `forward_clash26` en [`src/puffercpu.c`](../../src/puffercpu.c) y [`ocean/clash26/clash26_search.h`](clash26_search.h) (`-DC26_USE_ACCELERATE -framework Accelerate`: `0.37 ms` batch=1, paridad max err `2.86e-5`).

```text
obs (5327 base + 84 priv critic)
  ├─ grid 8 ch × 18×32  ── U-Net encoder (depthwise 3×3, 3 escalas: 32×18 → 16×9 → 8×5)
  ├─ 32 entidades (14 feat) ── Entity Scatter MLP (2 capas: ent_w1 → ent_w2) inyectado al mapa
  └─ vector: 222 globales/torres/mano/tracker rival + 448 entidades + 49 cola v4.6
concat → Linear 512 + ReLU → MinGRU × 2 (512, BPTT hasta horizon=512 = 128s)
  ├─ Actor: decoder U-Net (upsample + skips + dec1_dw) → h1 (32×18×16) + 4 claves (4×16) + logits carta (6)
  └─ Crítico asimétrico privilegiado (solo entrenamiento): priv_w1/priv_w2 con estado oculto del rival
```

- **Acción autoregresiva `{6, 576}`** con máscara legal de `582` bits (6 acciones de carta/espera/habilidad + 576 casillas por carta).
- **Observación justa para el actor (`5327` floats):** tiempo, elixir propio, creencia justa de elixir rival (`belief_elixir_lo/hi`), torres, mano (4×16), siguiente carta (16), tracker justo de ciclo rival (`opp_revealed` + `opp_cycle_dist` para las 109 cartas), mapa `18×32×8`, 32 entidades ordenadas por amenaza, cola de ciclo propio (3×16) y temporizador de drill.
- **Algoritmo PPO (`src/pufferl.cu` / `src/algo.cu`):**
  - **Dual-Clip PPO** (`--train.dual_clip_coef=3.0`)
  - **AlphaStar PFSP** (`--selfplay.pfsp_power=2.0..3.0`, 70% hard `(1-wr)^p` + 30% var `wr*(1-wr)`)
  - **Mirror Augmentation** (`--env.mirror_aug=1`, simetría izquierda/derecha `2×`)

---

## 2. Perfil de Mazo, Mecánicas y Escenarios

- **Perfil de usuario (`lmode = -1`, `focus_deck = 9` / `GIANTBEAT`):**
  - **Torre:** Lv 4
  - **Cartas:** Gigante Lv 7, Mosquetera Lv 5, Esqueletos Lv 5, Flechas Lv 6, Arqueras Lv 4, Valquiria Lv 5, Esbirros Lv 5, Bola de Fuego Lv 4.
- **Precisión de hechizos y anti-sobredefensa ([`clash26.h`](clash26.h), [`clash26_mech.h`](clash26_mech.h)):**
  - `--env.spell_value_scale` y `--env.spell_whiff_penalty` (penalización configurable por hechizos al vacío) con telemetría en vivo (`spell_casts`, `spell_whiffs`, `spell_net`).
  - `--env.drill_covered_frac` (drills con defensor amigo ya en carril donde gastar `0` elixir es óptimo) + `--env.drill_wave2` y `--env.drill_board` con telemetría (`drill_s`, `drill_spent`).
  - `--env.overflow_grace_sec=2.0` y `--env.pbrs_gamma=gamma` (PBRS estricto sin distorsionar la política óptima).
- **Escenarios adaptativos (`C26_N_SCEN = 10`):**
  - `k=1..7`: push en puente, torres dañadas, últimos 30s, tiempo extra, elixir desbalanceado, acumulación de tropas para hechizo, contraataque.
  - **`k=8` (`C26_SCEN_BAIT`):** rival acaba de gastar su hechizo/edificio *counter* (`opp_revealed=1`, `opp_cycle_dist=4` en el tracker justo, ej. *Flechas→Esbirros*, *Tronco→Barril*, *Edificio/PEKKA→Gigante*) y el jugador tiene la carta de castigo en mano con elixir listo.
  - **`k=9` (`C26_SCEN_PUNISH`):** rival sobrecomprometido atrás con `0.5–3.0` de elixir mientras el jugador tiene `7.5–10.0` de elixir para castigar de inmediato.
- **Modo `Hard-5` (`p0_deck=-2` / `p1_deck=-2`):** cicla exclusivamente sobre los 5 arquetipos más duros contra `GIANTBEAT`: `PEKKABS`, `ARENAWITCH`, `ARENABAIT`, `XBOW30`, `LOGBAIT`.

---

## 3. Historial de Experimentos

| Run / Modelo | Base | Pasos | Novedad principal | Script |
|---|---|---:|---|---|
| `v3` – `N6` (`v4.9`) | — | ~6B acum. | U-Net `18×32`, 109 cartas, drills `v4.6`, `pbrs_gamma=0.999` | [`runs/run_v49_N6.sh`](runs/run_v49_N6.sh) |
| **`V6_6B` (`M0`)** | desde cero | `6.0B` | Arquitectura `v6.0 MAX` (`4.72M`), Dual-Clip, crítico privilegiado (`434K SPS` en G4) | [`runs/run_v60_scratch.sh`](runs/run_v60_scratch.sh) |
| **`V6_league_M1` / `M2`** | `M0` | `+2.4B` | Liga AlphaStar Rondas 1 y 2 (`E1..E4` con schedule afilado sin colapso de entropía) | [`runs/colab_run_v6_league.py`](runs/colab_run_v6_league.py) |
| **`V6_M3_precision`** | `M2` | `+1.0B` | Precisión de hechizos (`whiff_penalty=0.08`) + drills `covered_frac=0.55` | `build/colab_run_v6_precision.py` |
| **`V6_M4_h512`** | `M3` | `+3.0B` | Nuevos niveles (G7/S5/Min5/Tw4), `E5..E8` (inc. `Hard-5` y `Alien` desde `V6_4B`), `h512`, Bait/Punish (`k=8,9`) | [`runs/colab_run_v6_h512_league.py`](runs/colab_run_v6_h512_league.py) |
| **`V6_M5_h512_omega`** | `M4` | `+2.8B` | Ronda 4 (`E9..E11`), etapa dedicada `M5_hard5_h512` (`p1=-2`), `gamma=0.999`, `pfsp=3.0`, *finisher* de Win Rate puro (`81%` partidas reales) | [`runs/colab_run_v6_h512_league.py`](runs/colab_run_v6_h512_league.py) + [`runs/colab_finish_m5_omega.py`](runs/colab_finish_m5_omega.py) |

---

## 4. Resultados Verificados (PPO Puro, Sin Escenarios)

### A. Progresión histórica en niveles anteriores (G4 / S2 / Min1)
- `M0 (6B) vs N6`: `76.3%` (`GIANTBEAT`), media 15 mazos meta `vs M0`: `41.3%`.
- `M2_champion`: `86.8%` vs `N6`, media 15 mazos meta `vs M0`: **`58.1%` (`+16.8%`, 15/15 mazos mejorados)**.
- `M3_precision`: `whiff` bajó **`1.1% → 0.2%`**, `net/sp` subió **`-0.05 → +0.43`**, **`66.2%` vs `M2`** (`474` partidas), media 15 mazos `vs M0`: **`59.0%`**, `vs E4`: `44.6%`.

### B. Progresión en niveles nuevos (Torre 4 / Gigante 7 / Esqueletos 5 / Esbirros 5)

| Benchmark | `M3_precision` | `M4_h512` (R3) | **`M5_h512_omega` (R4)** | Delta vs `M3` / `M4` |
|---|---:|---:|---:|---|
| **vs `E7_hard5_r3` (`Hard-5`)** | `65.2%` | `62.6%` | **`79.3%`** (`716` juegos, `net +0.50`) | **`+14.1%` / `+16.7%`** |
| **vs `E11_hard5_r4` (`Hard-5`)** | — | `69.3%` | **`78.5%`** (`642` juegos, `whiff 0.5%`) | **`+9.2%`** |
| **vs `E9_counter_r4`** | — | `82.2%` | **`90.8%`** (`780` juegos, `whiff 0.4%`) | **`+8.6%`** |
| **vs `E10_meta_r4`** | — | `75.9%` | **`83.5%`** (`728` juegos) | **`+7.6%`** |
| **vs `E6_meta_r3`** | `78.2%` | `78.8%` | **`83.9%`** (`660` juegos, `whiff 0.4%`) | **`+5.7%` / `+5.1%`** |
| **vs `M0(6B)` `[HARD-5 META]`** | `75.9%` | — | **`82.9%`** (`700` juegos, `whiff 0.2%`) | **`+7.0%`** |
| **vs `M0(6B)` `[GIANTBEAT]`** | `88.7%` | `84.9%` | **`90.7%`** (`728` juegos, `net +0.80`) | **`+2.0%` / `+5.8%`** |
| **vs `N6` `[GIANTBEAT]`** | `93.7%` | `94.3%` | **`99.5%`** (`440` juegos, `net +1.05`) | **`+5.8%` / `+5.2%`** |
| **`M5 vs M3` `[simétrico]`** | — | `50.7%` | **`54.8%`** (`748` juegos) | Victoria clara |
| **`M5 vs M4` `[simétrico]`** | — | — | **`54.4%`** (`780` juegos) | Victoria clara |
| **Media 15 mazos meta (`vs M0`)** | `87.4%` | — | **`92.7%`** (`6/15` al `100%`) | **`+5.3%`** |
| **Media 15 mazos meta (`vs E10`)** | — | — | **`88.2%`** | — |

**Desglose 15 mazos meta de `M5_h512_omega vs M0`:**
`HOG26 100%`, `LOGBAIT 100% (+1.90 net/sp)`, `XBOW30 100% (+1.05 net/sp)`, `LAVALOON 100%`, `RG 100%`, `ARENABAIT 100% (+27% vs M3)`, `MINERWB 99.7%`, `GIANTDP 95.2%`, `GOLEM 93.3%`, `ARENAHOGWIZ 91.1%`, `GIANTBEAT 89.5%`, `ARENABEAT 83.4%`, `ARENABARBS 82.4%`, `ARENAWITCH 80.2% (+10.1%)`, `PEKKABS 75.3% (+4.6%)`.

### C. Búsqueda Determinizada 2-Ply Beam + AMX ([`clash26_search.h`](clash26_search.h))
- **Preset default (`--search` / `BEAM2-4s`):** `h1=8, beam=4, p2=8, b2=3, K=8` — **`9.5 ms/búsqueda` (`0.9 ms/tick`)** en 1 hilo de Apple A18 Pro.
- **0% fuga de información rival** (verificado en [`tests/test_clash26_search.c`](../../tests/test_clash26_search.c)).
- **100 partidas pareadas c/u:** `Raw M3 (42.0%)` → **`BEAM2-4s (71.0%, +29.0%, 0.0% whiffs, 1,075 WAIT saves)`**; contra `M0`: `Raw M3 (50.0%)` → **`BEAM2-4s (75.0%, 0.76 vs 0.17 coronas, 0.0% whiffs)`**.

---

## 5. Lecciones Clave de Ingeniería RL

1. **Shaping excesivo daña el Win Rate al converger:** en `M4_h512`, mantener `spell_value_scale=0.018 / whiff=0.08` + `44%` episodios sintéticos + `gamma=0.9995` subió `net/sp` a `+0.89`, pero bajó el WR `-3.8%` vs `M0` y `-2.6%` vs `E7_hard5`. Bajar el shaping en el *finisher* (`0.006 / 0.03`, `81%` partidas reales, `gamma=0.999`, `pfsp=3.0`) + una etapa dedicada `Hard-5` disparó el WR **`+16.7%` vs `E7_hard5`** y **`92.7%`** en los 15 mazos sin perder precisión de hechizos.
2. **Estabilidad `BF16` con `replay_ratio=2.0`:** en `M5_h512_omega` ocurrió un pico `NaN` en la época 131 con `replay_ratio=2.0`; rescatar el checkpoint limpio de época 128 (`nan=0`) y cerrar con `replay_ratio=1.0`, `max_grad_norm=0.5`, `lr=0.00012` fue 100% estable.
3. **End-of-train OOM en `horizon=512`:** en `pufferl.cu`, `close_pufferl` no libera el allocator CUDA antes del eval final si `base.eval_episodes > 0`; pasar `--base.eval_episodes=0` durante entrenamiento evita doble reserva de `65 GB`.

---

## 6. Próximos Pasos Recomendados (Romper el Techo Actual)

1. **On-Policy Distillation (OPD) desde `M5_h512_omega + BEAM2-4s`:** destilar las decisiones del buscador (`+29%` WR) directamente en los pesos de la red jugando partidas on-policy (cero reinicio desde cero).
2. **Ampliar `META_DECKS` de 15 → 50+ mazos reales** (20 de arena/mid-ladder + 35 Top Meta con sinergias reales: *Megacaballero*, *LumberLoon Freeze*, *Splashyard*, *Golem Recolector*, *Reclutas Puercos*, *E-Giant Tornado*) — 100% compatible con `V6_M5_h512_omega.bin`.
3. **Escenario `C26_SCEN_PROTECT`:** proteger unidades "motor de valor" (*Princesa*, *Recolector*, *Mosquetera*, *Ballesta*).
4. **Arquitectura `v7` (Entity Self-Attention / Looped Core `d=128–256` + `minGRU h512`):** `~44` tokens/tick (`~200K–340K SPS` en G4) para razonamiento relacional directo entre tropas, torres y mano.

---

## 7. Dónde Está Cada Cosa y Cómo Correr Localmente

| Qué | Ruta | ¿En git? |
|---|---|---|
| Simulador, niveles, escenarios (`k=1..9`), drills | `ocean/clash26/clash26.h`, `clash26_mech.h` | sí |
| Red `v6.0 MAX` (CUDA) | `ocean/clash26/clash26.cu` | sí |
| Búsqueda 2-Ply Beam + AMX | `ocean/clash26/clash26_search.h`, `src/puffercpu.c` | sí |
| Dual-Clip PPO + PFSP + minGRU | `src/pufferl.cu`, `src/algo.cu`, `config/default.ini`, `config/clash26.ini` | sí |
| Orquestadores de liga (`M1`–`M5_omega`) | `ocean/clash26/runs/` | sí |
| Tests unitarios (sim, escenarios, v6, búsqueda) | `tests/test_clash26*.c`, `tests/test_clash26_kernels.cu` | sí |
| Checkpoints entrenados (`18.9 MB` c/u) | `checkpoints/clash26/v6_runs/V6_M5_h512_omega.bin` (+ `M5a`, `M4`, `M3`, `M2`, `M1`, `6B`) | no (`.gitignore`) |

### Compilar y ver jugar localmente en Mac (con AMX + 2-Ply Beam Search)
```bash
NVCC_EXTRA="-DPUFFER_CLASH26 -DCLASH26_V6" ./build.sh clash26 clash26_v6 --cpu
./clash26_v6 checkpoints/clash26/v6_runs/V6_M5_h512_omega.bin \
  --enemy=checkpoints/clash26/v6_runs/V6_M3_precision.bin \
  --search --search-side=0 \
  --env.p0_deck=9 --env.focus_deck=9 --env.focus_side=0 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4
```
