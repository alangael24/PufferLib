# clash26: estado actual (2026-11-30)

Un resumen para quien llega por git: qué red se entrena de verdad, qué experimentos se hicieron,
qué salió y dónde está cada cosa. El despliegue al juego real está en
[`deploy/clash26/README.md`](../../deploy/clash26/README.md).

**Mejor política hoy: N6** (`v49_N6`, 1.2B pasos, fine-tune de N4). Le gana a N4 54.3% en espejo
(1000 partidas), empata con N5. Los pesos no están en git (ver "Dónde está cada cosa").

## 1. La red (no es el MLP base de PufferLib)

`config/clash26.ini` dice `[policy] hidden_size = 512, num_layers = 2`. Esos números son **solo el
tronco recurrente** (2 capas MinGRU de 512). La red completa es una U-Net con un puntero espacial
por carta, escrita a mano para este entorno:

- Entrenamiento (CUDA): [`ocean/clash26/clash26.cu`](clash26.cu). El comentario de las
  líneas 1-31 describe cada capa.
- Inferencia CPU (h2h, evaluaciones): `forward_clash26` en [`src/puffercpu.c`](../../src/puffercpu.c)
  (desde la línea 638).
- Inferencia del despliegue (NumPy): `deploy/clash26/policy.py`. `deploy/clash26/test_parity.py`
  comprueba que da los mismos logits que el C (error relativo máximo 1.8e-5 en N4 y N5).

```
obs (5327) ─┬─ grid 8 canales × 18×32 ── U-Net encoder (depthwise 3×3, 3 escalas: 32×18 → 16×9 → 8×5)
            │                              f1 (32×18×16) y f2 (16×9×32) se guardan como skips
            └─ vector: 222 globales/torres/mano/tracker rival + 448 entidades + 49 cola v4.6
concat [f3 (1280) + vector (719)] → Linear 512 + ReLU → MinGRU × 2 (512)
→ Linear → s0 (8×5×32) | 4 claves de carta (4×16) | logits de carta (6) | valor
→ decoder U-Net (upsample + skips) → mapa h1 (32×18×16)
→ casilla de la carta s = softmax_t( clave_s · h1[t] / 4 )
```

- **Acción autoregresiva** `{6, 576}`:
  - Primero la carta: esperar, una de las 4 cartas de la mano, o la habilidad del campeón.
  - Después la casilla **de esa carta**: hay 4 mapas de 576 casillas, uno por carta de la mano.
  - La red no puede mezclar la carta de una jugada con la casilla de otra.
- **Máscara** (582): 6 bits de carta, más un bitmask por casilla que dice qué carta es legal ahí.
- **Observación v4.6** (5327 floats): 222 globales (tiempo, elixir, torres, mano, siguiente
  carta, tracker de cartas del rival), 8 canales × 576 casillas, 448 de entidades y una cola de
  49 (tu ciclo 3×16 y el tiempo del drill).

## 2. Recompensa y entrenamiento

- **Recompensa base**: ganar o perder, más shaping basado en potencial (PBRS) por la vida de
  las torres (`PBRS_BETA 0.08`).
- **Términos opcionales** (todos de suma cero):
  - `trade_value_scale`: intercambio de elixir, tanques incluidos;
  - `spell_value_scale`: daño de hechizos;
  - `scenario_frac`: arranques en situaciones concretas (pushes en el puente, torres dañadas,
    últimos segundos, tiempo extra, contraataques);
  - `drill_frac`: drills de defensa de 12-20 s contra una amenaza (con `drill_wave2` y
    `drill_board`).
- **`pbrs_gamma`** (nuevo en N6): el shaping usa `γ·Φ(s') − Φ(s)` con γ = `train.gamma` = 0.999.
  - Antes las torres usaban 0.9997 y el intercambio no tenía descuento.
  - Por eso el shaping podía cambiar la política óptima. Con el mismo γ, ya no.
- **Self-play contra un pool** de políticas anteriores (`--base.load_enemy_model_path`).
  - Nuestro mazo es GIANTBEAT (`focus_deck=9`) a los niveles del usuario.
  - Los rivales son una mezcla: espejo, counters de Gigante, mazos aleatorios de 109 cartas y meta.

## 3. Experimentos

Los scripts exactos están en [`runs/`](runs/). Cada uno se corre en un pod con GPU desde
`/workspace/v45`, después de `./build.sh clash26 puffer_clash26`.

| Run | Parte de | Pasos | Qué cambió | Script |
|---|---|---|---|---|
| v3, v4 | — | — | Grid de 9×16 (v3), después 18×32 con puntero (v4, generalista) | `run_v3*.sh`, `run_v4_general.sh` |
| v4.2 | v4 | — | Red más liviana en la escala fina (16 canales) | `run_v42.sh` |
| M0-M2 (v4.3) | v4.2 | 5 × 300-400M | GIANTBEAT a niveles del usuario más una liga de exploiters (M0 → E1 → M1 → E2 → M2) | `run_v43_league.sh` |
| N0, N1 (v4.4) | — | N0 800M | Observación de 109 cartas y habilidad del campeón | no se guardó |
| N2 (v4.5) | N0 | 600M | Mezcla de rivales (`opp_mix`), 50% escenarios, recompensa por hechizos | `run_v45_N2.sh` |
| N3 (v4.6) | N2 | 800M | Recompensa por intercambio de elixir, escenario de contraataque | `run_v46_N3.sh` |
| N4 (v4.7) | N3 | 1.2B | Observación v4.6 (tu ciclo y tiempo del drill), 80% de episodios con drills de defensa | `run_v47_N4.sh` |
| N5 (v4.8) | N4 | 1.2B | Drills con segunda amenaza (`drill_wave2 0.4`) y tropas en tablero valen 80% (`drill_board 0.8`) | `run_v48_N5.sh` |
| **N6 (v4.9)** | N4 | 1.2B | `pbrs_gamma = 0.999`, amenazas del drill antes del río, `drill_frac 0.4` | `run_v49_N6.sh` |

Evaluación de N6: [`runs/eval_v49.sh`](runs/eval_v49.sh), con `deploy/clash26/h2h.c` en CPU usando
OpenMP. Los modos de h2h se eligen con variables de entorno:

| Variable | Qué hace |
|---|---|
| (ninguna) | GIANTBEAT contra los 8 mazos de Trainer Gary (Lv 4) |
| `H2H_SCEN=1` | Escenario k=1: nosotros defendemos un push |
| `H2H_SCEN=1 H2H_ATTACK=1` | Escenario k=1: nosotros atacamos |
| `H2H_MIRROR=1` | GIANTBEAT contra GIANTBEAT; el primer checkpoint es el rival |
| `H2H_DRILL=1 H2H_ONLY="Giant,..."` | Drills contra amenazas concretas (nombres exactos, truncados a 10 letras) |

## 4. Resultados

Partidas completas en el sim. El ± es el intervalo del 95%.

| Prueba | N4 | N5 | **N6** |
|---|---|---|---|
| Espejo contra N4 (1000) | 50% | 52.7% ± 3.1 | **54.3% ± 3.1** |
| Espejo contra N5 (1000) | — | 50% | 51.1% ± 3.1 |
| Contra Gary, rival N0 (1000) | 94.8% | 94.5% | 94.1% |
| k=1 defendiendo (500) | 79.0% | 78.4% | 81.8% |
| k=1 atacando (500) | 95.8% | 95.8% | 96.4% |
| Drills de tanques: torre perdida (8 amenazas × 120) | 21.9% | 21.0% | 21.6% |
| Doble hechizo (espejo) | — | 0.4% | 0.2% |
| Pushes fallidos (espejo) | — | 36.1% | 35.5% |

N6 cumplió el criterio que se fijó antes de entrenarlo (más del 53% contra N4 en espejo, sin
empeorar k=1 ni tanques), pero por poco. Contra N5 está dentro del ruido.

**En el juego real** (MuMu, solo Training Camp contra Trainer Urho): N6 va 1-1.
- Partida 1: perdió 0-1. Abrió con 9 de elixir atrás a la derecha y el Ariete entró por la izquierda.
- Partida 2: ganó 1-0. Tiró una torre en el segundo 45 y dejó el Rey en 218.

### Lo que dicen los datos

- **Los drills mejoran los drills, pero apenas las partidas completas.** N4 y N5 entrenaron con
  80% de drills.
  - N5 bajó la torre perdida en drills.
  - Contra Gary y contra mazos generales no mejoró a N4: 90% contra 94% y 41% contra 46%, en
    200 partidas cada una.
  - En espejo contra N4 quedó al límite: 52.7% ± 3.1.
- **La defensa contra tanques está estancada** en ~21-22% de torre perdida (de N4 a N6).
  - Con el spawn anterior (amenaza ya cruzando el río) la medida era 25-30%.
  - Royal Giant costaba 45% de torre si aparecía pasando el río, y 27% si no. Era un sesgo de la
    medición, no de la política.
- **El ataque no es el problema**: k=1 atacando da 95-96% en todas.
- **El doble hechizo** (dos hechizos al mismo punto en menos de 1.5 s) es menor al 1% en el sim.

## 5. Problemas abiertos

- **~36% de los pushes fallan** en espejo, igual de N4 a N6. Es el cuello de botella más claro.
- **Elixir desperdiciado al ir ganando.** En vivo, N6 estuvo varias veces en 10 de elixir con la
  partida a favor y jugó cartas atrás en vez de presionar.
- **Apertura por un solo carril.** Una carta cara atrás de un lado deja el otro carril débil
  contra un Ariete.
- **Capacidad del puntero sin probar.** La escala fina tiene 16 canales y las claves 16
  dimensiones. Un experimento limpio sería N6 con 32 canales y el mismo entrenamiento,
  comparado en espejo contra N6.
- **Los últimos experimentos cambiaron varias cosas a la vez** (N6: gamma, spawn y fracción de
  drills). Para atribuir una ganancia hay que cambiar una sola cosa por run.

## 6. Dónde está cada cosa

| Qué | Dónde | ¿En git? |
|---|---|---|
| Sim, recompensas, drills | `ocean/clash26/clash26.h` | sí |
| Red (CUDA) | `ocean/clash26/clash26.cu` | sí |
| Red (CPU) | `src/puffercpu.c` | sí |
| Config por defecto | `config/clash26.ini` | sí |
| Scripts de entrenamiento y evaluación | `ocean/clash26/runs/` | sí |
| Evaluador | `deploy/clash26/h2h.c` | sí |
| Tests del sim | `tests/test_clash26*.c` | sí |
| Pesos (13 MB cada uno) | `checkpoints/clash26/<run>/`; finales en `checkpoints/clash26/v46_base/N*_final_v46.bin` | no (`checkpoints/` está en `.gitignore`) |
| Resultados crudos de N6 | `checkpoints/clash26/v49_eval/` | no |
| Partidas reales y dataset | `deploy/clash26/out/`, `deploy/clash26/dataset/` | no (tienen nombres de jugadores reales) |

El bot se usa **solo en Training Camp**, nunca en partidas ranked contra personas.
