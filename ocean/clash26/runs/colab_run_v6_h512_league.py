import glob
import os
import re
import shutil
import subprocess
import time

WORKDIR = "/content/pufferlib"
CKPT_ROOT = f"{WORKDIR}/checkpoints/clash26"
LOG_MASTER = "/content/v6_h512_master.log"

DECK_NAMES = [
    "HOG26", "LOGBAIT", "XBOW30", "LAVALOON", "GOLEM",
    "PEKKABS", "RG", "GIANTDP", "MINERWB", "GIANTBEAT",
    "ARENABEAT", "ARENABAIT", "ARENABARBS", "ARENAWITCH", "ARENAHOGWIZ",
]

nproc = os.cpu_count() or 8
THREADS = next((t for t in (48, 32, 24, 16, 12, 8, 4) if t <= nproc), 4)

env_vars = os.environ.copy()
env_vars["KMP_BLOCKTIME"] = "0"
env_vars["OMP_WAIT_POLICY"] = "PASSIVE"
env_vars["PATH"] = "/usr/local/cuda/bin:" + env_vars.get("PATH", "")
try:
    import nvidia.nccl as _nccl
    _nccl_lib = os.path.join(_nccl.__path__[0], "lib")
    env_vars["LD_LIBRARY_PATH"] = _nccl_lib + ":" + env_vars.get("LD_LIBRARY_PATH", "")
except Exception:
    pass

def log(msg):
    print(msg, flush=True)
    with open(LOG_MASTER, "a") as f:
        f.write(msg + "\n")

def latest_ckpt(run_id):
    bins = sorted(glob.glob(f"{CKPT_ROOT}/{run_id}/*.bin"))
    assert bins, f"No checkpoints saved for {run_id}"
    return bins[-1]

def run_cmd(cmd, log_path, cwd=WORKDIR):
    if shutil.which("stdbuf"):
        cmd = ["stdbuf", "-oL", "-eL"] + cmd
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env_vars,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    return rc

def parse_metric(text, key):
    matches = re.findall(rf"\b{key}\s+(-?[0-9]+\.[0-9]+)", text)
    return float(matches[-1]) if matches else None

def eval_match(label, p0, p1, episodes=400, p0_deck=-1, p1_deck=-1, focus_side=0,
               proc_frac=0.30, opp_mix=1):
    cmd = [
        "./puffer_clash26_v6", "match", "--headless",
        f"--base.eval_episodes={episodes}",
        f"--base.load_model_path={p0}",
        f"--base.load_enemy_model_path={p1}",
        "--vec.total_agents=1024", f"--vec.num_threads={THREADS}", "--vec.num_buffers=2",
        "--vec.num_policies=2", "--vec.hist_policy_percent=1.0",
        "--env.num_agents=2", "--env.num_bots=0",
        f"--env.p0_deck={p0_deck}", f"--env.p1_deck={p1_deck}",
        "--env.focus_deck=9", f"--env.focus_side={focus_side}",
        "--env.hog26_bias=1.0", f"--env.opp_mix={opp_mix}",
        "--env.p0_level=-3", "--env.p1_level=-3",
        "--env.focus_opp_level=-4", f"--env.proc_deck_frac={proc_frac}",
        "--env.scenario_frac=0.0",
        "--env.deploy_delay=1.0", "--env.mirror_aug=0",
    ]
    proc = subprocess.Popen(cmd, cwd=WORKDIR, env=env_vars, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    text, _ = proc.communicate()
    m = re.search(r"CUDA_EVAL env=\S+ score=([0-9.\-]+) perf=([0-9.\-]+) games=(\d+)", text)
    if m:
        perf = float(m.group(2))
        games = int(m.group(3))
        sc = parse_metric(text, "spell_casts")
        sw = parse_metric(text, "spell_whiffs")
        sn = parse_metric(text, "spell_net")
        ext = ""
        if sc is not None and sc > 1e-4 and sw is not None and sn is not None:
            ext = f" | whiff={100.0*sw/sc:4.1f}% net/sp={sn/sc:+.2f}"
        log(f"  [EVAL] {label:<36s} -> WR={perf*100:5.1f}% ({games} games){ext}")
        return perf
    log(f"  [EVAL] {label:<36s} -> FAILED (rc={proc.returncode})")
    return -1.0

def deck_diagnostic(label, model_path, opp_path, episodes=120):
    log(f"\n=== 15-META-DECK DIAGNOSTIC: {label} (GIANTBEAT G7/M5/S5/Min5 vs opp l=-4) ===")
    scores = []
    for d in range(len(DECK_NAMES)):
        wr = eval_match(f"{label} vs {DECK_NAMES[d]}", model_path, opp_path,
                        episodes=episodes, p0_deck=9, p1_deck=d, focus_side=0, proc_frac=0.0, opp_mix=0)
        scores.append((wr, DECK_NAMES[d]))
    scores.sort()
    avg = sum(s for s, _ in scores if s >= 0) / max(1, sum(1 for s, _ in scores if s >= 0))
    log(f"  >>> {label} 15-DECK MEAN WR = {avg*100:.1f}% | Hardest 3: {[(n, f'{w*100:.1f}%') for w, n in scores[:3]]}")
    return scores

# ======================== 1. SETUP & BUILD ON FRESH G4 ========================
log("=== [SETUP] UNPACKING SOURCE & BUILDING ./puffer_clash26_v6 (Blackwell G4) ===")
subprocess.run(["pkill", "-9", "-f", "[p]uffer_clash26_v6"], check=False)
os.makedirs(WORKDIR, exist_ok=True)
setup_sh = """
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd /content/pufferlib
if [ ! -x ./puffer_clash26_v6 ] || [ /content/clash26_h512_src.tar.gz -nt ./puffer_clash26_v6 ]; then
    tar -xzf /content/clash26_h512_src.tar.gz -C /content/pufferlib
    chmod +x build.sh
    sed -i 's|NVCC="ccache |NVCC="|' build.sh
    sed -i 's|OMP_LIB=-lomp5|OMP_LIB=-lgomp|' build.sh
    NCCL_DIR=$(python3 -c "import nvidia.nccl, os; print(nvidia.nccl.__path__[0])" 2>/dev/null || true)
    if [ -n "$NCCL_DIR" ] && [ -f "$NCCL_DIR/lib/libnccl.so.2" ] && [ ! -f "$NCCL_DIR/lib/libnccl.so" ]; then
        ln -sf "$NCCL_DIR/lib/libnccl.so.2" "$NCCL_DIR/lib/libnccl.so"
    fi
    if [ ! -e /usr/lib/x86_64-linux-gnu/libGL.so ]; then
        if [ -e /usr/lib/x86_64-linux-gnu/libGL.so.1 ]; then
            ln -sf /usr/lib/x86_64-linux-gnu/libGL.so.1 /usr/lib/x86_64-linux-gnu/libGL.so
        else
            apt-get update -qq && apt-get install -y -qq libgl1-mesa-dev
        fi
    fi
    NVCC_EXTRA=-DCLASH26_V6 ./build.sh clash26 puffer_clash26_v6
fi
ls -lh ./puffer_clash26_v6
"""
rc = run_cmd(["bash", "-lc", setup_sh], "/content/h512_build.log", cwd="/content")
assert rc == 0, f"Build failed rc={rc}"

M3 = "/content/V6_M3_precision.bin"
M2 = "/content/V6_league_M2_champion.bin"
M0 = "/content/V6_6B.bin"
V4B = "/content/V6_4B.bin"
N6 = "/content/N6_final_v6.bin"
for p in [M3, M2, M0, V4B, N6]:
    assert os.path.exists(p), f"Missing uploaded checkpoint {p}"

# ======================== 2. TRAINING HELPERS ========================
def run_exploiter(run_id, init_ckpt, target_ckpt, steps, mode="counter", lr=0.00045, ent=0.00022):
    """Train a sharp Exploiter (side 0) 100% vs frozen target_ckpt (GIANTBEAT G7/S5/Min5, side 1)."""
    out_copy = f"/content/V6_{run_id}.bin"
    if os.path.exists(out_copy) and os.path.getsize(out_copy) > 1_000_000:
        log(f"\n=== REUSING COMPLETED EXPLOITER {run_id} -> {out_copy} ===")
        return out_copy
    t0 = time.time()
    log(f"\n=== EXPLOITER {run_id} ({mode}) | {steps:,} steps | init={os.path.basename(init_ckpt)} vs frozen {os.path.basename(target_ckpt)} ===")
    if mode == "meta":
        deck_args = [
            "--env.p0_deck=-1", "--env.p1_deck=9",
            "--env.focus_deck=9", "--env.focus_side=1",
            "--env.hog26_bias=1.0", "--env.opp_mix=0", "--env.proc_deck_frac=0.0",
        ]
    elif mode == "hard5":
        # 100% 5 hardest anti-GiantBeat meta decks: PEKKABS, ARENAWITCH, ARENABAIT, XBOW30, LOGBAIT
        deck_args = [
            "--env.p0_deck=-2", "--env.p1_deck=9",
            "--env.focus_deck=9", "--env.focus_side=1",
            "--env.hog26_bias=1.0", "--env.opp_mix=0", "--env.proc_deck_frac=0.0",
        ]
    else:
        deck_args = [
            "--env.p0_deck=-1", "--env.p1_deck=-1",
            "--env.focus_deck=9", "--env.focus_side=1",
            "--env.hog26_bias=1.0", "--env.opp_mix=1", "--env.proc_deck_frac=0.40",
        ]
    cmd = [
        "./puffer_clash26_v6", "train",
        f"--base.run_id={run_id}",
        "--base.checkpoint_interval=125",
        "--base.eval_episodes=0",
        f"--base.load_model_path={init_ckpt}",
        f"--base.load_enemy_model_path={target_ckpt}",
        "--vec.total_agents=3072",
        f"--vec.num_threads={THREADS}",
        "--vec.num_buffers=2",
        "--vec.num_policies=2",
        "--vec.hist_policy_percent=1.0",
        "--env.num_agents=2", "--env.num_bots=0",
        *deck_args,
        "--env.p0_level=-3", "--env.p1_level=-3", "--env.focus_opp_level=-4",
        "--env.scenario_frac=0.15",
        "--env.drill_frac=0.0",
        "--env.spell_value_scale=0.012",
        "--env.spell_whiff_penalty=0.06",
        "--env.trade_value_scale=0.005",
        "--env.combat_trade_scale=0.0",
        "--env.overflow_grace_sec=2.0",
        "--env.pbrs_gamma=0.999",
        "--env.mirror_aug=1",
        "--env.deploy_delay=1.0",
        "--env.deploy_delay_min=0.85",
        "--env.deploy_delay_max=1.35",
        "--train.horizon=256", "--train.minibatch_size=16384",
        "--train.gamma=0.999", "--train.gae_lambda=0.985",
        "--train.replay_ratio=1.0",
        "--train.dual_clip_coef=3.0",
        f"--train.learning_rate={lr}",
        "--train.anneal_lr=1", "--train.min_lr_ratio=0.15",
        f"--train.ent_coef={ent}",
        "--train.anneal_ent_coef=1", "--train.min_ent_coef_ratio=0.20",
        "--selfplay.enabled=1",
        "--selfplay.freeze_pool=1",
        "--selfplay.pfsp_power=0.0",
        "--selfplay.opp_timeout_steps=0",
        "--selfplay.eval_games=0",
        "--selfplay.eval_bot_games=0",
        f"--train.total_timesteps={steps}",
    ]
    rc = run_cmd(cmd, f"/content/{run_id}.log")
    ckpt = latest_ckpt(run_id)
    out_copy = f"/content/V6_{run_id}.bin"
    shutil.copy2(ckpt, out_copy)
    log(f"EXPLOITER_DONE {run_id} rc={rc} min={(time.time()-t0)/60:.1f} -> {out_copy}")
    assert rc == 0, f"{run_id} failed with rc={rc}"
    return out_copy

def run_main_h512(run_id, init_ckpt, league_pool, steps, lr, ent, opp_mix, proc_frac,
                  p0_deck=-1, p1_deck=-1, hog26_bias=0.90,
                  gamma=0.999, gae=0.988, pfsp_power=3.0, replay_ratio=2.0,
                  scenario_frac=0.18, drill_frac=0.08,
                  spell_value_scale=0.009, spell_whiff_penalty=0.035):
    """Long-Horizon (horizon=512 = 128s BPTT) Main Champion with tunable shaping, replay_ratio, Bait/Punish, and Hard-5 support."""
    out_copy = f"/content/V6_{run_id}.bin"
    if os.path.exists(out_copy) and os.path.getsize(out_copy) > 1_000_000:
        log(f"\n=== REUSING COMPLETED MAIN {run_id} -> {out_copy} ===")
        return out_copy
    t0 = time.time()
    log(
        f"\n=== MAIN H512 {run_id} | {steps:,} steps | horizon=512 (128s) gamma={gamma} gae={gae} rr={replay_ratio} "
        f"| p0={p0_deck} p1={p1_deck} opp_mix={opp_mix} proc={proc_frac} scen={scenario_frac} drill={drill_frac} "
        f"| sp_val={spell_value_scale} whiff={spell_whiff_penalty} pfsp={pfsp_power} lr={lr} ent={ent} ==="
    )
    cmd = [
        "./puffer_clash26_v6", "train",
        f"--base.run_id={run_id}",
        "--base.checkpoint_interval=64",
        "--base.eval_episodes=0",
        f"--base.load_model_path={init_ckpt}",
        f"--base.load_enemy_model_path={','.join(league_pool)}",
        "--vec.total_agents=3072",
        f"--vec.num_threads={THREADS}",
        "--vec.num_buffers=2",
        "--vec.num_policies=4",
        "--vec.hist_policy_percent=0.75",
        "--env.num_agents=2", "--env.num_bots=0",
        f"--env.p0_deck={p0_deck}", f"--env.p1_deck={p1_deck}",
        "--env.focus_deck=9", "--env.focus_side=0",
        f"--env.hog26_bias={hog26_bias}", f"--env.opp_mix={opp_mix}", f"--env.proc_deck_frac={proc_frac}",
        "--env.p0_level=-3", "--env.p1_level=-3", "--env.focus_opp_level=-4",
        f"--env.scenario_frac={scenario_frac}",
        f"--env.drill_frac={drill_frac}",
        "--env.drill_wave2=0.65",
        "--env.drill_board=0.40",
        "--env.drill_covered_frac=0.55",
        f"--env.spell_value_scale={spell_value_scale}",
        f"--env.spell_whiff_penalty={spell_whiff_penalty}",
        "--env.trade_value_scale=0.005",
        "--env.combat_trade_scale=0.0",
        "--env.overflow_grace_sec=2.0",
        f"--env.pbrs_gamma={gamma}",
        "--env.mirror_aug=1",
        "--env.deploy_delay=1.0",
        "--env.deploy_delay_min=0.85",
        "--env.deploy_delay_max=1.35",
        "--train.horizon=512", "--train.minibatch_size=16384",
        f"--train.gamma={gamma}", f"--train.gae_lambda={gae}",
        f"--train.replay_ratio={replay_ratio}",
        "--train.dual_clip_coef=3.0",
        f"--train.learning_rate={lr}",
        "--train.anneal_lr=1", "--train.min_lr_ratio=0.15",
        f"--train.ent_coef={ent}",
        "--train.anneal_ent_coef=1", "--train.min_ent_coef_ratio=0.25",
        "--selfplay.enabled=1",
        "--selfplay.freeze_pool=0",
        f"--selfplay.pfsp_power={pfsp_power}",
        "--selfplay.opp_timeout_steps=20000000",
        "--selfplay.eval_games=0",
        "--selfplay.eval_bot_games=0",
        f"--train.total_timesteps={steps}",
    ]
    rc = run_cmd(cmd, f"/content/{run_id}.log")
    ckpt = latest_ckpt(run_id)
    out_copy = f"/content/V6_{run_id}.bin"
    shutil.copy2(ckpt, out_copy)
    shutil.copy2(ckpt, "/content/V6_final.bin")
    log(f"MAIN_DONE {run_id} rc={rc} min={(time.time()-t0)/60:.1f} -> {out_copy}")
    assert rc == 0, f"{run_id} failed with rc={rc}"
    return out_copy

# ======================== PHASE 0: NEW LEVELS BASELINE ========================
if not os.path.exists("/content/V6_E5_counter_r3.bin"):
    log("\n=== PHASE 0: M3_precision BASELINE ON NEW LEVELS (Giant 7 / Skel 5 / Minions 5 / Tower 4) ===")
    eval_match("M3 vs M0(6B) [GIANTBEAT]",     M3, M0, 400, focus_side=0, opp_mix=1)
    eval_match("M3 vs M0(6B) [symmetric]",     M3, M0, 400, focus_side=-1, opp_mix=1)
    eval_match("M3 vs N6     [GIANTBEAT]",     M3, N6, 400, focus_side=0, opp_mix=1)
    eval_match("M3 vs M0(6B) [HARD-5 META]",   M3, M0, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
    deck_diagnostic("M3(new-lvl) vs M0", M3, M0, episodes=120)
elif not os.path.exists("/content/V6_M4a_h512.bin"):
    log("\n=== PHASE 0 RESUME: RUNNING HARD-5 BASELINE WITH FIXED p1_deck=-2 + BAIT/PUNISH SCENARIOS ===")
    eval_match("M3 vs M0(6B) [HARD-5 META]",   M3, M0, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)

# ======================== ROUND 3: 4 EXPLOITERS -> M4_h512 ========================
_have_m4a = os.path.exists("/content/V6_M4a_h512.bin")
E5 = run_exploiter("E5_counter_r3", M3,  M3, 400_000_000, mode="counter", lr=0.00045, ent=0.00022)
if not _have_m4a:
    eval_match("BEFORE: M3 vs E5_counter_r3",  M3, E5, 400, focus_side=0, opp_mix=1)

E6 = run_exploiter("E6_meta_r3",    M3,  M3, 400_000_000, mode="meta",    lr=0.00045, ent=0.00022)
if not _have_m4a:
    eval_match("BEFORE: M3 vs E6_meta_r3",     M3, E6, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)

E7 = run_exploiter("E7_hard5_r3",   M3,  M3, 400_000_000, mode="hard5",   lr=0.00045, ent=0.00022)
if not _have_m4a:
    eval_match("BEFORE: M3 vs E7_hard5_r3",    M3, E7, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)

E8 = run_exploiter("E8_alien_r3",   V4B, M3, 400_000_000, mode="counter", lr=0.00065, ent=0.00032)
if not _have_m4a:
    eval_match("BEFORE: M3 vs E8_alien_r3",    M3, E8, 400, focus_side=0, opp_mix=1)

M4a = run_main_h512("M4a_h512", M3,  [E5, E6, E7, E8, M3, M2, M0, N6], 800_000_000, lr=0.00032, ent=0.00018, opp_mix=1, proc_frac=0.25)
M4  = run_main_h512("M4_h512",  M4a, [E6, E7, E5, E8, M4a, M3, M2, M0, N6], 600_000_000, lr=0.00022, ent=0.00012, opp_mix=0, proc_frac=0.10)

if not os.path.exists("/content/V6_E9_counter_r4.bin"):
    log("\n--- ROUND 3 RESULTS (M4_h512 vs M3 BASELINE) ---")
    eval_match("AFTER:  M4 vs E5_counter_r3",  M4, E5, 400, focus_side=0, opp_mix=1)
    eval_match("AFTER:  M4 vs E6_meta_r3",     M4, E6, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
    eval_match("AFTER:  M4 vs E7_hard5_r3",    M4, E7, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
    eval_match("AFTER:  M4 vs E8_alien_r3",    M4, E8, 400, focus_side=0, opp_mix=1)
    eval_match("M4 vs M3 [GIANTBEAT]",         M4, M3, 400, focus_side=0, opp_mix=1)
    eval_match("M4 vs M3 [symmetric]",         M4, M3, 400, focus_side=-1, opp_mix=1)
    eval_match("M4 vs M0(6B) [GIANTBEAT]",     M4, M0, 400, focus_side=0, opp_mix=1)
    eval_match("M4 vs N6     [GIANTBEAT]",     M4, N6, 400, focus_side=0, opp_mix=1)

# ======================== ROUND 4: 3 FRESH EXPLOITERS -> M5_hard5 + M5a + M5_h512_omega ========================
_have_e11 = os.path.exists("/content/V6_E11_hard5_r4.bin")
E9  = run_exploiter("E9_counter_r4", M4, M4, 400_000_000, mode="counter", lr=0.00040, ent=0.00020)
if not _have_e11:
    eval_match("BEFORE: M4 vs E9_counter_r4",  M4, E9, 400, focus_side=0, opp_mix=1)

E10 = run_exploiter("E10_meta_r4",   M4, M4, 400_000_000, mode="meta",    lr=0.00040, ent=0.00020)
if not _have_e11:
    eval_match("BEFORE: M4 vs E10_meta_r4",    M4, E10, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)

E11 = run_exploiter("E11_hard5_r4",  M4, M4, 400_000_000, mode="hard5",   lr=0.00040, ent=0.00020)
eval_match("BEFORE: M4 vs E11_hard5_r4",   M4, E11, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)

# Stage 4A: Dedicated Hard-5 Boss Crusher (100% GiantBeat vs PEKKABS/ARENAWITCH/ARENABAIT/XBOW30/LOGBAIT)
# With replay_ratio=2.0: 300M env steps = 600M gradient-equivalent steps (~16 min on G4)!
M5h = run_main_h512(
    "M5_hard5_h512", M4, [E11, E7, E10, E6, E9, M4, M3], 300_000_000,
    lr=0.00022, ent=0.00014, opp_mix=0, proc_frac=0.0,
    p0_deck=9, p1_deck=-2, hog26_bias=1.0,
    gamma=0.999, gae=0.988, pfsp_power=3.0, replay_ratio=2.0,
    scenario_frac=0.18, drill_frac=0.08,
    spell_value_scale=0.010, spell_whiff_penalty=0.04,
)
# Stage 4B: Full-League Broad Counter & Meta Consolidator (NO weak N6/M2 diluting PFSP!)
# With replay_ratio=2.0: 380M env steps = 760M gradient-equivalent steps (~20 min on G4)!
M5a = run_main_h512(
    "M5a_h512", M5h, [E10, E11, E9, E7, E6, E5, E8, M5h, M4, M3, M0], 380_000_000,
    lr=0.00018, ent=0.00012, opp_mix=1, proc_frac=0.20,
    p0_deck=-1, p1_deck=-1, hog26_bias=0.90,
    gamma=0.999, gae=0.988, pfsp_power=3.0, replay_ratio=2.0,
    scenario_frac=0.18, drill_frac=0.08,
    spell_value_scale=0.009, spell_whiff_penalty=0.035,
)
# Stage 4C: Pure Win-Rate Championship Finisher (81% undistorted real matches, gentle precision guardrails!)
# With replay_ratio=2.0: 520M env steps = 1.04B gradient-equivalent steps (~28 min on G4)!
M5 = run_main_h512(
    "M5_h512_omega", M5a, [E11, E10, E9, E7, E6, E5, E8, M5a, M4, M3, M0], 520_000_000,
    lr=0.00014, ent=0.00009, opp_mix=0, proc_frac=0.10,
    p0_deck=-1, p1_deck=-1, hog26_bias=0.90,
    gamma=0.999, gae=0.988, pfsp_power=3.0, replay_ratio=2.0,
    scenario_frac=0.14, drill_frac=0.05,
    spell_value_scale=0.006, spell_whiff_penalty=0.03,
)

log("\n--- FINAL LONG-HORIZON LEAGUE SCOREBOARD (M5_h512_omega) ---")
eval_match("AFTER:  M5 vs E9_counter_r4",  M5, E9,  400, focus_side=0, opp_mix=1)
eval_match("AFTER:  M5 vs E10_meta_r4",    M5, E10, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E11_hard5_r4",   M5, E11, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E7_hard5_r3",    M5, E7,  400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E6_meta_r3",     M5, E6,  400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M5 vs M4 [GIANTBEAT]",         M5, M4,  400, focus_side=0, opp_mix=1)
eval_match("M5 vs M4 [symmetric]",         M5, M4,  400, focus_side=-1, opp_mix=1)
eval_match("M5 vs M3 [GIANTBEAT]",         M5, M3,  400, focus_side=0, opp_mix=1)
eval_match("M5 vs M3 [symmetric]",         M5, M3,  400, focus_side=-1, opp_mix=1)
eval_match("M5 vs M0(6B) [GIANTBEAT]",     M5, M0,  400, focus_side=0, opp_mix=1)
eval_match("M5 vs M0(6B) [HARD-5 META]",   M5, M0,  400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M5 vs N6     [GIANTBEAT]",     M5, N6,  400, focus_side=0, opp_mix=1)
deck_diagnostic("M5_omega vs M0",  M5, M0,  episodes=120)
deck_diagnostic("M5_omega vs E10", M5, E10, episodes=120)
log("=== LONG-HORIZON H512 EXPLOITER LEAGUE COMPLETE ===")
