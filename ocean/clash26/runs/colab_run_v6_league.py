import glob
import os
import re
import shutil
import subprocess
import time

WORKDIR = "/content/pufferlib"
BASE = f"{WORKDIR}/checkpoints/clash26/v6_base"
CKPT_ROOT = f"{WORKDIR}/checkpoints/clash26"
LOG_MASTER = "/content/v6_league_master.log"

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

# Ensure no stale training process holds GPU VRAM before starting
subprocess.run(["pkill", "-9", "-f", "[p]uffer_clash26_v6"], check=False)
time.sleep(2)

def log(msg):
    print(msg, flush=True)
    with open(LOG_MASTER, "a") as f:
        f.write(msg + "\n")

def latest_ckpt(run_id):
    bins = sorted(glob.glob(f"{CKPT_ROOT}/{run_id}/*.bin"))
    assert bins, f"No checkpoints saved for {run_id}"
    return bins[-1]

def run_cmd(cmd, log_path):
    if shutil.which("stdbuf"):
        cmd = ["stdbuf", "-oL", "-eL"] + cmd
    out_lines = []
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            cmd, cwd=WORKDIR, env=env_vars,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
            out_lines.append(line)
        rc = proc.wait()
    return rc, "".join(out_lines)

def eval_match(label, p0, p1, episodes=300, p0_deck=-1, p1_deck=-1, focus_side=0, proc_frac=0.30, opp_mix=1):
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
        log(f"  [EVAL] {label:<32s} -> WR={perf*100:5.1f}% ({games} games)")
        return perf
    log(f"  [EVAL] {label:<32s} -> FAILED (rc={proc.returncode})")
    return -1.0

def deck_diagnostic(label, model_path, opp_path, episodes=120):
    log(f"\n=== 15-META-DECK DIAGNOSTIC: {label} (GIANTBEAT side 0 vs opp side 1) ===")
    scores = []
    for d in range(len(DECK_NAMES)):
        wr = eval_match(f"{label} vs {DECK_NAMES[d]}", model_path, opp_path,
                        episodes=episodes, p0_deck=9, p1_deck=d, focus_side=0, proc_frac=0.0, opp_mix=0)
        scores.append((wr, DECK_NAMES[d]))
    scores.sort()
    avg = sum(s for s, _ in scores if s >= 0) / max(1, sum(1 for s, _ in scores if s >= 0))
    log(f"  >>> {label} 15-DECK MEAN WR = {avg*100:.1f}% | Hardest 3: {[(n, f'{w*100:.1f}%') for w, n in scores[:3]]}")
    return scores

def run_exploiter(run_id, target_ckpt, steps, mode="counter", lr=0.0012, ent=0.0012):
    """Train a dedicated Exploiter (side 0) 100% against frozen target_ckpt (GIANTBEAT, side 1)."""
    t0 = time.time()
    log(f"\n=== EXPLOITER {run_id} ({mode}) | {steps:,} steps vs frozen {os.path.basename(target_ckpt)} ===")
    if mode == "meta":
        # 100% ALL 15 REAL COMPETITIVE META DECKS vs frozen target playing GIANTBEAT
        deck_args = [
            "--env.p0_deck=-1", "--env.p1_deck=9",
            "--env.focus_deck=9", "--env.focus_side=1",
            "--env.hog26_bias=1.0", "--env.opp_mix=0", "--env.proc_deck_frac=0.0",
        ]
    else:
        # opp_mix=1: 30% Giant Counters (Inferno/PEKKA/MK/Skarmy/Tornado) + 35% proc + 20% meta + 15% mirror
        deck_args = [
            "--env.p0_deck=-1", "--env.p1_deck=-1",
            "--env.focus_deck=9", "--env.focus_side=1",
            "--env.hog26_bias=1.0", "--env.opp_mix=1", "--env.proc_deck_frac=0.40",
        ]
    cmd = [
        "./puffer_clash26_v6", "train",
        f"--base.run_id={run_id}",
        "--base.checkpoint_interval=125",
        f"--base.load_model_path={target_ckpt}",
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
        "--env.spell_value_scale=0.0",
        "--env.trade_value_scale=0.005",
        "--env.combat_trade_scale=0.0",
        "--env.overflow_grace_sec=1.0",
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
    rc, _ = run_cmd(cmd, f"/content/{run_id}.log")
    ckpt = latest_ckpt(run_id)
    out_copy = f"/content/V6_league_{run_id}.bin"
    shutil.copy2(ckpt, out_copy)
    log(f"EXPLOITER_DONE {run_id} rc={rc} min={(time.time()-t0)/60:.1f} -> {out_copy}")
    assert rc == 0, f"{run_id} failed with rc={rc}"
    return out_copy

def run_main_league(run_id, init_ckpt, league_pool, steps, lr=0.0004, ent=0.00025, drill_frac=0.12, opp_mix=1, proc_frac=0.30):
    """Train Main Champion (GIANTBEAT, side 0) against PFSP-weighted Exploiters + League + self-play."""
    t0 = time.time()
    log(f"\n=== MAIN LEAGUE {run_id} | {steps:,} steps | opp_mix={opp_mix} proc={proc_frac} drill={drill_frac} lr={lr} ent={ent} | pool={[os.path.basename(p) for p in league_pool]} ===")
    cmd = [
        "./puffer_clash26_v6", "train",
        f"--base.run_id={run_id}",
        "--base.checkpoint_interval=125",
        f"--base.load_model_path={init_ckpt}",
        f"--base.load_enemy_model_path={','.join(league_pool)}",
        "--vec.total_agents=3072",
        f"--vec.num_threads={THREADS}",
        "--vec.num_buffers=2",
        "--vec.num_policies=4",
        "--vec.hist_policy_percent=0.75",
        "--env.num_agents=2", "--env.num_bots=0",
        "--env.p0_deck=-1", "--env.p1_deck=-1",
        "--env.focus_deck=9", "--env.focus_side=0",
        "--env.hog26_bias=0.90", f"--env.opp_mix={opp_mix}", f"--env.proc_deck_frac={proc_frac}",
        "--env.p0_level=-3", "--env.p1_level=-3", "--env.focus_opp_level=-4",
        "--env.scenario_frac=0.20",
        f"--env.drill_frac={drill_frac}",
        "--env.spell_value_scale=0.0",
        "--env.trade_value_scale=0.005",
        "--env.combat_trade_scale=0.0",
        "--env.overflow_grace_sec=1.0",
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
        "--train.anneal_ent_coef=1", "--train.min_ent_coef_ratio=0.25",
        "--selfplay.enabled=1",
        "--selfplay.freeze_pool=0",
        "--selfplay.pfsp_power=2.0",
        "--selfplay.opp_timeout_steps=20000000",
        "--selfplay.eval_games=0",
        "--selfplay.eval_bot_games=0",
        f"--train.total_timesteps={steps}",
    ]
    rc, _ = run_cmd(cmd, f"/content/{run_id}.log")
    ckpt = latest_ckpt(run_id)
    out_copy = f"/content/V6_league_{run_id}.bin"
    shutil.copy2(ckpt, out_copy)
    shutil.copy2(ckpt, "/content/V6_final.bin")
    log(f"MAIN_DONE {run_id} rc={rc} min={(time.time()-t0)/60:.1f} -> {out_copy}")
    assert rc == 0, f"{run_id} failed with rc={rc}"
    return out_copy

# ======================== EXECUTION ========================
M0 = "/content/V6_6B.bin"
V5B = "/content/V6_5B.bin"
V4B = "/content/V6_4B.bin"
N6 = f"{BASE}/N6_final_v6.bin"
assert os.path.exists(M0), f"Missing {M0}"

log("=== ALPHASTAR EXPLOITER LEAGUE v2 (NO-DIP SHARP EXPLOITERS + META FINISHER) ===")
# Phase 0 baseline already measured on M0 (V6_6B):
#   M0 vs N6 [sym]=73.4%, [GIANTBEAT]=76.3% | M0 vs V6_5B=51.3% | M0 vs V6_4B=49.8%
#   15-deck mean WR=41.3% | Hardest 3: ARENABAIT 17.3%, ARENAWITCH 19.8%, ARENABEAT 22.8%

# --- ROUND 1: E1_counter + E2_meta -> M1 ---
E1 = run_exploiter("E1_counter_v2", M0, 500_000_000, mode="counter", lr=0.0005, ent=0.00025)
eval_match("BEFORE: M0(6B) vs E1_counter", M0, E1, 400, focus_side=0, opp_mix=1)

E2 = run_exploiter("E2_meta_v2", M0, 500_000_000, mode="meta", lr=0.0005, ent=0.00025)
eval_match("BEFORE: M0(6B) vs E2_meta", M0, E2, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)

M1 = run_main_league("M1_league_v2", M0, [E1, E2, M0, V4B, N6], 1_200_000_000, lr=0.0004, ent=0.00025, drill_frac=0.12, opp_mix=1, proc_frac=0.30)

log("\n--- ROUND 1 RESULTS (M1_league vs M0 BASELINE) ---")
eval_match("AFTER:  M1 vs E1_counter", M1, E1, 400, focus_side=0, opp_mix=1)
eval_match("AFTER:  M1 vs E2_meta", M1, E2, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M1 vs M0(6B) [GIANTBEAT]", M1, M0, 400, focus_side=0, opp_mix=1)
eval_match("M1 vs M0(6B) [symmetric]", M1, M0, 400, focus_side=-1, opp_mix=1)
eval_match("M1 vs N6 [GIANTBEAT]", M1, N6, 400, focus_side=0, opp_mix=1)

# --- ROUND 2: E3_counter + E4_meta -> M2a (counters/mix) + M2b (90% meta finisher) ---
E3 = run_exploiter("E3_counter_v2", M1, 500_000_000, mode="counter", lr=0.0004, ent=0.00020)
eval_match("BEFORE: M1 vs E3_counter", M1, E3, 400, focus_side=0, opp_mix=1)

E4 = run_exploiter("E4_meta_v2", M1, 500_000_000, mode="meta", lr=0.0004, ent=0.00020)
eval_match("BEFORE: M1 vs E4_meta", M1, E4, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)

M2a = run_main_league("M2a_league_v2", M1, [E3, E4, E1, E2, M1, M0, N6], 700_000_000, lr=0.0003, ent=0.00020, drill_frac=0.10, opp_mix=1, proc_frac=0.30)
M2  = run_main_league("M2_champion", M2a, [E4, E2, E3, E1, M2a, M1, M0, N6], 500_000_000, lr=0.00025, ent=0.00015, drill_frac=0.08, opp_mix=0, proc_frac=0.10)

log("\n--- FINAL ALPHASTAR LEAGUE SCOREBOARD (M2_champion) ---")
eval_match("AFTER:  M2 vs E3_counter", M2, E3, 400, focus_side=0, opp_mix=1)
eval_match("AFTER:  M2 vs E4_meta", M2, E4, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M2 vs M1 [GIANTBEAT]", M2, M1, 400, focus_side=0, opp_mix=1)
eval_match("M2 vs M1 [symmetric]", M2, M1, 400, focus_side=-1, opp_mix=1)
eval_match("M2 vs M0(6B) [GIANTBEAT]", M2, M0, 400, focus_side=0, opp_mix=1)
eval_match("M2 vs M0(6B) [symmetric]", M2, M0, 400, focus_side=-1, opp_mix=1)
eval_match("M2 vs N6 [GIANTBEAT]", M2, N6, 400, focus_side=0, opp_mix=1)
deck_diagnostic("M2_champion vs M0", M2, M0, episodes=120)
deck_diagnostic("M2_champion vs E4", M2, E4, episodes=120)
log("=== ALPHASTAR EXPLOITER LEAGUE COMPLETE ===")
