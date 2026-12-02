import glob
import os
import re
import shutil
import struct
import subprocess
import time
import numpy as np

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

def check_finite(path):
    raw = open(path, "rb").read()
    # PufferLib weights are float32 tensor dumps (may have small header); check float32 finiteness cleanly
    n = (len(raw) // 4) * 4
    arr = np.frombuffer(raw[:n], dtype=np.float32)
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    log(f"  [FINITE CHECK] {os.path.basename(path)} ({len(raw):,} B): nan={n_nan} inf={n_inf}")
    return n_nan == 0 and n_inf == 0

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

subprocess.run(["pkill", "-9", "-f", "[p]uffer_clash26_v6"], check=False)
time.sleep(1)

M3  = "/content/V6_M3_precision.bin"
M4  = "/content/V6_M4_h512.bin"
M5h = "/content/V6_M5_hard5_h512.bin"
M5a = "/content/V6_M5a_h512.bin"
M0  = "/content/V6_6B.bin"
N6  = "/content/N6_final_v6.bin"
E5  = "/content/V6_E5_counter_r3.bin"
E6  = "/content/V6_E6_meta_r3.bin"
E7  = "/content/V6_E7_hard5_r3.bin"
E8  = "/content/V6_E8_alien_r3.bin"
E9  = "/content/V6_E9_counter_r4.bin"
E10 = "/content/V6_E10_meta_r4.bin"
E11 = "/content/V6_E11_hard5_r4.bin"

log("\n=== [RECOVERY] VERIFYING CLEAN PRE-NaN CHECKPOINTS ===")
assert check_finite(M5a), "M5a has NaNs!"
ep128_src = f"{CKPT_ROOT}/M5_h512_omega/0000000201326592.bin"
M5_ep128 = "/content/V6_M5_omega_ep128.bin"
start_ckpt = M5a
if os.path.exists(ep128_src) and check_finite(ep128_src):
    shutil.copy2(ep128_src, M5_ep128)
    start_ckpt = M5_ep128
    log(f"  Recovered clean Epoch 128 checkpoint -> {M5_ep128}")
else:
    log(f"  Epoch 128 unavailable/corrupt; resuming cleanly from {M5a}")

# Clean NaN-proof replay_ratio=1.0 championship finisher (350M steps, ~13 min on G4!)
log(f"\n=== MAIN H512 M5_h512_omega_v2 | 350,000,000 steps | rr=1.0 NaN-safe | start={os.path.basename(start_ckpt)} ===")
t0 = time.time()
league_pool = [E11, E10, E9, E7, E6, E5, E8, M5a, M4, M3, M0]
cmd = [
    "./puffer_clash26_v6", "train",
    "--base.run_id=M5_h512_omega_v2",
    "--base.checkpoint_interval=64",
    "--base.eval_episodes=0",
    f"--base.load_model_path={start_ckpt}",
    f"--base.load_enemy_model_path={','.join(league_pool)}",
    "--vec.total_agents=3072",
    f"--vec.num_threads={THREADS}",
    "--vec.num_buffers=2",
    "--vec.num_policies=4",
    "--vec.hist_policy_percent=0.75",
    "--env.num_agents=2", "--env.num_bots=0",
    "--env.p0_deck=-1", "--env.p1_deck=-1",
    "--env.focus_deck=9", "--env.focus_side=0",
    "--env.hog26_bias=0.90", "--env.opp_mix=0", "--env.proc_deck_frac=0.10",
    "--env.p0_level=-3", "--env.p1_level=-3", "--env.focus_opp_level=-4",
    "--env.scenario_frac=0.14",
    "--env.drill_frac=0.05",
    "--env.drill_wave2=0.65",
    "--env.drill_board=0.40",
    "--env.drill_covered_frac=0.55",
    "--env.spell_value_scale=0.006",
    "--env.spell_whiff_penalty=0.03",
    "--env.trade_value_scale=0.005",
    "--env.combat_trade_scale=0.0",
    "--env.overflow_grace_sec=2.0",
    "--env.pbrs_gamma=0.999",
    "--env.mirror_aug=1",
    "--env.deploy_delay=1.0",
    "--env.deploy_delay_min=0.85",
    "--env.deploy_delay_max=1.35",
    "--train.horizon=512", "--train.minibatch_size=16384",
    "--train.gamma=0.999", "--train.gae_lambda=0.988",
    "--train.replay_ratio=1.0",
    "--train.max_grad_norm=0.5",
    "--train.dual_clip_coef=3.0",
    "--train.learning_rate=0.00012",
    "--train.anneal_lr=1", "--train.min_lr_ratio=0.15",
    "--train.ent_coef=0.00010",
    "--train.anneal_ent_coef=1", "--train.min_ent_coef_ratio=0.35",
    "--selfplay.enabled=1",
    "--selfplay.freeze_pool=0",
    "--selfplay.pfsp_power=3.0",
    "--selfplay.opp_timeout_steps=20000000",
    "--selfplay.eval_games=0",
    "--selfplay.eval_bot_games=0",
    "--train.total_timesteps=350000000",
]
rc = run_cmd(cmd, "/content/M5_h512_omega_v2.log")
bins = sorted(glob.glob(f"{CKPT_ROOT}/M5_h512_omega_v2/*.bin"))
assert rc == 0 and bins, f"M5_h512_omega_v2 failed rc={rc}"
M5 = "/content/V6_M5_h512_omega.bin"
shutil.copy2(bins[-1], M5)
assert check_finite(M5), "M5_h512_omega has NaNs!"
log(f"MAIN_DONE M5_h512_omega_v2 rc={rc} min={(time.time()-t0)/60:.1f} -> {M5}")

log("\n--- QUICK CANDIDATE CHECK: M5a vs M5_omega ---")
eval_match("M5a vs E7_hard5_r3",   M5a, E7,  400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M5a vs E11_hard5_r4",  M5a, E11, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M5a vs M0 [GIANTBEAT]",M5a, M0,  400, focus_side=0, opp_mix=1)
eval_match("M5a vs M3 [symmetric]",M5a, M3,  400, focus_side=-1, opp_mix=1)

log("\n--- FINAL LONG-HORIZON LEAGUE SCOREBOARD (M5_h512_omega) ---")
eval_match("AFTER:  M5 vs E9_counter_r4",  M5, E9,  400, focus_side=0, opp_mix=1)
eval_match("AFTER:  M5 vs E10_meta_r4",    M5, E10, 400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E11_hard5_r4",   M5, E11, 400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E7_hard5_r3",    M5, E7,  400, p0_deck=9, p1_deck=-2, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("AFTER:  M5 vs E6_meta_r3",     M5, E6,  400, p0_deck=9, p1_deck=-1, focus_side=0, proc_frac=0.0, opp_mix=0)
eval_match("M5 vs M5a [symmetric]",        M5, M5a, 400, focus_side=-1, opp_mix=1)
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
