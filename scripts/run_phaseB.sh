#!/usr/bin/env bash
set -euo pipefail

cd /workspace/pufferlib
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export KMP_BLOCKTIME=0
export OMP_WAIT_POLICY=PASSIVE

EVAL_ONLY=0
PHASEA_CKPT=""
for arg in "$@"; do
    case "$arg" in
        --eval-only) EVAL_ONLY=1 ;;
        *) PHASEA_CKPT="$arg" ;;
    esac
done

# 1. Verify no training is still running before replacing binary
if pgrep -x puffer_clash26 >/dev/null 2>&1; then
    echo "ERROR: puffer_clash26 is still running! Wait for Phase A to finish first."
    ps -C puffer_clash26 -o pid,%cpu,etime,args
    exit 1
fi

# 2. Locate Phase A final checkpoint (prefer run 1795788266563, exclude Hog26 seed 1795750504725)
if [ -z "$PHASEA_CKPT" ]; then
    if [ -d /workspace/pufferlib/checkpoints/clash26/1795788266563 ]; then
        PHASEA_CKPT="$(find /workspace/pufferlib/checkpoints/clash26/1795788266563 -name '*.bin' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
    else
        PHASEA_CKPT="$(find /workspace/pufferlib/checkpoints/clash26 -path '*1795750504725*' -prune -o -name '*.bin' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
    fi
fi
if [ -z "$PHASEA_CKPT" ] || [ ! -f "$PHASEA_CKPT" ]; then
    echo "ERROR: Could not find Phase A checkpoint in checkpoints/clash26/"
    exit 1
fi
SEED_CKPT="/workspace/pufferlib/checkpoints/seeds/hog26_1B.bin"
if [ ! -f "$SEED_CKPT" ]; then
    echo "ERROR: Missing Hog 2.6 1.0B seed at $SEED_CKPT"
    exit 1
fi
echo "=== Phase A Checkpoint : $PHASEA_CKPT ==="
echo "=== Hog 2.6 1.0B Seed  : $SEED_CKPT ==="

# 3. Promote staged Level 1 sources & compile with AVX2 + O3 + bf16 obs
if [ -f /workspace/stage_lvl1/clash26.h ]; then
    cp /workspace/stage_lvl1/clash26.h /workspace/pufferlib/ocean/clash26/clash26.h
    cp /workspace/stage_lvl1/clash26.ini /workspace/pufferlib/config/clash26.ini
    cp /workspace/stage_lvl1/test_clash26.c /workspace/pufferlib/tests/test_clash26.c
fi
echo "=== Building Level 1 puffer_clash26 (bf16 obs, LUT masks, dense pools, -O3 -march=native) ==="
export NVCC_EXTRA="-Xcompiler=-O3 -Xcompiler=-march=native -Xcompiler=-fno-math-errno"
./build.sh clash26 puffer_clash26
ls -lh ./puffer_clash26

# 4. Evaluate Phase A GIANTBEAT vs 4-rung Bot Ladder + Head-to-Head vs Hog 2.6 1.0B
echo "=== Evaluating Phase A GIANTBEAT ===" | tee /workspace/phaseA_eval.log
for rung in 0 1 2 3; do
    echo "--- Bot rung $rung (GIANTBEAT vs all 10 decks, 1024 games) ---" | tee -a /workspace/phaseA_eval.log
    ./puffer_clash26 eval \
        --base.load_model_path="$PHASEA_CKPT" \
        --base.eval_episodes=1024 \
        --vec.total_agents=2048 --vec.num_buffers=4 --vec.num_threads=16 \
        --vec.num_policies=1 --vec.hist_policy_percent=0 \
        --selfplay.enabled=0 \
        --env.num_agents=1 --env.num_bots=1 --env.bot_policy="$rung" \
        --env.p0_deck=9 --env.p1_deck=-1 \
        2>&1 | tee -a /workspace/phaseA_eval.log | grep -E "CUDA_EVAL|perf|crowns|invalids" || true
done

echo "--- Head-to-Head: Phase A GIANTBEAT (P0, deck 9) vs Hog 2.6 1.0B (P1, deck 0), 1024 games ---" | tee -a /workspace/phaseA_eval.log
./puffer_clash26 match \
    --base.load_model_path="$PHASEA_CKPT" \
    --base.load_enemy_model_path="$SEED_CKPT" \
    --base.eval_episodes=1024 \
    --vec.total_agents=2048 --vec.num_buffers=4 --vec.num_threads=16 \
    --env.num_agents=2 --env.num_bots=0 \
    --env.p0_deck=9 --env.p1_deck=0 \
    2>&1 | tee -a /workspace/phaseA_eval.log | grep -E "CUDA_EVAL|perf|crowns|invalids" || true

if [ "$EVAL_ONLY" = "1" ]; then
    echo "=== Eval complete (--eval-only set, not launching Phase B) ==="
    exit 0
fi

# 5. Launch Phase B (2.0B Self-Play League: GIANTBEAT warm-start + Hog 2.6 1.0B seeded pool)
tmux kill-session -t phaseB 2>/dev/null || true
tmux new-session -d -s phaseB \
    "cd /workspace/pufferlib && KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE ./puffer_clash26 train \
    --vec.num_threads=16 --vec.num_buffers=4 \
    --selfplay.enabled=1 --selfplay.eval_bot_threads=16 \
    --base.load_model_path=\"$PHASEA_CKPT\" \
    --base.load_enemy_model_path=\"$SEED_CKPT\" \
    --train.total_timesteps=2000000000 \
    2>&1 | tee /workspace/phaseB.log; bash"

echo "=== Phase B launched in tmux session 'phaseB'! ==="
tmux ls
