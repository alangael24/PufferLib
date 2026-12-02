#!/bin/bash
# v6.0 ("AlphaClash") FROM SCRATCH against [N7_v6, N6_v6, N5_v6, N4_v6] + self-play:
#   Architecture (-DCLASH26_V6):
#     - AlphaStar Entity Encoder + zero-atomic Scatter-to-Grid (16 semantic entity ch -> 32x18 stem)
#     - 2x wider fine U-Net & pointer keys (C1 = 32, exact 32-thread warp width)
#   Algorithm & Env:
#     - Prioritized Fictitious Self-Play (pfsp_power = 2.0: 70% hard + 30% var)
#     - Dual-Clip PPO (dual_clip_coef = 3.0, Honor of Kings / JueWu)
#     - Left-Right Mirror Symmetry Augmentation (mirror_aug = 1)
#     - Pure gamma=0.999 PBRS (combat_trade_scale = 0.0, spell_value_scale = 0.0)
#     - Tighter 10-elixir anti-leak (overflow_grace_sec = 1.0) + fixed Scenario 7
#
# Build first with:
#   NVCC_EXTRA=-DCLASH26_V6 ./build.sh clash26 puffer_clash26_v6
# Convert v4.6 pool opponents losslessly with:
#   python3 ocean/clash26/convert_v46_to_v6.py --dir checkpoints/clash26/v46_base checkpoints/clash26/v6_base
set -euo pipefail
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE

B=${V6_BASE_DIR:-checkpoints/clash26/v6_base}
POOL=""
for name in N7_final_v6.bin N6_final_v6.bin N5_final_v6.bin N4_final_v6.bin; do
    if [ -f "$B/$name" ]; then
        POOL="${POOL:+$POOL,}$B/$name"
    fi
done
if [ -z "$POOL" ]; then
    echo "Error: no *_v6.bin opponents found in $B; run convert_v46_to_v6.py first." >&2
    exit 1
fi
THREADS=${V6_THREADS:-12}
echo "=== v60_scratch | threads=$THREADS | pool=$POOL ==="
./puffer_clash26_v6 train --base.run_id=v60_scratch --base.checkpoint_interval=250 \
  --vec.total_agents=3072 --vec.num_threads="$THREADS" --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.25 --env.spell_value_scale=0.0 --env.trade_value_scale=0.005 \
  --env.combat_trade_scale=0.0 --env.overflow_grace_sec=1.0 --env.pbrs_gamma=0.999 \
  --env.mirror_aug=1 --env.drill_frac=0.0 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.dual_clip_coef=3.0 \
  --train.learning_rate=0.0020 --train.anneal_lr=1 --train.min_lr_ratio=0.10 \
  --train.ent_coef=0.0025 --train.anneal_ent_coef=1 --train.min_ent_coef_ratio=0.10 \
  --selfplay.enabled=1 --selfplay.pfsp_power=2.0 --selfplay.opp_timeout_steps=20000000 \
  --selfplay.eval_bot_games=0 --selfplay.eval_bot_threads="$THREADS" \
  --vec.num_policies=3 --vec.hist_policy_percent=0.50 --selfplay.freeze_pool=0 \
  --base.load_enemy_model_path="$POOL" \
  --train.total_timesteps=4000000000
