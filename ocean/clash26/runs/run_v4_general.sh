#!/bin/bash
# v4 (18x32) generalist pretraining: Phase A vs bots, then symmetric self-play.
# All 15 decks with equal weight (hog26_bias=0), even levels (Lv 11 vs Lv 11).
# No set -e: a crash on Phase A exit must not stop Phase B (it did in v3).
cd /workspace/pufferlib
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
COMMON="--vec.num_threads=8 --vec.num_buffers=4 \
  --env.p0_deck=-1 --env.p1_deck=-1 --env.hog26_bias=0.0 --env.focus_deck=9 \
  --env.p0_level=11 --env.p1_level=11 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12"

echo "=== [1/2] v4 generalist Phase A: 500M vs mixed bots, 15 decks, Lv 11 vs Lv 11 ==="
./puffer_clash26 train --base.run_id=v4_genA --base.checkpoint_interval=250 $COMMON \
  --vec.num_policies=1 --vec.hist_policy_percent=0 --selfplay.enabled=0 \
  --env.num_agents=1 --env.num_bots=1 --env.bot_policy=-1 \
  --train.learning_rate=0.004 --train.ent_coef=0.003 \
  --train.total_timesteps=500000000 2>&1 | tee /workspace/v4_genA.log
echo "PHASE_A_EXIT ${PIPESTATUS[0]}" | tee -a /workspace/v4_genA.log

A_CKPT=$(ls -t /workspace/pufferlib/checkpoints/clash26/v4_genA/*.bin | head -n 1)
echo "=== [2/2] v4 generalist Phase B: 2.0B symmetric self-play from $A_CKPT ==="
./puffer_clash26 train --base.run_id=v4_genB --base.checkpoint_interval=125 $COMMON \
  --vec.num_policies=3 --vec.hist_policy_percent=0.40 \
  --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --base.load_model_path="$A_CKPT" --base.load_enemy_model_path="$A_CKPT" \
  --env.num_agents=2 --env.num_bots=0 \
  --train.learning_rate=0.003 --train.ent_coef=0.0025 --train.anneal_ent_coef=1 \
  --train.total_timesteps=2000000000 2>&1 | tee /workspace/v4_genB.log
echo "PHASE_B_EXIT ${PIPESTATUS[0]}" | tee -a /workspace/v4_genB.log
echo "=== v4 GENERALIST COMPLETE ==="
