#!/bin/bash
# v4.2 (light 18x32 U-Net) generalist: short warm-up vs bots, then pure self-play.
# All 15 decks equally (hog26_bias=0), even levels (Lv 11 vs Lv 11).
cd /workspace/v42
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
MB=16384
A_STEPS=300000000
B_STEPS=3000000000
common() {
  echo "--vec.total_agents=$1 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.p0_deck=-1 --env.p1_deck=-1 --env.hog26_bias=0.0 --env.focus_deck=9 \
  --env.p0_level=11 --env.p1_level=11 \
  --train.horizon=128 --train.minibatch_size=$MB --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12"
}
nckpt() { ls "$1"/*.bin 2>/dev/null | wc -l; }

echo "=== [1/2] v4.2 warm-up: 300M vs mixed bots, 15 decks, Lv 11 vs Lv 11, 4096 agents ==="
./puffer_clash26 train --base.run_id=v42_A --base.checkpoint_interval=250 $(common 4096) \
  --vec.num_policies=1 --vec.hist_policy_percent=0 --selfplay.enabled=0 \
  --env.num_agents=1 --env.num_bots=1 --env.bot_policy=-1 \
  --train.learning_rate=0.004 --train.ent_coef=0.003 \
  --train.total_timesteps=$A_STEPS 2>&1 | tee /workspace/v42_A.log
echo "PHASE_A_EXIT ${PIPESTATUS[0]}" | tee -a /workspace/v42_A.log

# The crash after training ends is expected (post-train eval alloc); no checkpoint is not.
A_CKPT=$(ls -t checkpoints/clash26/v42_A/*.bin 2>/dev/null | head -n 1)
if [ -z "$A_CKPT" ]; then echo "NO PHASE A CHECKPOINT: stopping"; exit 1; fi
A_CKPT="$PWD/$A_CKPT"

# Self-play needs more VRAM than the warm-up: fall back to fewer agents if it fails to start
# (a start failure leaves at most the initial pool checkpoint in v42_B).
for AG in 4096 3072 2048; do
  rm -rf checkpoints/clash26/v42_B
  echo "=== [2/2] v4.2 self-play: $B_STEPS steps, $AG agents, from $A_CKPT ===" | tee -a /workspace/v42_B.log
  ./puffer_clash26 train --base.run_id=v42_B --base.checkpoint_interval=125 $(common $AG) \
    --vec.num_policies=3 --vec.hist_policy_percent=0.40 \
    --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
    --base.load_model_path="$A_CKPT" --base.load_enemy_model_path="$A_CKPT" \
    --env.num_agents=2 --env.num_bots=0 \
    --train.learning_rate=0.003 --train.ent_coef=0.0025 --train.anneal_ent_coef=1 \
    --train.total_timesteps=$B_STEPS 2>&1 | tee -a /workspace/v42_B.log
  RC=${PIPESTATUS[0]}
  echo "PHASE_B_EXIT $RC agents=$AG checkpoints=$(nckpt checkpoints/clash26/v42_B)" | tee -a /workspace/v42_B.log
  if [ "$(nckpt checkpoints/clash26/v42_B)" -gt 1 ]; then break; fi
done
echo "=== v4.2 COMPLETE ==="
