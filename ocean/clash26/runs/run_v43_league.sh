#!/bin/bash
# v4.3: fine-tune the v4.2 generalist on GIANTBEAT at the user's real levels, against
# domain-randomized opponents (procedural decks 40%, levels around the user's, deploy delay
# jitter), then an exploiter league: exploiter vs frozen main -> main vs pool with exploiter.
#   M0 (400M) -> E1 (300M) -> M1 (400M) -> E2 (300M) -> M2 (400M)
# No set -e: the post-train eval crash (cudaMalloc) after each stage is expected.
cd /workspace/v43
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
CK=/workspace/v43/checkpoints/clash26
GEN=/workspace/v43/base
AGENTS=3072
COMMON="--vec.total_agents=$AGENTS --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 \
  --env.proc_deck_frac=0.4 --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8"

last() { ls -t "$CK/$1"/*.bin 2>/dev/null | head -n 1; }

# Main: GIANTBEAT 80% (side 0, user levels) vs everything; 70% of games vs frozen pool.
main_stage() {  # run_id from_ckpt enemy_seeds steps
  echo "=== main $1 from $2 (pool $3), $4 steps ===" | tee -a /workspace/v43.log
  ./puffer_clash26 train --base.run_id=$1 --base.checkpoint_interval=125 $COMMON \
    --env.hog26_bias=0.8 --env.focus_side=0 \
    --vec.num_policies=3 --vec.hist_policy_percent=0.70 --selfplay.freeze_pool=0 \
    --base.load_model_path="$2" --base.load_enemy_model_path="$3" \
    --train.learning_rate=0.001 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
    --train.total_timesteps=$4 2>&1 | tee /workspace/v43_$1.log
  echo "STAGE_EXIT $1 ${PIPESTATUS[0]} last=$(last $1)" | tee -a /workspace/v43.log
}

# Exploiter: starts from the main, plays only against the frozen main (GIANTBEAT, side 1,
# user levels); the exploiter side gets procedural/meta decks at randomized levels.
exploit_stage() {  # run_id main_ckpt steps
  echo "=== exploiter $1 vs frozen $2, $3 steps ===" | tee -a /workspace/v43.log
  ./puffer_clash26 train --base.run_id=$1 --base.checkpoint_interval=125 $COMMON \
    --env.hog26_bias=1.0 --env.focus_side=1 \
    --vec.num_policies=2 --vec.hist_policy_percent=1.0 --selfplay.freeze_pool=1 \
    --base.load_model_path="$2" --base.load_enemy_model_path="$2" \
    --train.learning_rate=0.002 --train.ent_coef=0.002 --train.anneal_ent_coef=1 \
    --train.total_timesteps=$3 2>&1 | tee /workspace/v43_$1.log
  echo "STAGE_EXIT $1 ${PIPESTATUS[0]} last=$(last $1)" | tee -a /workspace/v43.log
}

need() { if [ -z "$1" ]; then echo "MISSING CHECKPOINT: stopping" | tee -a /workspace/v43.log; exit 1; fi; }

G30=$GEN/0000002999844864.bin; G25=$GEN/0000002506752000.bin; G20=$GEN/0000001966080000.bin
main_stage v43_M0 $G30 "$G30,$G25,$G20" 400000000;      M0=$(last v43_M0); need "$M0"
exploit_stage v43_E1 $M0 300000000;                     E1=$(last v43_E1); need "$E1"
main_stage v43_M1 $M0 "$E1,$M0,$G30" 400000000;         M1=$(last v43_M1); need "$M1"
exploit_stage v43_E2 $M1 300000000;                     E2=$(last v43_E2); need "$E2"
main_stage v43_M2 $M1 "$E2,$E1,$M1" 400000000;          M2=$(last v43_M2); need "$M2"
echo "=== v4.3 LEAGUE COMPLETE: final main $M2 ===" | tee -a /workspace/v43.log
