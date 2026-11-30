#!/bin/bash
# v4.5 N2: fine-tune N0 final (v4.4, 800M) on OUR deck at the user's levels (Arrows 6) against
# everything (opp_mix: 15% mirror, 30% Giant counters, 35% random 109-card decks, 20% meta),
# opponent levels randomized around ours, with mixed adaptive scenario starts (50% of
# matches: pushes at the bridge, damaged/fallen towers, closing seconds, overtime, lopsided
# elixir, clumps to punish with a spell) and the zero-sum spell value reward.
# Pool: N0 final, N1 final, M2 (so it keeps beating older styles).
# No set -e: the post-train eval crash (cudaMalloc) at exit is expected.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N0=$B/N0_final.bin; N1=$B/N1_final.bin; M2=$B/M2_v44.bin
echo "=== v45_N2 from $N0 ===" | tee -a /workspace/v45.log
./puffer_clash26 train --base.run_id=v45_N2 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.5 --env.spell_value_scale=0.02 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N0" --base.load_enemy_model_path="$N0,$N1,$M2" \
  --train.learning_rate=0.0008 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
  --train.total_timesteps=600000000 2>&1 | tee /workspace/v45_N2.log
echo "STAGE_EXIT v45_N2 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v45_N2/*.bin | head -1)" | tee -a /workspace/v45.log
