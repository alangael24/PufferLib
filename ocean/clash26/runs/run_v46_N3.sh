#!/bin/bash
# v4.6 N3: fine-tune N2 final (600M) for defence and counterpushes. Same mix as N2 (our deck at
# the user's levels vs mirror / Giant counters / random 109-card decks / meta, 50% adaptive
# scenario starts) plus:
#   - the elixir trade reward (trade_value_scale): potential-based, zero-sum, tanks included,
#     so a cheap defence and defenders that survive it are credited when they happen;
#   - the counterpush scenario (7) and push archetypes from the whole pool in scenario 1
#     (Hog, Balloon, Golem, Lava, Royal Giant, E-Barbs, split lanes...).
# spell_value_scale drops to 0.01: the trade reward already pays for spell damage on troops.
# Pool: N2 final, N0 final, N1 final, M2 (keeps beating older styles).
# No set -e: the post-train eval crash (cudaMalloc) at exit is expected.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N2=$B/N2_final.bin; N0=$B/N0_final.bin; N1=$B/N1_final.bin; M2=$B/M2_v44.bin
echo "=== v46_N3 from $N2 ===" | tee -a /workspace/v46.log
./puffer_clash26 train --base.run_id=v46_N3 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.5 --env.spell_value_scale=0.01 --env.trade_value_scale=0.005 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N2" --base.load_enemy_model_path="$N2,$N0,$N1,$M2" \
  --train.learning_rate=0.0008 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
  --train.total_timesteps=800000000 2>&1 | tee /workspace/v46_N3.log
echo "STAGE_EXIT v46_N3 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v46_N3/*.bin | head -1)" | tee -a /workspace/v46.log
