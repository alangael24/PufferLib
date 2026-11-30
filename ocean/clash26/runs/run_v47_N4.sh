#!/bin/bash
# v4.7 N4: fine-tune N3 final (warm-started to the v4.6 observation: own cycle + drill time,
# zero columns, so it starts as N3) for defence. Same mix as N3 (our deck at the user's levels
# vs mirror / Giant counters / random 109-card decks / meta, 50% adaptive scenario starts,
# trade + spell value rewards) plus interaction drills:
#   - drill_frac 0.8 of episodes are 12-20 s drills (~27% of steps): a threat from any of the
#     73 troop cards at the bridge (half the time with support), the defender with a random
#     hand and random elixir (30% at 0-3), scored by elixir traded minus tower HP lost
#     (20 elixir per tower); threats our deck defends badly come up more often.
# Pool (all v4.6 format): N3 final, N2 final, N0 final, M2.
# No set -e: the post-train eval crash (cudaMalloc) at exit is expected.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N3=$B/N3_final_v46.bin; N2=$B/N2_final_v46.bin; N0=$B/N0_final_v46.bin; M2=$B/M2_v46.bin
echo "=== v47_N4 from $N3 ===" | tee -a /workspace/v47.log
./puffer_clash26 train --base.run_id=v47_N4 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.5 --env.spell_value_scale=0.01 --env.trade_value_scale=0.005 \
  --env.drill_frac=0.8 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N3" --base.load_enemy_model_path="$N3,$N2,$N0,$M2" \
  --train.learning_rate=0.0008 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
  --train.total_timesteps=1200000000 2>&1 | tee /workspace/v47_N4.log
echo "STAGE_EXIT v47_N4 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v47_N4/*.bin | head -1)" | tee -a /workspace/v47.log
