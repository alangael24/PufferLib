#!/bin/bash
# v4.8 N5: fine-tune N4 final for defence that does not over-commit. Same mix as N4 (our deck
# at the user's levels vs mirror / Giant counters / random 109-card decks / meta, 50% adaptive
# scenario starts, trade + spell value rewards, 80% of episodes are interaction drills) plus:
#   - drill_wave2 0.4: 40% of drills get a second threat 6-10 s in (half the time in the other
#     lane), so spending more than the first threat needs costs tower HP on the second;
#   - drill_board 0.8: at the end of a drill, troops left on the board count 80% of banked
#     elixir (elixir in hand answers anything, a troop on the board is committed).
# Pool (v4.6 format): N4 final, N3 final, N2 final, N0 final.
# No set -e: the post-train eval crash (cudaMalloc) at exit is expected.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N4=$(ls -t /workspace/v45/checkpoints/clash26/v47_N4/*.bin | head -1)
cp "$N4" $B/N4_final_v46.bin
N4=$B/N4_final_v46.bin; N3=$B/N3_final_v46.bin; N2=$B/N2_final_v46.bin; N0=$B/N0_final_v46.bin
echo "=== v48_N5 from $N4 ===" | tee -a /workspace/v48.log
./puffer_clash26 train --base.run_id=v48_N5 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.5 --env.spell_value_scale=0.01 --env.trade_value_scale=0.005 \
  --env.drill_frac=0.8 --env.drill_wave2=0.4 --env.drill_board=0.8 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N4" --base.load_enemy_model_path="$N4,$N3,$N2,$N0" \
  --train.learning_rate=0.0008 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
  --train.total_timesteps=1200000000 2>&1 | tee /workspace/v48_N5.log
echo "STAGE_EXIT v48_N5 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v48_N5/*.bin | head -1)" | tee -a /workspace/v48.log
