#!/bin/bash
# v5.0 N7: clean full-match fine-tune from N6 final with truly policy-invariant shaping:
#   - drill_frac = 0.0 (no short drill contamination or drill_board=0.8 elixir hoarding);
#   - scenario_frac = 0.25 (75% real matches starting from t=0 -> proper openings & macro);
#   - combat_trade_scale = 0.0 and spell_value_scale = 0.0 (removes non-PBRS double-counting
#     and spell-cost tax; keeps only win/loss + pure gamma=0.999 PBRS towers & elixir trade);
#   - overflow_grace_sec = 1.0 (tighter anti-leak discipline at 10 elixir when ahead);
#   - Scenario 7 counterpush tower-lane bug fixed for side 1.
# Pool (v4.6 format): N6 final, N5 final, N4 final, N3 final.
# eval_bot_games = 0 avoids the post-train double-alloc cudaMalloc crash at exit.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N6=$B/N6_final_v46.bin; N5=$B/N5_final_v46.bin; N4=$B/N4_final_v46.bin; N3=$B/N3_final_v46.bin
echo "=== v50_N7 from $N6 ===" | tee -a /workspace/v50.log
./puffer_clash26 train --base.run_id=v50_N7 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.25 --env.spell_value_scale=0.0 --env.trade_value_scale=0.005 \
  --env.combat_trade_scale=0.0 --env.overflow_grace_sec=1.0 --env.pbrs_gamma=0.999 \
  --env.drill_frac=0.0 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 \
  --selfplay.enabled=1 --selfplay.eval_bot_games=0 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N6" --base.load_enemy_model_path="$N6,$N5,$N4,$N3" \
  --train.learning_rate=0.0008 --train.ent_coef=0.0012 --train.anneal_ent_coef=1 \
  --train.total_timesteps=1200000000 2>&1 | tee /workspace/v50_N7.log
echo "STAGE_EXIT v50_N7 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v50_N7/*.bin | head -1)" | tee -a /workspace/v50.log
