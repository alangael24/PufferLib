#!/bin/bash
# v4.9 N6: fine-tune N4 final (best of N3/N4/N5 in full matches, 2026-11-29 h2h) with:
#   - drill threats deployed before the river (ego y 11-14.5, heavy 9-14; was 13.5-18.5, which
#     made Royal Giant cost 45% of a tower instead of 27%), drills lengthened by the walk;
#   - drill_frac 0.4 (drills ~5% of steps instead of ~24%): drills improved drill scores but not
#     full matches, so the steps go back to full matches and scenarios;
#   - pbrs_gamma = 0.999 = train.gamma (tower and trade shaping were not policy-invariant).
# Everything else as N5 (second wave 0.4, drill_board 0.8, scenarios 0.5, opp mix).
# Pool (v4.6 format): N4 final, N5 final, N3 final, N2 final.
# No set -e: the post-train eval crash (cudaMalloc) at exit is expected.
cd /workspace/v45
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
B=/workspace/v45/base
N4=$B/N4_final_v46.bin; N5=$B/N5_final_v46.bin; N3=$B/N3_final_v46.bin; N2=$B/N2_final_v46.bin
echo "=== v49_N6 from $N4 ===" | tee -a /workspace/v49.log
./puffer_clash26 train --base.run_id=v49_N6 --base.checkpoint_interval=125 \
  --vec.total_agents=3072 --vec.num_threads=8 --vec.num_buffers=4 \
  --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1 \
  --env.focus_deck=9 --env.focus_side=-1 --env.hog26_bias=1.0 --env.opp_mix=1 \
  --env.p0_level=-3 --env.p1_level=-3 --env.focus_opp_level=-4 --env.proc_deck_frac=0.6 \
  --env.scenario_frac=0.5 --env.spell_value_scale=0.01 --env.trade_value_scale=0.005 \
  --env.drill_frac=0.4 --env.drill_wave2=0.4 --env.drill_board=0.8 --env.pbrs_gamma=0.999 \
  --env.deploy_delay=1.0 --env.deploy_delay_min=0.85 --env.deploy_delay_max=1.35 \
  --train.horizon=128 --train.minibatch_size=16384 --train.gamma=0.999 --train.gae_lambda=0.97 \
  --train.replay_ratio=1.0 --train.min_ent_coef_ratio=0.12 --selfplay.enabled=1 --selfplay.eval_bot_threads=8 \
  --vec.num_policies=3 --vec.hist_policy_percent=0.6 --selfplay.freeze_pool=0 \
  --base.load_model_path="$N4" --base.load_enemy_model_path="$N4,$N5,$N3,$N2" \
  --train.learning_rate=0.0008 --train.ent_coef=0.001 --train.anneal_ent_coef=1 \
  --train.total_timesteps=1200000000 2>&1 | tee /workspace/v49_N6.log
echo "STAGE_EXIT v49_N6 ${PIPESTATUS[0]} last=$(ls -t /workspace/v45/checkpoints/clash26/v49_N6/*.bin | head -1)" | tee -a /workspace/v49.log
