#!/bin/bash
set -euo pipefail
cd /workspace/pufferlib
export KMP_BLOCKTIME=0
export OMP_WAIT_POLICY=PASSIVE

echo '=== [STAGE 1/2] v3.1 Fast U-Net Phase A (500M steps vs BOT_PRO_V2 mixed, 15 decks / 45 cards, horizon=128) ==='
./puffer_clash26 train   --base.run_id=v3_phaseA --base.checkpoint_interval=250   --vec.num_threads=12 --vec.num_buffers=4 --vec.num_policies=1 --vec.hist_policy_percent=0   --selfplay.enabled=0   --env.num_agents=1 --env.num_bots=1 --env.bot_policy=-1   --env.p0_deck=9 --env.p1_deck=-1 --env.p0_level=-1 --env.p1_level=-2   --train.horizon=128 --train.minibatch_size=32768 --train.gamma=0.999 --train.gae_lambda=0.97   --train.learning_rate=0.004 --train.replay_ratio=1.0 --train.ent_coef=0.003 --train.min_ent_coef_ratio=0.12   --train.total_timesteps=500000000   2>&1 | tee /workspace/v3_phaseA.log

PHASEA_CKPT=$(ls -t /workspace/pufferlib/checkpoints/clash26/v3_phaseA/*.bin | head -n 1)
echo "=== [STAGE 2/2] v3.1 Fast U-Net Phase B Symmetrized Self-Play (2.0B steps from $PHASEA_CKPT) ==="
./puffer_clash26 train   --base.run_id=v3_phaseB --base.checkpoint_interval=125   --vec.num_threads=12 --vec.num_buffers=4 --vec.num_policies=3 --vec.hist_policy_percent=0.40   --selfplay.enabled=1 --selfplay.eval_bot_threads=12   --base.load_model_path="$PHASEA_CKPT"   --base.load_enemy_model_path="$PHASEA_CKPT"   --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1   --env.p0_level=-3 --env.p1_level=-3 --env.focus_deck=9 --env.hog26_bias=0.65   --train.horizon=128 --train.minibatch_size=32768 --train.gamma=0.999 --train.gae_lambda=0.97   --train.learning_rate=0.003 --train.replay_ratio=1.0 --train.ent_coef=0.0025   --train.anneal_ent_coef=1 --train.min_ent_coef_ratio=0.12   --train.total_timesteps=2000000000   2>&1 | tee /workspace/v3_phaseB.log

echo '=== v3.1 PIPELINE COMPLETE ==='
