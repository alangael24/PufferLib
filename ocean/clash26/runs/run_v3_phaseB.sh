#!/bin/bash
# Phase B only (stage 2 of run_v3.sh), from the final Phase A checkpoint.
cd /workspace/pufferlib
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
PHASEA_CKPT=/workspace/pufferlib/checkpoints/clash26/v3_phaseA/0000000499646464.bin
echo "=== [STAGE 2/2] v3.1 Fast U-Net Phase B Symmetrized Self-Play (2.0B steps from $PHASEA_CKPT) ==="
./puffer_clash26 train   --base.run_id=v3_phaseB --base.checkpoint_interval=125   --vec.num_threads=12 --vec.num_buffers=4 --vec.num_policies=3 --vec.hist_policy_percent=0.40   --selfplay.enabled=1 --selfplay.eval_bot_threads=12   --base.load_model_path="$PHASEA_CKPT"   --base.load_enemy_model_path="$PHASEA_CKPT"   --env.num_agents=2 --env.num_bots=0 --env.p0_deck=-1 --env.p1_deck=-1   --env.p0_level=-3 --env.p1_level=-3 --env.focus_deck=9 --env.hog26_bias=0.65   --train.horizon=128 --train.minibatch_size=32768 --train.gamma=0.999 --train.gae_lambda=0.97   --train.learning_rate=0.003 --train.replay_ratio=1.0 --train.ent_coef=0.0025   --train.anneal_ent_coef=1 --train.min_ent_coef_ratio=0.12   --train.total_timesteps=2000000000   2>&1 | tee /workspace/v3_phaseB.log
