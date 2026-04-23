"""
DSRL training on real Franka FR3 with VisionDiffusionMLP base policy.

Adapted from train_dsrl.py for:
- Real robot (FrankaBlockPickupEnv) instead of sim envs
- DummyVecEnv (n_envs=1) instead of SubprocVecEnv
- VisionDiffusionPolicyEnvWrapper instead of DiffusionPolicyEnvWrapper
- Human-in-the-loop reward at episode boundaries
- No robomimic/d4rl imports

Usage:
  python train_dsrl_franka.py --config-name dsrl_block_pickup
"""

import os
import warnings
warnings.filterwarnings("ignore")
import math
import torch
import random
import wandb
import numpy as np
import hydra
from omegaconf import OmegaConf
import sys

sys.path.append('./dppo')

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from env_utils import ActionChunkWrapper, VisionDiffusionPolicyEnvWrapper
from utils import load_base_policy, LoggingCallback
from franka_env import FrankaBlockPickupEnv

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

base_path = os.path.dirname(os.path.abspath(__file__))


@hydra.main(
    config_path=os.path.join(base_path, "cfg/franka"),
    config_name="dsrl_block_pickup.yaml",
    version_base=None,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.use_wandb:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.name,
            group=cfg.wandb.group,
            monitor_gym=True,
            save_code=True,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)

    # ── Build environment ──────────────────────────────────────────────────
    def make_env():
        env = FrankaBlockPickupEnv(
            robot_host=cfg.robot_host,
            robot_port=cfg.robot_port,
            action_port=cfg.action_port,
            camera_scripts_dir=cfg.camera_scripts_dir,
            normalization_path=cfg.normalization_path,
            control_hz=cfg.control_hz,
            max_episode_steps=cfg.env.max_episode_steps,
            initial_pose_idx=cfg.initial_pose_idx,
        )
        env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
        return env

    base_policy = load_base_policy(cfg)

    # Single env — DummyVecEnv (no subprocess for real robot)
    env = DummyVecEnv([make_env])
    env = VisionDiffusionPolicyEnvWrapper(env, cfg, base_policy)

    # ── SAC setup ──────────────────────────────────────────────────────────
    post_linear_modules = None
    if cfg.train.use_layer_norm:
        post_linear_modules = [torch.nn.LayerNorm]

    net_arch = [cfg.train.layer_size] * cfg.train.num_layers
    policy_kwargs = dict(
        net_arch=dict(pi=net_arch, qf=net_arch),
        activation_fn=torch.nn.Tanh,
        log_std_init=0.0,
        post_linear_modules=post_linear_modules,
        n_critics=cfg.train.n_critics,
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=cfg.train.actor_lr,
        buffer_size=2_000_000,
        learning_starts=1,
        batch_size=cfg.train.batch_size,
        tau=cfg.train.tau,
        gamma=cfg.train.discount,
        train_freq=cfg.train.train_freq,
        gradient_steps=cfg.train.utd,
        action_noise=None,
        optimize_memory_usage=False,
        ent_coef="auto" if cfg.train.ent_coef == -1 else cfg.train.ent_coef,
        target_update_interval=1,
        target_entropy="auto" if cfg.train.target_ent == -1 else cfg.train.target_ent,
        use_sde=False,
        sde_sample_freq=-1,
        tensorboard_log=cfg.logdir,
        verbose=1,
        policy_kwargs=policy_kwargs,
    )

    # ── Callbacks ──────────────────────────────────────────────────────────
    checkpoint_callback = CheckpointCallback(
        save_freq=cfg.save_model_interval,
        save_path=cfg.logdir + "/checkpoint/",
        name_prefix="ft_policy",
        save_replay_buffer=cfg.save_replay_buffer,
        save_vecnormalize=True,
    )

    # No separate eval env for real robot — eval IS training (human labels)
    logging_callback = LoggingCallback(
        action_chunk=cfg.act_steps,
        eval_episodes=0,  # skip automatic eval
        log_freq=MAX_STEPS,
        use_wandb=cfg.use_wandb,
        eval_env=None,
        eval_freq=cfg.eval_interval,
        num_train_env=cfg.env.n_envs,
        num_eval_env=cfg.env.n_eval_envs,
        rew_offset=cfg.env.reward_offset,
        algorithm=cfg.algorithm,
        max_steps=MAX_STEPS,
        deterministic_eval=False,
    )

    # ── Initial rollouts (skip for real robot by default) ──────────────────
    if cfg.train.init_rollout_steps > 0:
        from utils import collect_rollouts
        collect_rollouts(model, env, cfg.train.init_rollout_steps, base_policy, cfg)
        logging_callback.set_timesteps(cfg.train.init_rollout_steps)

    callbacks = [checkpoint_callback, logging_callback]

    print("\n" + "=" * 60)
    print("  DSRL Franka Training")
    print(f"  Algorithm: {cfg.algorithm}")
    print(f"  SAC steps/episode: {MAX_STEPS}")
    print(f"  Action chunk: {cfg.act_steps}")
    print(f"  Control Hz: {cfg.control_hz}")
    print("=" * 60 + "\n")

    # ── Train ──────────────────────────────────────────────────────────────
    model.learn(
        total_timesteps=20_000_000,
        callback=callbacks,
    )

    model.save(cfg.logdir + "/checkpoint/final")
    env.close()
    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
