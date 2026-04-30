#!/usr/bin/env python3
"""
Evaluate DSRL-steered Diffusion Policy on Franka FR3 right arm.

Loads the trained SAC noise policy + base DP, runs rollouts with
SAC-predicted noise steering the diffusion process.

Toggle 'n' to switch between steered (SAC noise) and vanilla (random noise).

Usage:
  python eval_dsrl_dp_franka.py \
    --sac-checkpoint logs/franka-dsrl/.../checkpoint/ft_policy_950_steps.zip \
    --dp-checkpoint ~/dean/dppo_checkpoints/state_8000.pt \
    --normalization ~/dean/dppo_data/franka_right_block_pickup/normalization.npz \
    --max-timesteps 300
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "dppo"))

from model.diffusion.diffusion import DiffusionModel
from model.diffusion.mlp_diffusion import VisionDiffusionMLP
from model.common.vit import VitEncoder
from stable_baselines3 import SAC


# ── Reuse infra from franka_env ──────────────────────────────────────────────
from camera_dashboard import CameraDashboard
from franka_env import (
    RobotStateSubscriber,
    ActionPublisher,
    CameraCapture,
    InitialPoseSampler,
)

GELLO_TO_ARM = [5, 4, 0, 1, 2, 6, 3]


def load_dp_model(checkpoint_path, device="cuda"):
    """Load the Diffusion Policy model with EMA weights."""
    cfg_vit = OmegaConf.create(dict(
        patch_size=8, depth=1, embed_dim=128, num_heads=4,
        embed_style="embed2", embed_norm=0,
    ))
    backbone = VitEncoder(obs_shape=[6, 96, 96], num_channel=6, cfg=cfg_vit)
    network = VisionDiffusionMLP(
        backbone=backbone, action_dim=8, horizon_steps=8, cond_dim=8,
        img_cond_steps=1, augment=False, spatial_emb=128,
        time_dim=32, mlp_dims=[512, 512, 512], residual_style=True,
    )
    model = DiffusionModel(
        network=network, horizon_steps=8, obs_dim=8, action_dim=8,
        denoising_steps=100, device=device, use_ddim=True, ddim_steps=5,
        predict_epsilon=True, denoised_clip_value=1.0,
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema"])
    model.eval()
    return model


def dp_inference(model, state_norm, images, noise=None, device="cuda"):
    """Run DP inference. Returns denormalized action chunk (8, 8)."""
    with torch.no_grad():
        state_t = torch.from_numpy(state_norm).float().unsqueeze(0).unsqueeze(0).to(device)
        img_t = torch.from_numpy(images).float().unsqueeze(0).unsqueeze(0).to(device)
        cond = {"state": state_t, "rgb": img_t}
        if noise is not None:
            # Reshape noise from SAC (flat) to (1, horizon, action_dim)
            noise_t = torch.from_numpy(noise).float().view(1, 8, 8).to(device)
            samples = model(cond=cond, deterministic=False, return_chain=False)
            # Actually need to use controllable noise — check if model supports it
            # For now, inject noise as the initial x in the denoising chain
            # This requires modifying forward or using the noise directly
            # The DiffusionPolicyEnvWrapper does: base_policy(obs, noise_action)
            # which calls forward with the noise as initial_noise
            # Let's replicate that
        samples = model(cond=cond, deterministic=True)
    return samples.trajectories[0].cpu().numpy()  # (8, 8)


def dp_inference_with_noise(model, state_norm, images, noise, device="cuda"):
    """Run DP with SAC-predicted noise steering."""
    with torch.no_grad():
        state_t = torch.from_numpy(state_norm).float().unsqueeze(0).unsqueeze(0).to(device)
        img_t = torch.from_numpy(images).float().unsqueeze(0).unsqueeze(0).to(device)
        cond = {"state": state_t, "rgb": img_t}
        noise_t = torch.from_numpy(noise).float().view(1, 8, 8).to(device)
        # Use noise as the starting point for denoising
        samples = model.forward(cond=cond, deterministic=False, return_chain=False)
    return samples.trajectories[0].cpu().numpy()


class DPWithSACNoise:
    """Wraps DP model to accept SAC noise and denoise through the DP."""
    def __init__(self, dp_model, device="cuda"):
        self.dp_model = dp_model
        self.device = device

    def __call__(self, state_norm, images, noise=None):
        """
        state_norm: (8,) normalized state
        images: (6, 96, 96) uint8
        noise: (64,) from SAC or None for vanilla
        Returns: (8, 8) action chunk
        """
        with torch.no_grad():
            state_t = torch.from_numpy(state_norm).float().unsqueeze(0).unsqueeze(0).to(self.device)
            img_t = torch.from_numpy(images).float().unsqueeze(0).unsqueeze(0).to(self.device)
            cond = {"state": state_t, "rgb": img_t}

            if noise is not None:
                # SAC output is flat (act_steps * action_dim = 64)
                noise_t = torch.from_numpy(noise).float().view(1, 8, 8).to(self.device)
                # Set this as the initial noise for denoising
                cond["noise_action"] = noise_t

            samples = self.dp_model(cond=cond, deterministic=(noise is None))
        return samples.trajectories[0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Evaluate DSRL-steered Diffusion Policy")
    parser.add_argument("--sac-checkpoint", required=True, help="Path to SAC ft_policy_XXX_steps.zip")
    parser.add_argument("--dp-checkpoint", required=True, help="Path to DP state_XXXX.pt")
    parser.add_argument("--normalization", required=True, help="Path to normalization.npz")
    parser.add_argument("--robot-host", default="10.137.70.19")
    parser.add_argument("--robot-port", type=int, default=5555)
    parser.add_argument("--action-port", type=int, default=5556)
    parser.add_argument("--camera-scripts-dir",
                        default=os.path.expanduser("~/dean/rho_infra/scripts/franka_duo"))
    parser.add_argument("--max-timesteps", type=int, default=300)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--initial-pose", type=int, default=10, help="0-indexed pose")
    args = parser.parse_args()

    device = args.device
    act_steps = 8
    action_dim = 8

    # Load normalization
    norm = np.load(args.normalization)
    states_mean = norm["states_mean"]
    states_std = norm["states_std"]
    actions_mean = norm["actions_mean"]
    actions_std = norm["actions_std"]

    # Load DP
    print("Loading Diffusion Policy...")
    dp_model = load_dp_model(args.dp_checkpoint, device)
    dp_wrapper = DPWithSACNoise(dp_model, device)
    print(f"  DP loaded ({sum(p.numel() for p in dp_model.parameters())} params)")

    # Load SAC
    print("Loading SAC noise policy...")
    sac_model = SAC.load(args.sac_checkpoint, device=device)
    print(f"  SAC loaded from {args.sac_checkpoint}")

    # Connect to robot
    print("Connecting to robot...")
    robot_sub = RobotStateSubscriber(args.robot_host, args.robot_port)
    action_pub = ActionPublisher(args.action_port)
    state = robot_sub.wait()
    print(f"  Robot: {'connected' if state else 'TIMEOUT'}")

    # Cameras
    print("Initializing cameras...")
    cameras = CameraCapture(args.camera_scripts_dir)

    # Dashboard
    dashboard = CameraDashboard(type("Env", (), {"_cameras": cameras, "_robot_sub": robot_sub, "_episode_count": 0, "_step_count": 0})(), port=8080)

    # Pose sampler
    pose_sampler = InitialPoseSampler(seed=42)
    pose_sampler._idx = args.initial_pose

    step_time = 1.0 / args.control_hz
    use_sac_noise = True
    episode = 0

    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin.fileno())

        while True:
            episode += 1
            mode_str = "DSRL STEERED" if use_sac_noise else "VANILLA DP"
            print(f"\n=== EVAL Episode {episode} [{mode_str}] ===")
            print(f"  'n' = toggle steering (currently {'ON' if use_sac_noise else 'OFF'})")
            print(f"  'a'/'z' = cycle poses | 'p' = select pose# | 'b' = start | 'q' = quit")
            print(f"  Pose {pose_sampler.index + 1}/{pose_sampler.total}")

            # Pre-episode key loop
            while True:
                if select.select([sys.stdin], [], [], 0.05) == ([sys.stdin], [], []):
                    ch = sys.stdin.read(1)
                    if ch == "b":
                        mode_str = "DSRL STEERED" if use_sac_noise else "VANILLA DP"
                        print(f"  >> STARTING [{mode_str}]")
                        break
                    elif ch == "n":
                        use_sac_noise = not use_sac_noise
                        print(f"  Steering: {'ON (DSRL)' if use_sac_noise else 'OFF (vanilla)'}")
                    elif ch == "a":
                        p = pose_sampler.next()
                        print(f"  Moving to pose {pose_sampler.index + 1}...")
                        _smooth_move(robot_sub, action_pub, p)
                    elif ch == "z":
                        p = pose_sampler.prev()
                        print(f"  Moving to pose {pose_sampler.index + 1}...")
                        _smooth_move(robot_sub, action_pub, p)
                    elif ch == "p":
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                        try:
                            num = int(input(f"  Pose # (1-{pose_sampler.total}): "))
                            if 1 <= num <= pose_sampler.total:
                                pose_sampler._idx = num - 1
                                print(f"  Moving to pose {num}...")
                                tty.setcbreak(sys.stdin.fileno())
                                _smooth_move(robot_sub, action_pub, pose_sampler.current())
                            else:
                                tty.setcbreak(sys.stdin.fileno())
                        except ValueError:
                            tty.setcbreak(sys.stdin.fileno())
                    elif ch == "q":
                        print("  Quitting")
                        return

            # Move to start pose
            _smooth_move(robot_sub, action_pub, pose_sampler.current())
            time.sleep(0.5)

            # Run episode
            step_count = 0
            while step_count < args.max_timesteps:
                # Check for early abort
                if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                    if sys.stdin.read(1) == "q":
                        print("  Aborted")
                        break

                # Get observation
                frame = robot_sub.get()
                if frame is None:
                    time.sleep(0.01)
                    continue

                qpos = np.array(frame["qpos"][:7])
                gripper = frame.get("gripper", [1.0])
                grip_val = float(gripper[0]) if isinstance(gripper, (list, np.ndarray)) else float(gripper)
                raw_state = np.concatenate([qpos, [grip_val]]).astype(np.float32)
                norm_state = ((raw_state - states_mean) / states_std).astype(np.float32)

                # Get images
                cam_frames = cameras.get_frames()
                imgs = []
                for name in ["rs_wrist_right", "zed"]:
                    img = cam_frames.get(name)
                    if img is not None:
                        img = cv2.resize(img, (96, 96))
                    else:
                        img = np.zeros((96, 96, 3), dtype=np.uint8)
                    imgs.append(img)
                images = np.concatenate(imgs, axis=2).transpose(2, 0, 1)  # (6, 96, 96)

                # Get noise from SAC (or None for vanilla)
                noise = None
                if use_sac_noise:
                    noise_action, _ = sac_model.predict(norm_state, deterministic=True)
                    noise = noise_action  # (act_steps * action_dim,) = (64,)

                # Run DP
                action_chunk = dp_wrapper(norm_state, images, noise)  # (8, 8)

                # Execute action chunk
                for t in range(act_steps):
                    if step_count >= args.max_timesteps:
                        break
                    action_norm = action_chunk[t]
                    action_raw = action_norm * actions_std + actions_mean
                    joints_gello = action_raw[:7]
                    # Reorder GELLO → ARM for the action bridge
                    joints_arm = np.zeros(7)
                    for gi in range(7):
                        joints_arm[GELLO_TO_ARM[gi]] = joints_gello[gi]
                    grip = 1.0 if action_raw[7] > 0.5 else 0.0

                    cmd = {
                        "right_joints": joints_arm.tolist(),
                        "right_gripper": grip,
                        "timestamp": time.time(),
                    }
                    action_pub.send(cmd)
                    time.sleep(step_time)
                    step_count += 1

            # Hold position
            frame = robot_sub.get()
            if frame:
                hold = np.array(frame["qpos"][:7])
                for _ in range(30):
                    action_pub.send({"right_joints": hold.tolist(), "right_gripper": 1.0, "timestamp": time.time()})
                    time.sleep(1.0 / 30)

            print(f"  Episode done ({step_count} steps). Returning to pose {pose_sampler.index + 1}...")
            _smooth_move(robot_sub, action_pub, pose_sampler.current())

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        cameras.close()
        robot_sub.close()
        action_pub.close()


def _smooth_move(robot_sub, action_pub, target_joints, duration=3.0, hz=30.0):
    """Smoothly move to target joint positions."""
    frame = robot_sub.get()
    if frame is None:
        return
    start = np.array(frame["qpos"][:7])
    gripper = frame.get("gripper", [1.0])
    start_grip = float(gripper[0]) if isinstance(gripper, (list, np.ndarray)) else float(gripper)
    dt = 1.0 / hz
    steps = int(duration * hz)
    for i in range(steps):
        alpha = 0.5 - 0.5 * np.cos((i / steps) * np.pi)
        joints = start * (1 - alpha) + target_joints * alpha
        cmd = {"right_joints": joints.tolist(), "right_gripper": float(start_grip), "timestamp": time.time()}
        action_pub.send(cmd)
        time.sleep(dt)


if __name__ == "__main__":
    main()
