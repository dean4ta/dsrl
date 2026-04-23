#!/usr/bin/env python3
"""
Diffusion Policy eval on Franka FR3 right arm.

Loads a DPPO-trained VisionDiffusionMLP checkpoint and runs it on the real robot
using ZMQ state/action interface and ZED + RealSense cameras.

Usage (on franka-lambda or 544 with cameras accessible):
  python eval_dp_franka_right.py \
    --checkpoint /data/dean/models/dppo_franka/.../state_5000.pt \
    --normalization /data/dean/dppo_data/franka_right_block_to_bin/normalization.npz \
    --config dppo/cfg/franka/pretrain/diffusion_mlp_img.yaml

Controls:
  'b' = start episode, 'q' = quit
  'a'/'z' = cycle initial poses, 'p' = go to pose #
"""
import argparse
import os
import sys
import time
import select
import tty
import termios
import threading

import cv2
import msgpack
import numpy as np
import torch
import zmq

# ── GELLO→ARM joint reordering ───────────────────────────────────────────────
GELLO_TO_ARM = [5, 4, 0, 1, 2, 6, 3]


# ── ZMQ infrastructure ───────────────────────────────────────────────────────

class RobotStateSubscriber:
    """Subscribe to robot state via ZMQ (CONFLATE = keep latest only)."""

    def __init__(self, host, port):
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.connect(f"tcp://{host}:{port}")
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub.setsockopt(zmq.RCVTIMEO, 500)
        self._sub.setsockopt(zmq.CONFLATE, 1)
        self._latest = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                data = self._sub.recv()
                frame = msgpack.unpackb(data, raw=False)
                with self._lock:
                    self._latest = frame
            except zmq.Again:
                pass

    def get(self):
        with self._lock:
            return self._latest

    def wait(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.get()
            if s is not None:
                return s
            time.sleep(0.1)
        return None

    def close(self):
        self._running = False
        self._thread.join(timeout=2)
        self._sub.close()
        self._ctx.term()


class ActionPublisher:
    """Publish action commands via ZMQ PUB socket."""

    def __init__(self, port):
        self._ctx = zmq.Context()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.bind(f"tcp://0.0.0.0:{port}")
        time.sleep(0.5)

    def send(self, cmd):
        cmd["timestamp"] = time.time()
        self._pub.send(msgpack.packb(cmd, use_bin_type=True))

    def close(self):
        self._pub.close()
        self._ctx.term()


# ── Camera capture ────────────────────────────────────────────────────────────

class CameraCapture:
    """Wraps AsyncMultiCamera from rho_infra capture module."""

    def __init__(self, camera_scripts_dir=None):
        self._ok = False
        try:
            if camera_scripts_dir:
                camera_scripts_dir = os.path.expanduser(camera_scripts_dir)
                sys.path.insert(0, camera_scripts_dir)
            from capture import AsyncMultiCamera, RealSenseCamera, ZEDCamera, hardware_reset_realsense
            from camera_config_right import REALSENSE_SERIALS, ZED_SERIAL as ZED_SN

            print("  Resetting RealSense cameras...")
            hardware_reset_realsense()
            cameras = []
            for name, serial in REALSENSE_SERIALS.items():
                cameras.append(RealSenseCamera(serial, name))
            cameras.append(ZEDCamera(ZED_SN, "zed"))
            self._multi_cam = AsyncMultiCamera(cameras)
            self._multi_cam.start()
            print("  Warming up cameras...")
            for _ in range(60):
                self._multi_cam.get_frames()
                time.sleep(0.03)
            print("  Cameras ready (ZED + right wrist)")
            self._ok = True
        except ImportError as e:
            print(f"  WARNING: Camera import failed ({e}) — using black images")

    def get_frames(self):
        if self._ok:
            return self._multi_cam.get_frames()
        return {
            "zed": np.zeros((720, 1280, 3), dtype=np.uint8),
            "rs_wrist_right": np.zeros((480, 640, 3), dtype=np.uint8),
        }

    def close(self):
        if self._ok:
            self._multi_cam.close()


# ── Initial poses (ARM topic order, from training data) ───────────────────────

_INITIAL_POSES_RAW = [
    [-1.416139, -1.914872, -1.279251, 0.730496, -0.622652, 1.657585, 1.030402],
    [-1.182807, -1.935034, -1.481891, 0.675332, -0.663369, 1.285667, 1.145366],
    [-1.114507, -2.023844, -1.31704, 0.134924, -0.660542, 1.371869, 1.147586],
    [-1.037063, -2.246849, -1.204168, 0.756217, -0.672015, 1.429161, 1.028717],
    [-1.627801, -1.860229, -1.330977, 0.240098, -0.636072, 1.75912, 1.532644],
    [-0.691694, -2.147001, -1.195808, 0.386615, -0.768641, 1.109056, 1.023429],
    [-0.794364, -2.26131, -1.158737, 0.66373, -0.771109, 1.361221, 0.917053],
    [-1.242059, -2.185219, -1.08676, 1.068038, -0.629672, 1.694871, 1.194417],
    [-1.074314, -2.127992, -1.349335, 0.321863, -0.704832, 1.248967, 1.144845],
    [-1.142274, -2.169492, -1.280258, 0.533319, -0.683743, 1.331556, 1.081334],
    [-1.369223, -2.061942, -1.513111, 0.413839, -0.675372, 1.398356, 1.347039],
    [-1.43487, -1.938435, -1.458626, 0.546711, -0.660259, 1.540036, 1.286438],
    [-1.582641, -1.739217, -1.459811, 0.270775, -0.620759, 1.772054, 1.192973],
    [-1.309925, -2.002641, -1.235054, 0.806223, -0.617421, 1.62416, 1.105232],
    [-1.482269, -1.974345, -1.290163, 0.485195, -0.646093, 1.761813, 1.150405],
    [-1.116226, -2.039824, -1.137869, 0.755971, -0.606681, 1.637716, 1.02594],
    [-1.153548, -2.154127, -1.123264, 0.797323, -0.677873, 1.394719, 1.345978],
    [-1.416377, -2.109095, -1.381414, 0.636662, -0.650251, 1.475041, 1.353421],
    [-0.983703, -2.245307, -1.30312, 0.829888, -0.745251, 1.155078, 0.81861],
    [-1.038255, -2.262092, -1.122808, 0.913286, -0.72553, 1.325451, 0.956566],
]


class InitialPoseSampler:
    def __init__(self, seed=42):
        self._poses = [np.array(p) for p in _INITIAL_POSES_RAW]
        self._rng = np.random.RandomState(seed)
        self._order = list(range(len(self._poses)))
        self._rng.shuffle(self._order)
        self._idx = 0

    def current(self):
        return self._poses[self._order[self._idx]]

    def next(self):
        self._idx = (self._idx + 1) % len(self._order)
        return self.current()

    def prev(self):
        self._idx = (self._idx - 1) % len(self._order)
        return self.current()

    @property
    def index(self):
        return self._idx

    @property
    def total(self):
        return len(self._poses)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_dp_model(config_path, checkpoint_path, device="cuda:0"):
    """Instantiate DiffusionModel from YAML config and load EMA weights."""
    from omegaconf import OmegaConf

    # Register resolvers that hydra would normally provide
    try:
        OmegaConf.register_new_resolver("eval", eval)
    except Exception:
        pass
    try:
        from datetime import datetime
        OmegaConf.register_new_resolver("now", lambda pattern: datetime.now().strftime(pattern))
    except Exception:
        pass

    cfg = OmegaConf.load(config_path)

    # Override for inference
    OmegaConf.update(cfg, "model.device", device)
    OmegaConf.update(cfg, "model.use_ddim", True)
    OmegaConf.update(cfg, "model.ddim_steps", 5)
    if OmegaConf.select(cfg, "model.network.augment") is not None:
        OmegaConf.update(cfg, "model.network.augment", False)

    # Add dppo to path so model.* imports resolve
    dppo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dppo")
    if dppo_dir not in sys.path:
        sys.path.insert(0, dppo_dir)

    from hydra.utils import instantiate
    model = instantiate(cfg.model)

    # Load EMA weights (preferred) or model weights
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "ema" in checkpoint:
        model.load_state_dict(checkpoint["ema"], strict=False)
        print(f"  Loaded EMA weights from {os.path.basename(checkpoint_path)}")
    else:
        model.load_state_dict(checkpoint["model"], strict=False)
        print(f"  Loaded model weights from {os.path.basename(checkpoint_path)}")
    if "epoch" in checkpoint:
        print(f"  Checkpoint epoch: {checkpoint['epoch']}")

    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,} ({n_params/1e6:.1f}M)")
    return model


def load_normalization(path):
    """Load normalization stats from npz file."""
    data = np.load(path)
    return {
        "states_mean": data["states_mean"].astype(np.float32),
        "states_std": data["states_std"].astype(np.float32),
        "actions_mean": data["actions_mean"].astype(np.float32),
        "actions_std": data["actions_std"].astype(np.float32),
    }


# ── Observation processing ────────────────────────────────────────────────────

IMG_SIZE = 96


def get_observation(robot_sub, cameras):
    """Get current observation: images + proprioception."""
    frame = robot_sub.get()
    cam_frames = cameras.get_frames()

    if frame is None:
        qpos = np.zeros(7, dtype=np.float32)
        gripper = np.array([0.0], dtype=np.float32)
    else:
        qpos = np.array(frame["qpos"][:7], dtype=np.float32)
        g = frame.get("gripper", [0.0])
        gripper = np.array([float(g[0]) if isinstance(g, (list, np.ndarray)) else float(g)],
                           dtype=np.float32)

    zed_img = cam_frames.get("zed", np.zeros((720, 1280, 3), dtype=np.uint8))
    wrist_img = cam_frames.get("rs_wrist_right", np.zeros((480, 640, 3), dtype=np.uint8))

    return qpos, gripper, zed_img, wrist_img


def prepare_images(zed_img, wrist_img):
    """Resize and stack camera images → (6, 96, 96) uint8.

    Channel order matches training data: [wrist(3), zed(3)]
    (alphabetical sort of camera names: rs_wrist_right < zed).
    """
    wrist_resized = cv2.resize(wrist_img, (IMG_SIZE, IMG_SIZE))
    zed_resized = cv2.resize(zed_img, (IMG_SIZE, IMG_SIZE))
    stacked = np.concatenate([wrist_resized, zed_resized], axis=2)  # (96, 96, 6)
    return stacked.transpose(2, 0, 1).astype(np.uint8)  # (6, 96, 96)


def build_cond(state_norm, images, device):
    """Build condition dict for DiffusionModel.forward().

    Args:
        state_norm: normalized state (8,)
        images: stacked uint8 images (6, 96, 96)
        device: torch device
    Returns:
        cond dict with state (1, 1, 8) and rgb (1, 1, 6, 96, 96)
    """
    state_t = torch.from_numpy(state_norm).float().unsqueeze(0).unsqueeze(0).to(device)
    rgb_t = torch.from_numpy(images).unsqueeze(0).unsqueeze(0).to(device)
    return {"state": state_t, "rgb": rgb_t}


# ── Action execution ──────────────────────────────────────────────────────────

def send_action(action_pub, joints_gello, gripper_val):
    """Send action in GELLO order → reorder to ARM topic order for bridge."""
    joints_arm = np.zeros(7)
    for gi in range(7):
        joints_arm[GELLO_TO_ARM[gi]] = joints_gello[gi]
    grip = 1.0 if gripper_val > 0.5 else 0.0
    cmd = {"right_joints": joints_arm.tolist(), "right_gripper": grip}
    action_pub.send(cmd)


def smooth_move_to(robot_sub, action_pub, target_joints, target_grip=1.0,
                   duration=3.0, hz=30.0):
    """Cosine-interpolate to target pose (ARM topic order)."""
    frame = robot_sub.get()
    if frame is None:
        print("  No robot state — cannot move")
        return
    start = np.array(frame["qpos"][:7])
    g = frame.get("gripper", [1.0])
    start_grip = float(g[0]) if isinstance(g, (list, np.ndarray)) else float(g)

    dt = 1.0 / hz
    steps = int(duration * hz)
    for i in range(steps):
        alpha = 0.5 - 0.5 * np.cos((i / steps) * np.pi)
        joints = start * (1 - alpha) + target_joints * alpha
        grip = start_grip * (1 - alpha) + target_grip * alpha
        cmd = {"right_joints": joints.tolist(), "right_gripper": float(grip),
               "timestamp": time.time()}
        action_pub.send(cmd)
        time.sleep(dt)
    print("  Reached target pose")


# ── Main eval loop ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Diffusion Policy eval on Franka right arm")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to state_XXXX.pt checkpoint")
    parser.add_argument("--normalization", required=True,
                        help="Path to normalization.npz")
    parser.add_argument("--config", required=True,
                        help="Path to DPPO training YAML config")
    parser.add_argument("--robot-host", default="10.137.70.19",
                        help="Robot ZMQ state host (default: franka-control)")
    parser.add_argument("--robot-port", default=5555, type=int)
    parser.add_argument("--action-port", default=5556, type=int)
    parser.add_argument("--max-timesteps", default=200, type=int)
    parser.add_argument("--control-hz", default=30.0, type=float)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--camera-scripts-dir",
                        default="~/dean/rho_infra/scripts/franka_duo",
                        help="Path to capture.py and camera_config_right.py")
    args = parser.parse_args()

    step_time = 1.0 / args.control_hz
    horizon_steps = 8  # action chunk size (must match training config)

    # ── Load model ──
    print("Loading Diffusion Policy model...")
    model = load_dp_model(args.config, args.checkpoint, args.device)

    # ── Load normalization ──
    print("Loading normalization stats...")
    norm = load_normalization(args.normalization)
    print(f"  States mean: {norm['states_mean']}")
    print(f"  States std:  {norm['states_std']}")

    # ── Connect to robot ──
    print("Connecting to robot...")
    robot_sub = RobotStateSubscriber(args.robot_host, args.robot_port)
    action_pub = ActionPublisher(args.action_port)
    state = robot_sub.wait()
    print(f"  Robot state: {'connected' if state else 'TIMEOUT — check franka-control'}")

    # ── Connect to cameras ──
    print("Initializing cameras...")
    cameras = CameraCapture(args.camera_scripts_dir)

    # ── Pose sampler ──
    pose_sampler = InitialPoseSampler(seed=42)
    pose_sampler._idx = 0

    # ── Keyboard-driven eval loop ──
    old_settings = termios.tcgetattr(sys.stdin)
    episode = 0

    try:
        tty.setcbreak(sys.stdin.fileno())

        while True:
            episode += 1
            print(f"\n=== DP EVAL Episode {episode} ===")
            print(f"  'a'/'z' = cycle poses, 'p' = go to pose #")
            print(f"  'b' = start episode, 'q' = quit")
            print(f"  Current pose: {pose_sampler.index + 1}/{pose_sampler.total}")

            # Wait for user command
            while True:
                if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                    ch = sys.stdin.read(1)
                    if ch == 'a':
                        pose = pose_sampler.next()
                        print(f"  Moving to pose {pose_sampler.index + 1}/{pose_sampler.total}...")
                        smooth_move_to(robot_sub, action_pub, pose)
                    elif ch == 'z':
                        pose = pose_sampler.prev()
                        print(f"  Moving to pose {pose_sampler.index + 1}/{pose_sampler.total}...")
                        smooth_move_to(robot_sub, action_pub, pose)
                    elif ch == 'p':
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                        try:
                            num_str = input(f"  Enter pose # (1-{pose_sampler.total}): ")
                            num = int(num_str)
                            if 1 <= num <= pose_sampler.total:
                                pose_sampler._idx = num - 1
                                pose = pose_sampler.current()
                                print(f"  Moving to pose {num}/{pose_sampler.total}...")
                                tty.setcbreak(sys.stdin.fileno())
                                smooth_move_to(robot_sub, action_pub, pose)
                            else:
                                print(f"  Invalid: must be 1-{pose_sampler.total}")
                                tty.setcbreak(sys.stdin.fileno())
                        except ValueError:
                            print("  Invalid number")
                            tty.setcbreak(sys.stdin.fileno())
                    elif ch == 'b':
                        print("  >> STARTING DP ROLLOUT")
                        break
                    elif ch == 'q':
                        print("  Quitting")
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                        robot_sub.close()
                        action_pub.close()
                        cameras.close()
                        return
                time.sleep(0.03)

            # ── Run episode ──
            action_chunk = None
            chunk_idx = 0
            last_step_time = time.time()

            for t in range(args.max_timesteps):
                # Check for early stop
                if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                    if sys.stdin.read(1) == 'q':
                        print("  Stopped early")
                        break

                # Re-query model every horizon_steps
                if t % horizon_steps == 0:
                    qpos, gripper, zed_img, wrist_img = get_observation(robot_sub, cameras)

                    # Prepare state: [qpos(7), gripper(1)] in ARM topic order
                    state_raw = np.concatenate([qpos, gripper]).astype(np.float32)
                    state_norm = (state_raw - norm["states_mean"]) / norm["states_std"]

                    # Prepare images: stack cameras → (6, 96, 96) uint8
                    images = prepare_images(zed_img, wrist_img)

                    # Build condition dict and run inference
                    cond = build_cond(state_norm, images, args.device)
                    with torch.no_grad():
                        sample = model.forward(cond=cond, deterministic=True)
                    action_chunk_norm = sample.trajectories[0].cpu().numpy()  # (8, 8)

                    # Denormalize actions
                    action_chunk = action_chunk_norm * norm["actions_std"] + norm["actions_mean"]
                    chunk_idx = 0

                    if t == 0:
                        print(f"  First action chunk (denorm): {action_chunk[0][:4]}... grip={action_chunk[0][7]:.2f}")

                # Execute current action from chunk
                action_t = action_chunk[chunk_idx]
                joints_gello = action_t[:7]
                gripper_val = action_t[7]
                send_action(action_pub, joints_gello, gripper_val)
                chunk_idx += 1

                # Maintain control frequency
                now = time.time()
                dt = now - last_step_time
                if dt < step_time:
                    time.sleep(step_time - dt)
                last_step_time = time.time()

                if (t + 1) % 50 == 0:
                    print(f"  Step {t + 1}/{args.max_timesteps}")

            # Hold position after episode
            frame = robot_sub.get()
            if frame is not None:
                hold_joints = np.array(frame["qpos"][:7])
                for _ in range(30):
                    cmd = {"right_joints": hold_joints.tolist(), "right_gripper": 1.0,
                           "timestamp": time.time()}
                    action_pub.send(cmd)
                    time.sleep(1.0 / 30)

            print(f"  Episode done ({args.max_timesteps} steps). Returning to pose {pose_sampler.index + 1}...")
            smooth_move_to(robot_sub, action_pub, pose_sampler.current())

    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        robot_sub.close()
        action_pub.close()
        cameras.close()


if __name__ == "__main__":
    main()
