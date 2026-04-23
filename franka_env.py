"""
Gymnasium environment for Franka FR3 right arm block pickup with human-in-the-loop reward.

Wraps ZMQ robot state/action interface and dual cameras (ZED + RealSense wrist)
into a single-step gym env compatible with DSRL's ActionChunkWrapper and
VisionDiffusionPolicyEnvWrapper.
"""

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
import zmq
import gymnasium
from gymnasium import spaces

# ── Constants ─────────────────────────────────────────────────────────────────

GELLO_TO_ARM = [5, 4, 0, 1, 2, 6, 3]
IMG_SIZE = 96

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


# ── ZMQ infrastructure (same as eval_dp_franka_right.py) ─────────────────────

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


# ── Initial pose sampler ──────────────────────────────────────────────────────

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


# ── Gym environment ──────────────────────────────────────────────────────────

class FrankaBlockPickupEnv(gymnasium.Env):
    """
    Single-step gym env for Franka FR3 right arm block pickup.

    Observation space: Box(obs_dim,) — normalized state (7 joints + 1 gripper).
    Action space: Box(action_dim,) — normalized action (7 joints + 1 gripper).

    Images are NOT in the observation space.  The DiffusionPolicy wrapper
    accesses them via ``get_images()`` / ``get_state()``.

    Human reward: at episode end, blocks and asks for keyboard input
    ('1' = success → reward 0, '0' = failure → reward -1).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        robot_host="10.137.70.19",
        robot_port=5555,
        action_port=5556,
        camera_scripts_dir="~/dean/rho_infra/scripts/franka_duo",
        normalization_path="normalization.npz",
        control_hz=30,
        max_episode_steps=200,
        initial_pose_idx=8,
    ):
        super().__init__()

        self._obs_dim = 8
        self._action_dim = 8
        self._control_hz = control_hz
        self._max_steps = max_episode_steps
        self._step_count = 0

        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(self._obs_dim, dtype=np.float32),
            high=np.inf * np.ones(self._obs_dim, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-np.ones(self._action_dim, dtype=np.float32),
            high=np.ones(self._action_dim, dtype=np.float32),
            dtype=np.float32,
        )

        # Load normalization
        norm = np.load(normalization_path)
        self._states_mean = norm["states_mean"].astype(np.float32)
        self._states_std = norm["states_std"].astype(np.float32)
        self._actions_mean = norm["actions_mean"].astype(np.float32)
        self._actions_std = norm["actions_std"].astype(np.float32)

        # ZMQ
        print("FrankaBlockPickupEnv: connecting to robot...")
        self._robot_sub = RobotStateSubscriber(robot_host, robot_port)
        self._action_pub = ActionPublisher(action_port)
        state = self._robot_sub.wait()
        print(f"  Robot state: {'connected' if state else 'TIMEOUT'}")

        # Cameras
        print("FrankaBlockPickupEnv: initializing cameras...")
        self._cameras = CameraCapture(camera_scripts_dir)

        # Pose sampler
        self._pose_sampler = InitialPoseSampler(seed=42)
        self._pose_sampler._idx = initial_pose_idx

        # Terminal settings for keyboard input
        self._old_settings = termios.tcgetattr(sys.stdin)
        self._episode_count = 0

    # ── helpers ───────────────────────────────────────────────────────────

    def _get_raw_state(self):
        """Return (8,) float32 array: [qpos(7), gripper(1)] in ARM topic order."""
        frame = self._robot_sub.get()
        if frame is None:
            return np.zeros(self._obs_dim, dtype=np.float32)
        qpos = np.array(frame["qpos"][:7], dtype=np.float32)
        g = frame.get("gripper", [0.0])
        gripper = float(g[0]) if isinstance(g, (list, np.ndarray)) else float(g)
        return np.concatenate([qpos, [gripper]]).astype(np.float32)

    def _normalize_state(self, raw):
        return ((raw - self._states_mean) / self._states_std).astype(np.float32)

    def _denormalize_action(self, norm_action):
        return (norm_action * self._actions_std + self._actions_mean).astype(np.float32)

    def _send_action(self, raw_action):
        """Send denormalized action to robot. raw_action is (8,): [joints(7), gripper]."""
        joints_gello = raw_action[:7]
        gripper_val = raw_action[7]
        # Reorder from GELLO order to ARM topic order for bridge
        joints_arm = np.zeros(7)
        for gi in range(7):
            joints_arm[GELLO_TO_ARM[gi]] = joints_gello[gi]
        grip = 1.0 if gripper_val > 0.5 else 0.0
        cmd = {"right_joints": joints_arm.tolist(), "right_gripper": grip}
        self._action_pub.send(cmd)

    def smooth_move_to(self, target_joints, target_grip=1.0, duration=3.0, hz=30.0):
        """Cosine-interpolate to target pose (ARM topic order)."""
        frame = self._robot_sub.get()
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
            cmd = {
                "right_joints": joints.tolist(),
                "right_gripper": float(grip),
                "timestamp": time.time(),
            }
            self._action_pub.send(cmd)
            time.sleep(dt)
        print("  Reached target pose")

    def _query_human_reward(self):
        """Block until human presses '1' (success) or '0' (failure)."""
        old = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            print("\n  >>> EPISODE DONE — Rate outcome: '1'=success(0), '0'=failure(-1)")
            while True:
                if select.select([sys.stdin], [], [], 0.1) == ([sys.stdin], [], []):
                    ch = sys.stdin.read(1)
                    if ch == '1':
                        print("  Human label: SUCCESS (reward=0)")
                        return 0.0
                    elif ch == '0':
                        print("  Human label: FAILURE (reward=-1)")
                        return -1.0
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)

    # ── gym API ──────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        self._episode_count += 1

        # Move to initial pose
        pose = self._pose_sampler.current()
        print(f"\n=== DSRL Episode {self._episode_count} ===")
        print(f"  Pose {self._pose_sampler.index + 1}/{self._pose_sampler.total}")
        print(f"  Moving to initial pose...")
        self.smooth_move_to(pose)

        # Keyboard loop: 'b' start, 'a'/'z' cycle, 'p' select pose, 'q' quit
        old = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            print("  'b'=start | 'a'/'z'=cycle poses | 'p'=select pose# | 'q'=quit")
            while True:
                if select.select([sys.stdin], [], [], 0.05) == ([sys.stdin], [], []):
                    ch = sys.stdin.read(1)
                    if ch == 'b':
                        print("  >> STARTING EPISODE")
                        break
                    elif ch == 'a':
                        p = self._pose_sampler.next()
                        print(f"  Moving to pose {self._pose_sampler.index + 1}...")
                        self.smooth_move_to(p)
                    elif ch == 'z':
                        p = self._pose_sampler.prev()
                        print(f"  Moving to pose {self._pose_sampler.index + 1}...")
                        self.smooth_move_to(p)
                    elif ch == 'p':
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
                        try:
                            num_str = input(f"  Enter pose # (1-{self._pose_sampler.total}): ")
                            num = int(num_str)
                            if 1 <= num <= self._pose_sampler.total:
                                self._pose_sampler._idx = num - 1
                                p = self._pose_sampler.current()
                                print(f"  Moving to pose {num}...")
                                tty.setcbreak(sys.stdin.fileno())
                                self.smooth_move_to(p)
                            else:
                                print(f"  Invalid: must be 1-{self._pose_sampler.total}")
                                tty.setcbreak(sys.stdin.fileno())
                        except ValueError:
                            print("  Invalid number")
                            tty.setcbreak(sys.stdin.fileno())
                    elif ch == 'q':
                        print("  Quitting")
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
                        raise SystemExit(0)
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)

        obs = self._normalize_state(self._get_raw_state())
        return obs, {}

    def step(self, action):
        # Denormalize and send
        raw_action = self._denormalize_action(action)
        self._send_action(raw_action)
        time.sleep(1.0 / self._control_hz)

        # Get new observation
        raw_state = self._get_raw_state()
        obs = self._normalize_state(raw_state)

        self._step_count += 1
        done = self._step_count >= self._max_steps

        reward = 0.0
        if done:
            reward = self._query_human_reward()

        info = {}
        if done:
            info["terminal_observation"] = obs

        return obs, reward, done, False, info

    # ── image / state access for DP wrapper ──────────────────────────────

    def get_images(self):
        """Return (6, 96, 96) uint8: [wrist(3), zed(3)] channels stacked."""
        frames = self._cameras.get_frames()
        wrist = frames.get("rs_wrist_right", np.zeros((480, 640, 3), dtype=np.uint8))
        zed = frames.get("zed", np.zeros((720, 1280, 3), dtype=np.uint8))
        wrist_r = cv2.resize(wrist, (IMG_SIZE, IMG_SIZE))
        zed_r = cv2.resize(zed, (IMG_SIZE, IMG_SIZE))
        stacked = np.concatenate([wrist_r, zed_r], axis=2)  # (96, 96, 6)
        return stacked.transpose(2, 0, 1).astype(np.uint8)  # (6, 96, 96)

    def get_state(self):
        """Return raw (unnormalized) state (8,) float32."""
        return self._get_raw_state()

    def render(self):
        pass

    def close(self):
        self._robot_sub.close()
        self._action_pub.close()
        self._cameras.close()
