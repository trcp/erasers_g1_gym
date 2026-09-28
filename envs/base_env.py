"""
Base Vectorized Environment for Genesis RL with rsl_rl.
Provides Scene lifecycle and vectorized GPU tensor operations.
"""

from abc import abstractmethod
from pathlib import Path
from typing import Any

import genesis as gs
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotate a vector from world frame to body local frame using quaternion (w, x, y, z).
    R(q)^T * v
    """
    w = q[:, 0:1]
    xyz = q[:, 1:4]
    a = v * (2.0 * w**2 - 1.0)
    b = torch.cross(xyz, v, dim=-1) * (2.0 * w)
    c = xyz * (2.0 * torch.sum(xyz * v, dim=-1, keepdim=True))
    return a - b + c


def get_gravity_orientation(q: torch.Tensor) -> torch.Tensor:
    """
    Project world gravity vector [0, 0, -1] onto the robot local base frame.
    Quaternion format: (w, x, y, z)
    """
    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x**2 + y**2))
    return torch.stack([gx, gy, gz], dim=-1)


def quat_to_rpy(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion (w, x, y, z) to roll, pitch, yaw [rad].
    """
    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    r32 = 2.0 * (y * z + w * x)
    r33 = 1.0 - 2.0 * (x**2 + y**2)
    r31 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (y**2 + z**2)
    roll = torch.atan2(r32, r33)
    pitch = torch.asin(-torch.clamp(r31, -0.999999, 0.999999))
    yaw = torch.atan2(r21, r11)
    return torch.stack([roll, pitch, yaw], dim=-1)


class BaseEnv(VecEnv):
    """
    Abstract base vectorized environment using Genesis World and PyTorch tensors.
    """

    def __init__(
        self,
        env_cfg: dict[str, Any],
        robot_cfg: dict[str, Any],
        device: str = "cuda:0",
        show_viewer: bool = False,
    ):
        self.env_cfg = env_cfg
        self.robot_cfg = robot_cfg
        self.device = torch.device(device)
        self.show_viewer = show_viewer

        self.num_envs = int(env_cfg.get("num_envs", 2048))
        self.sim_dt = float(env_cfg.get("sim_dt", 0.005))
        self.decimation = int(env_cfg.get("decimation", 4))
        self.dt = self.sim_dt * self.decimation

        self.max_episode_length = int(env_cfg.get("episode_length_s", 20.0) / self.dt)
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Environment configuration object for rsl_rl logger
        self.cfg = {**env_cfg, **robot_cfg}

        # Initialize Genesis if not initialized (default logging level: warning)
        if not getattr(gs, "_initialized", False):
            backend = gs.gpu if "cuda" in str(self.device) else gs.cpu
            genesis_logging_level = str(env_cfg.get("genesis_logging_level", "warning"))
            gs.init(backend=backend, logging_level=genesis_logging_level)


        # Allocate common buffers
        self.obs_buf: dict[str, torch.Tensor] = {}
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.timeout_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.extras: dict[str, Any] = {}

        # Video recording state
        self.record_video = bool(env_cfg.get("record", False))
        self.camera: Any | None = None
        self._is_recording = False

    def start_recording(self, filename: str | Path, fps: int | None = None) -> None:
        """Start recording camera view to video file."""
        if self.camera is None:
            raise RuntimeError(
                "Camera is not initialized. Ensure 'record=True' is configured for the environment."
            )
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if fps is None:
            fps = round(1.0 / self.dt)
        self.camera.start_recording(save_to_filename=str(filepath), fps=fps)

        self._is_recording = True

    def stop_recording(self) -> None:
        """Stop camera recording and finalize video file."""
        if self.camera is not None and self._is_recording:
            self.camera.stop_recording()
            self._is_recording = False

    def is_recording(self) -> bool:
        """Return whether camera recording is active."""
        return self._is_recording

    @abstractmethod
    def build_scene(self) -> None:
        """Construct Genesis Scene and entities."""
        raise NotImplementedError

    @abstractmethod
    def get_observations(self) -> TensorDict:
        """Return the observation dictionary."""
        raise NotImplementedError

    @abstractmethod
    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance the environment by decimation physics steps."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> dict[str, torch.Tensor]:
        """Reset all environments."""
        raise NotImplementedError

