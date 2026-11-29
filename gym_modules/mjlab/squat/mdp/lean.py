"""Torso forward-lean command for the squat task (Lean-V1).

The squat command becomes 2-D: [pelvis height (m), torso forward lean (rad)].
- Height: exactly the PelvisHeightCommand behaviour (ranges, standing / deep oversampling,
  ramp, instant jumps).
- Lean: resampled together with the height. A fraction ``rel_upright_envs`` commands 0
  (upright, = the previous policies); the rest is uniform in ``ranges.lean``. The observed
  lean ramps toward its target at a per-resample random speed (``ranges.lean_rate``).
  Episodes start upright (lean 0).
- Bending forward about the hip axis lowers the pelvis origin (it sits ~10 cm above the
  hip pitch axis), so the commanded height is capped at
  ``standing_height - height_drop_per_rad * lean`` (target and observed command).

Lean definition (same as eval_squat.py "前傾"): torso_link pitch, + = forward.
With the torso projected gravity g_b = R^T (0, 0, -1): forward lean th -> g_b = (sin th, 0, -cos th).
The rewards compare g_b[x] with sin(lean_cmd) and penalize g_b[y] (roll), so with lean_cmd = 0
they are exactly body_upright_exp / body_orientation_l2 of torso_link.

Observations: ``command_slice`` lets the actor/critic keep the height at the old index and
append the lean at the end (see env_cfgs_upright_deep_robust_lean_v1.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .height_command import PelvisHeightCommand, PelvisHeightCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = [
  "PelvisHeightLeanCommand",
  "PelvisHeightLeanCommandCfg",
  "LeanStage",
  "lean_max_stages",
  "command_slice",
  "torso_lean_exp",
  "torso_lean_l2",
  "torso_lean_angle",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# --------------------------------------------------------------------------- command


class PelvisHeightLeanCommand(PelvisHeightCommand):
  cfg: PelvisHeightLeanCommandCfg

  def __init__(self, cfg: PelvisHeightLeanCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.lean_command = torch.zeros(self.num_envs, 1, device=self.device)
    self.lean_target = torch.zeros(self.num_envs, 1, device=self.device)
    self.lean_rate = torch.zeros(self.num_envs, 1, device=self.device)
    self.metrics["error_lean"] = torch.zeros(self.num_envs, device=self.device)
    self._torso_id: int | None = None

  @property
  def command(self) -> torch.Tensor:
    return torch.cat((self.height_command, self.lean_command), dim=1)

  def height_cap(self, lean: torch.Tensor) -> torch.Tensor:
    return self.cfg.standing_height - self.cfg.height_drop_per_rad * lean

  def _update_metrics(self) -> None:
    super()._update_metrics()
    if self._torso_id is None:
      self._torso_id = self.robot.find_bodies((self.cfg.torso_body,))[0][0]
    q = self.robot.data.body_link_quat_w[:, self._torso_id, :]
    lean = _lean_from_quat(q, self.robot.data.gravity_vec_w)
    max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    self.metrics["error_lean"] += torch.abs(self.lean_command[:, 0] - lean) / max_command_step

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    n = len(env_ids)
    if n == 0:
      return
    lo, hi = self.cfg.ranges.lean
    lean = torch.empty(n, device=self.device).uniform_(lo, hi)
    upright = torch.rand(n, device=self.device) < self.cfg.rel_upright_envs
    lean = torch.where(upright, torch.zeros_like(lean), lean)
    self.lean_target[env_ids, 0] = lean
    self.lean_rate[env_ids, 0] = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.lean_rate)
    # Height goal must be reachable with the new lean goal.
    cap = self.height_cap(lean)
    self.target[env_ids, 0] = torch.minimum(self.target[env_ids, 0], cap)
    self.height_command[env_ids, 0] = torch.minimum(
      self.height_command[env_ids, 0], self.height_cap(self.lean_command[env_ids, 0])
    )

  def reset(self, env_ids):
    # Robots are reset standing upright: lean starts at 0 (set before the resample).
    if env_ids is None:
      self.lean_command[:] = 0.0
    elif isinstance(env_ids, torch.Tensor):
      self.lean_command[env_ids, 0] = 0.0
    return super().reset(env_ids)

  def _update_command(self) -> None:
    super()._update_command()
    max_step = self.lean_rate * self._env.step_dt
    self.lean_command += torch.clamp(self.lean_target - self.lean_command, -max_step, max_step)
    self.height_command[:] = torch.minimum(self.height_command, self.height_cap(self.lean_command))


@dataclass(kw_only=True)
class PelvisHeightLeanCommandCfg(PelvisHeightCommandCfg):
  rel_upright_envs: float = 0.3
  """Probability that a resample commands lean 0 (upright)."""
  height_drop_per_rad: float = 0.05
  """Max commanded height = standing_height - this * lean [m/rad] (30 deg -> -2.6 cm). Estimate."""
  torso_body: str = "torso_link"

  @dataclass
  class Ranges(PelvisHeightCommandCfg.Ranges):
    lean: tuple[float, float] = (0.0, 0.5236)
    """Forward lean range [rad] (raised by the lean_max_stages curriculum)."""
    lean_rate: tuple[float, float] = (0.17, 0.7)
    """Lean command speed [rad/s] (10-40 deg/s)."""

  ranges: Ranges = field(default_factory=Ranges)

  def build(self, env: ManagerBasedRlEnv) -> PelvisHeightLeanCommand:
    return PelvisHeightLeanCommand(self, env)


# --------------------------------------------------------------------------- curriculum


class LeanStage(TypedDict):
  step: int
  """env.common_step_counter threshold (= iterations x num_steps_per_env)."""
  max_lean: float
  """Largest commanded lean [rad] from this stage on."""


def lean_max_stages(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stages: list[LeanStage],
) -> dict[str, torch.Tensor]:
  """Raise the maximum commanded lean step by step (Curriculum/<name>/max_lean)."""
  del env_ids
  cfg = env.command_manager.get_term(command_name).cfg
  lo, hi = cfg.ranges.lean
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      hi = stage["max_lean"]
  cfg.ranges.lean = (lo, hi)
  return {"max_lean": torch.tensor(hi)}


# --------------------------------------------------------------------------- observations


def command_slice(
  env: ManagerBasedRlEnv, command_name: str, start: int, end: int
) -> torch.Tensor:
  """Columns [start:end] of a command (height = 0:1, lean = 1:2)."""
  return env.command_manager.get_command(command_name)[:, start:end]


# --------------------------------------------------------------------------- rewards


def _lean_from_quat(quat_w: torch.Tensor, gravity_w: torch.Tensor) -> torch.Tensor:
  g_b = quat_apply_inverse(quat_w, gravity_w)
  return torch.atan2(g_b[:, 0], -g_b[:, 2])


def _torso_gravity(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].reshape(-1, 4)
  return quat_apply_inverse(quat, asset.data.gravity_vec_w)


def _lean_err_sq(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  g_b = _torso_gravity(env, asset_cfg)
  lean_cmd = env.command_manager.get_command(command_name)[:, 1]
  return torch.square(g_b[:, 0] - torch.sin(lean_cmd)) + torch.square(g_b[:, 1])


def torso_lean_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """exp(-((g_x - sin lean_cmd)^2 + g_y^2) / std^2). lean_cmd = 0 -> body_upright_exp."""
  return torch.exp(-_lean_err_sq(env, command_name, asset_cfg) / std**2)


def torso_lean_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """(g_x - sin lean_cmd)^2 + g_y^2. lean_cmd = 0 -> body_orientation_l2 of the same body."""
  return _lean_err_sq(env, command_name, asset_cfg)


def torso_lean_angle(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Measured torso forward lean [rad], shape (N, 1) (for logging / critic use)."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].reshape(-1, 4)
  return _lean_from_quat(quat, asset.data.gravity_vec_w).unsqueeze(1)
