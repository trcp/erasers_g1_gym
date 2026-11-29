"""Pelvis-height command for squatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

__all__ = ["PelvisHeightCommand", "PelvisHeightCommandCfg"]


class PelvisHeightCommand(CommandTerm):
  """Samples a target pelvis height (world z) in ``ranges.height``.

  A fraction ``rel_standing_envs`` of the samples is set to ``standing_height`` so
  the policy also learns to stand up straight and stay there.

  If ``ranges.rate`` is set, the observed command moves toward the sampled target at a
  per-resample random speed [m/s] instead of jumping (same as the C++ deploy
  ``max_rate``). Episodes then start from ``standing_height``.
  """

  cfg: PelvisHeightCommandCfg

  def __init__(self, cfg: PelvisHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.height_command = torch.full(
      (self.num_envs, 1), cfg.standing_height, device=self.device
    )
    # Sampled goal; height_command (observed) follows it at self.rate when ramping.
    self.target = self.height_command.clone()
    self.rate = torch.zeros(self.num_envs, 1, device=self.device)
    self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.height_command

  def _update_metrics(self) -> None:
    max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    err = torch.abs(self.height_command[:, 0] - self.robot.data.root_link_pos_w[:, 2])
    self.metrics["error_height"] += err / max_command_step

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    if n == 0:
      return
    lo, hi = self.cfg.ranges.height
    h = torch.empty(n, device=self.device).uniform_(lo, hi)
    stand = torch.rand(n, device=self.device) < self.cfg.rel_standing_envs
    if self.cfg.rel_deep_envs > 0.0:
      # Oversample the deepest band so the (curriculum-lowered) bottom gets practice.
      deep = torch.rand(n, device=self.device) < self.cfg.rel_deep_envs
      h_deep = torch.empty(n, device=self.device).uniform_(lo, min(lo + self.cfg.deep_band, hi))
      h = torch.where(deep, h_deep, h)
    h = torch.where(stand, torch.full_like(h, self.cfg.standing_height), h)
    self.target[env_ids, 0] = h
    if self.cfg.ranges.rate is None:
      self.height_command[env_ids, 0] = h
    else:
      self.rate[env_ids, 0] = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.rate)
      if self.cfg.rel_instant > 0.0:
        # A fraction of the resamples jump at once (robustness to sudden commands).
        jump = torch.rand(n, device=self.device) < self.cfg.rel_instant
        self.height_command[env_ids[jump], 0] = h[jump]

  def reset(self, env_ids):
    # Robots are reset standing: start the ramp from the standing height.
    if self.cfg.ranges.rate is not None and isinstance(env_ids, torch.Tensor):
      self.height_command[env_ids, 0] = self.cfg.standing_height
    return super().reset(env_ids)

  def _update_command(self) -> None:
    if self.cfg.ranges.rate is None:
      return
    max_step = self.rate * self._env.step_dt
    self.height_command += torch.clamp(self.target - self.height_command, -max_step, max_step)


@dataclass(kw_only=True)
class PelvisHeightCommandCfg(CommandTermCfg):
  entity_name: str
  standing_height: float = 0.78
  """Pelvis height when standing with the default (slightly bent) knees [m]."""
  rel_standing_envs: float = 0.2
  """Probability that a resample commands ``standing_height``."""
  rel_deep_envs: float = 0.0
  """Probability that a resample is drawn from [min, min + deep_band] (0 = plain uniform)."""
  deep_band: float = 0.06
  """Width [m] of the deepest band used by ``rel_deep_envs``."""
  rel_instant: float = 0.0
  """With ``ranges.rate`` set: probability that a resample jumps instantly (no ramp)."""

  @dataclass
  class Ranges:
    height: tuple[float, float] = (0.55, 0.78)
    """Pelvis height range [m]. Lower the minimum once tracking is stable."""
    rate: tuple[float, float] | None = None
    """Command speed range [m/s]. None = jump instantly to the sampled height (v1)."""

  ranges: Ranges = field(default_factory=Ranges)

  def build(self, env: ManagerBasedRlEnv) -> PelvisHeightCommand:
    return PelvisHeightCommand(self, env)
