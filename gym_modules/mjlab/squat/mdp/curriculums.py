"""Curriculum terms for the squat task."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["HeightStage", "height_min_stages"]


class HeightStage(TypedDict):
  step: int
  """env.common_step_counter threshold (= iterations x num_steps_per_env)."""
  min_height: float
  """Lowest commanded pelvis height [m] from this stage on."""


def height_min_stages(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stages: list[HeightStage],
) -> dict[str, torch.Tensor]:
  """Lower the minimum commanded height step by step (logged as Curriculum/<name>/min_height)."""
  del env_ids
  cfg = env.command_manager.get_term(command_name).cfg
  lo, hi = cfg.ranges.height
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      lo = stage["min_height"]
  cfg.ranges.height = (lo, hi)
  return {"min_height": torch.tensor(lo)}
