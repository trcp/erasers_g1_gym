"""Whole-body centre-of-mass terms (used when the arms move)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["com_lateral_excess", "robot_com_w"]

_MASS_CACHE: dict[int, torch.Tensor] = {}


def _find_body_mass(asset: Entity, n_bodies: int) -> torch.Tensor:
  """Body masses of the entity, shape (B,) or (N, B). Tries the known mjlab layouts."""
  d = asset.data
  candidates = {
    "data.body_mass": lambda: d.body_mass,
    "data.model.body_mass[..., data.indexing.body_ids]": lambda: d.model.body_mass[
      ..., d.indexing.body_ids
    ],
    "data.model.body_mass[..., asset.indexing.body_ids]": lambda: d.model.body_mass[
      ..., asset.indexing.body_ids
    ],
  }
  errors = []
  for name, get in candidates.items():
    try:
      m = torch.as_tensor(get())
    except Exception as e:  # noqa: BLE001
      errors.append(f"{name}: {type(e).__name__}: {e}")
      continue
    if m.shape[-1] == n_bodies:
      total = float(m.reshape(-1, n_bodies)[0].sum())
      print(f"[com] body mass from {name}: {n_bodies} bodies, total {total:.2f} kg")
      return m.float()
    errors.append(f"{name}: shape {tuple(m.shape)} != (..., {n_bodies})")
  raise RuntimeError(
    "Could not find body masses for the CoM term. Tried:\n  " + "\n  ".join(errors)
  )


def robot_com_w(asset: Entity) -> torch.Tensor:
  """Whole-body CoM in world frame, (N, 3)."""
  pos = asset.data.body_com_pos_w  # (N, B, 3)
  key = id(asset)
  if key not in _MASS_CACHE:
    _MASS_CACHE[key] = _find_body_mass(asset, pos.shape[1]).to(pos.device)
  m = _MASS_CACHE[key]
  if m.ndim == 1:
    m = m.unsqueeze(0)
  return torch.sum(pos * m.unsqueeze(-1), dim=1) / torch.sum(m, dim=1, keepdim=True)


def com_lateral_excess(
  env: ManagerBasedRlEnv,
  deadband: float,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
) -> torch.Tensor:
  """max(0, |lateral CoM offset from the feet midpoint| - deadband) [m].

  Lateral = along the line between the two foot sites, so no heading is needed.
  Only the lateral direction is used: the stance is symmetric, so the CoM should stay
  centred left-right whatever the arms do. Fore-aft balance (heel / toe) is already
  shaped by the upright / feet-flat / termination terms of the deep stage.
  """
  asset: Entity = env.scene[asset_cfg.name]
  com = robot_com_w(asset)[:, :2]
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # (N, 2, 2)
  mid = feet.mean(dim=1)
  axis = feet[:, 0] - feet[:, 1]
  axis = axis / (torch.linalg.norm(axis, dim=-1, keepdim=True) + 1e-6)
  lateral = torch.sum((com - mid) * axis, dim=-1)
  return torch.clamp(torch.abs(lateral) - deadband, min=0.0)
