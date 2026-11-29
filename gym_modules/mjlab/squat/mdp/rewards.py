"""Rewards for the squat task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = [
  "track_pelvis_height",
  "base_lin_vel_xy_exp",
  "base_yaw_rate_exp",
  "joint_deviation_l2",
  "leg_symmetry_l2",
  "feet_air",
  "feet_slip_always",
  "body_upright_exp",
  "feet_flat_l2",
]


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_pelvis_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """exp(-(z_pelvis - z_cmd)^2 / std^2)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 0]
  err = torch.square(asset.data.root_link_pos_w[:, 2] - cmd)
  return torch.exp(-err / std**2)


def base_lin_vel_xy_exp(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Reward staying in place (zero horizontal base velocity)."""
  asset: Entity = env.scene[asset_cfg.name]
  v = asset.data.root_link_lin_vel_b[:, :2]
  return torch.exp(-torch.sum(torch.square(v), dim=1) / std**2)


def base_yaw_rate_exp(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Reward not turning (zero yaw rate)."""
  asset: Entity = env.scene[asset_cfg.name]
  w = asset.data.root_link_ang_vel_b[:, 2]
  return torch.exp(-torch.square(w) / std**2)


def joint_deviation_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared deviation of the selected joints from their default angles."""
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  d = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  return torch.sum(torch.square(d), dim=1)


_PAIR_CACHE: dict[tuple, tuple[list[int], list[int]]] = {}


def leg_symmetry_l2(
  env: ManagerBasedRlEnv,
  joint_pairs: tuple[tuple[str, str], ...],
  asset_name: str = "robot",
) -> torch.Tensor:
  """Penalize left/right differences, e.g. (left_knee_joint, right_knee_joint)."""
  asset: Entity = env.scene[asset_name]
  key = (id(asset), joint_pairs)
  if key not in _PAIR_CACHE:
    names = list(asset.joint_names)
    _PAIR_CACHE[key] = (
      [names.index(a) for a, _ in joint_pairs],
      [names.index(b) for _, b in joint_pairs],
    )
  left, right = _PAIR_CACHE[key]
  q = asset.data.joint_pos
  return torch.sum(torch.square(q[:, left] - q[:, right]), dim=1)


def feet_air(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of feet NOT touching the ground (keep both feet planted)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return torch.sum((sensor.data.found <= 0).float(), dim=1)


def feet_slip_always(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared horizontal foot velocity while in contact (no command gating)."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()
  vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  return torch.sum(torch.sum(torch.square(vel_xy), dim=-1) * in_contact, dim=1)


def _body_tilt_sq(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """sin^2(tilt) of each selected body: |projected gravity xy|^2. Shape (N, n_bodies)."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # (N, B, 4)
  g = asset.data.gravity_vec_w  # (N, 3)
  g = g.unsqueeze(1).expand(-1, quat.shape[1], -1)
  g_b = quat_apply_inverse(quat.reshape(-1, 4), g.reshape(-1, 3)).reshape(quat.shape[0], -1, 3)
  return torch.sum(torch.square(g_b[..., :2]), dim=-1)


def body_upright_exp(
  env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """exp(-sin^2(tilt) / std^2) of one body (e.g. torso_link). std in rad (small-angle)."""
  return torch.exp(-_body_tilt_sq(env, asset_cfg)[:, 0] / std**2)


def feet_flat_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Sum over feet of sin^2(tilt) of the foot bodies (heel / toe / edge lift)."""
  return torch.sum(_body_tilt_sq(env, asset_cfg), dim=1)
