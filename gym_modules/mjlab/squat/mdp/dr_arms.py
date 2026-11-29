"""Arm-only wrappers around mjlab's actuator domain randomization.

mjlab's dr.actuator functions index ``asset.actuators`` (one entry per actuator *group*,
i.e. per actuator cfg: arms, hip pitch/yaw, hip roll/knee, ankles) with
``asset_cfg.actuator_ids``. Resolving a SceneEntityCfg with ``actuator_names`` gives
per-joint indices instead, which do not match. These wrappers find the group(s) that
drive the arm joints and pass their group indices.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.dr.actuator import pd_gains
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["arm_pd_gains", "actuator_group_indices"]

_ARM_KEYWORDS = ("shoulder", "elbow", "wrist")
_GROUP_CACHE: dict[tuple, list[int]] = {}


def _group_exprs(a) -> tuple[str, ...]:
  """Joint name expressions / names driven by one actuator group (delayed or not)."""
  for obj in (a, getattr(a, "base_actuator", None)):
    if obj is None:
      continue
    for attr in ("target_names", "joint_names", "target_names_expr"):
      v = getattr(obj, attr, None)
      if v:
        return tuple(v)
    cfg = getattr(obj, "cfg", None)
    for c in (cfg, getattr(cfg, "base_cfg", None)):
      v = getattr(c, "target_names_expr", None) if c is not None else None
      if v:
        return tuple(v)
  return ()


def actuator_group_indices(asset, keywords=_ARM_KEYWORDS) -> list[int]:
  """Indices into ``asset.actuators`` of the groups that drive joints matching keywords."""
  key = (id(asset), tuple(keywords))
  if key not in _GROUP_CACHE:
    idx = []
    for i, a in enumerate(asset.actuators):
      exprs = _group_exprs(a)
      if exprs and all(any(k in e for k in keywords) for e in exprs):
        idx.append(i)
    if not idx:
      info = [(i, type(a).__name__, _group_exprs(a)) for i, a in enumerate(asset.actuators)]
      raise RuntimeError(f"no actuator group matches {keywords}; groups: {info}")
    print(f"[dr_arms] actuator groups for {keywords}: {idx} "
          f"{[(type(asset.actuators[i]).__name__, _group_exprs(asset.actuators[i])) for i in idx]}")
    _GROUP_CACHE[key] = idx
  return _GROUP_CACHE[key]


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def arm_pd_gains(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float],
  kd_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  keywords: tuple[str, ...] = _ARM_KEYWORDS,
  distribution: str = "uniform",
  operation: str = "scale",
) -> None:
  """mjlab ``pd_gains`` restricted to the actuator groups of the arm joints."""
  asset = env.scene[asset_cfg.name]
  cfg = dataclasses.replace(asset_cfg)
  cfg.actuator_ids = actuator_group_indices(asset, keywords)
  pd_gains(env, env_ids, kp_range, kd_range, asset_cfg=cfg,
           distribution=distribution, operation=operation)
