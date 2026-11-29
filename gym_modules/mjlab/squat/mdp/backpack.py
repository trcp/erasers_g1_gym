"""Backpack payload (the deploy PC carried on the back) and event-parameter curricula.

The real robot will carry the deploy PC in a case on its back. The case is held by a
bracket screwed to four points of the torso shell (two just below the back of the neck,
two left / right near the waist), so its mass is spread over the whole back.

Model: one rigid box welded to ``torso_link`` (no joint), behind the back. Its mass and
centre of mass are randomized per env by events (see env_cfgs_..._lean_v3.py); the
nominal values below only set the box size, the default position and the inertia.

torso_link frame: origin at the waist yaw joint, x forward, z up. Reference points of the
model: torso collision capsule radius 0.09 around x = 0.01 (back surface ~ x = -0.08),
shoulder joints z = 0.25, head centre z = 0.43.
All numbers are estimates until the real case is measured (mass incl. bracket, distance
of its centre from the back, height range).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import mujoco
import torch
from mjlab.envs.mdp.dr._core import _get_entity_indices
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from gym_modules.mjlab.robots.g1_23dof import get_spec as _g1_23dof_get_spec

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = [
  "BACKPACK_BODY",
  "BACKPACK_PARENT",
  "BACKPACK_POS",
  "BACKPACK_HALF_SIZE",
  "BACKPACK_NOMINAL_MASS",
  "add_backpack",
  "get_g1_23dof_spec_with_backpack",
  "backpack_mass_mix",
  "ScaleStage",
  "event_param_scale_stages",
]

BACKPACK_BODY = "backpack"
BACKPACK_PARENT = "torso_link"
# Box centre in the torso_link frame [m]: back surface (-0.08) - bracket (0.02) - half the
# case thickness (0.03); vertically between the waist mounts (~0.06) and the neck mounts
# (~0.36).
BACKPACK_POS = (-0.13, 0.0, 0.21)
# Half sizes [m]: 6 cm thick, 20 cm wide (inside the shoulders, y = +-0.10), 30 cm tall.
BACKPACK_HALF_SIZE = (0.03, 0.10, 0.15)
BACKPACK_NOMINAL_MASS = 2.5  # kg (randomized by the backpack_mass event)


def _box_inertia(m: float, hx: float, hy: float, hz: float) -> list[float]:
  """Principal inertia of a solid box with half sizes hx, hy, hz."""
  return [m / 3 * (hy * hy + hz * hz), m / 3 * (hx * hx + hz * hz), m / 3 * (hx * hx + hy * hy)]


def add_backpack(
  spec: mujoco.MjSpec,
  pos: tuple[float, float, float] = BACKPACK_POS,
  half_size: tuple[float, float, float] = BACKPACK_HALF_SIZE,
  mass: float = BACKPACK_NOMINAL_MASS,
) -> mujoco.MjSpec:
  """Weld a box body ``backpack`` to torso_link (no joint). Returns the same spec."""
  parent = spec.body(BACKPACK_PARENT)
  if parent is None:
    raise RuntimeError(f"[backpack] body {BACKPACK_PARENT} not found in the spec")
  body = parent.add_body(name=BACKPACK_BODY, pos=list(pos))
  body.mass = mass
  body.ipos = [0.0, 0.0, 0.0]
  body.inertia = _box_inertia(mass, *half_size)
  if hasattr(body, "explicitinertial"):
    body.explicitinertial = True
  hx, hy, hz = half_size
  # Visual only (no contacts). With contacts, ~15 % of the Arms-V4 arm poses hit the case
  # (overhead with the arm near the midline and a straight elbow, or swung back with the
  # arm close to the body); the externally driven arms would then press on the case with
  # a force the real arm controller must never produce. The arm commands on the robot
  # have to avoid those poses instead. The name must NOT match ".*_collision" (the robot's
  # CollisionCfg would turn contacts back on).
  # Density chosen so that the geom gives the same mass / inertia if the compiler ever
  # derives the inertial from the geom.
  body.add_geom(
    name=f"{BACKPACK_BODY}_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=[hx, hy, hz],
    density=mass / (8 * hx * hy * hz),
    contype=0,
    conaffinity=0,
    group=2,
    rgba=[0.2, 0.3, 0.8, 0.7],
  )
  print(
    f"[backpack] '{BACKPACK_BODY}' welded to {BACKPACK_PARENT} at {pos}, "
    f"box {2 * hx:.2f} x {2 * hy:.2f} x {2 * hz:.2f} m, nominal {mass} kg "
    "(mass / CoM randomized by events)"
  )
  return spec


def get_g1_23dof_spec_with_backpack() -> mujoco.MjSpec:
  """spec_fn for the robot EntityCfg: the G1 23DoF model + backpack.

  Module-level (not a closure) so that the env cfg stays picklable for distributed runs.
  """
  return add_backpack(_g1_23dof_get_spec())


##
# Event: backpack mass incl. "no PC" (Lean-V4).
##

# Mass used for "no PC". Practically zero; kept > 0 so that the body stays a regular
# (if negligible) mass in every solver path.
BACKPACK_EMPTY_MASS = 1e-4


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def backpack_mass_mix(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float],
  zero_prob: float,
  asset_cfg: SceneEntityCfg,
) -> None:
  """Per env: with probability ``zero_prob`` no payload (mass ~0), else uniform in
  ``mass_range`` [kg]. The inertia is scaled with the mass (same box, uniform density),
  unlike dr.body_mass which leaves the inertia at its nominal value.
  """
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  idx = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
  def_mass = env.sim.get_default_field("body_mass")[idx]  # (n_bodies,)
  def_inertia = env.sim.get_default_field("body_inertia")[idx]  # (n_bodies, 3)
  shape = (len(env_ids), len(idx))
  lo, hi = mass_range
  m = torch.rand(shape, device=env.device) * (hi - lo) + lo
  empty = torch.rand(shape, device=env.device) < zero_prob
  m = torch.where(empty, torch.full_like(m, BACKPACK_EMPTY_MASS), m)
  ratio = m / def_mass.unsqueeze(0)
  env_grid, ent_grid = torch.meshgrid(env_ids, idx, indexing="ij")
  env.sim.model.body_mass[env_grid, ent_grid] = m
  env.sim.model.body_inertia[env_grid, ent_grid] = def_inertia.unsqueeze(0) * ratio.unsqueeze(-1)


##
# Curriculum: scale an event parameter in stages.
##


class ScaleStage(TypedDict):
  step: int
  """env.common_step_counter threshold (= iterations x num_steps_per_env)."""
  scale: float
  """Multiplier applied to ``base`` from this stage on."""


def _scaled(v: Any, s: float) -> Any:
  if isinstance(v, dict):
    return {k: _scaled(x, s) for k, x in v.items()}
  if isinstance(v, (tuple, list)):
    return tuple(float(x) * s for x in v)
  return float(v) * s


def event_param_scale_stages(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  param: str,
  base: Any,
  stages: list[ScaleStage],
) -> dict[str, torch.Tensor]:
  """Set ``events[event_name].params[param] = base * scale`` (logged as .../scale).

  Works for function and class event terms: the event manager passes the params dict on
  every call, so the new value is used from the next trigger on.
  """
  del env_ids
  s = stages[0]["scale"]
  for st in stages:
    if env.common_step_counter >= st["step"]:
      s = st["scale"]
  env.event_manager.get_term_cfg(event_name).params[param] = _scaled(base, s)
  return {"scale": torch.tensor(float(s))}
