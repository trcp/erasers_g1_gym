"""Unitree G1-23DOF deep squat with a commanded torso forward lean, Lean-V1.

Goal: keep everything the Arms-V4 policy (model_8800) does at lean 0 (upright squat
0.50-0.78 m while the arms move), and add a commanded forward lean 0-30 deg, so that the
same policy can serve washing machines of different heights / openings.

Starts from model_8800 with ONE extra input (the lean command) whose first-layer weights
are zero (tasks/mjlab_adapt_lean_input.py): at lean 0 the new network is identical to 8800.

Changes vs Arms-V4 (final arm envelope, = Arms-V5-Base, no arm DR):
- Command "squat" = [height, lean] (PelvisHeightLeanCommand). Height: unchanged ranges.
  Lean: 30 % upright, else uniform in [0, max]; ramps at 10-40 deg/s; resampled with
  the height. Commanded height is capped at 0.78 - 0.05 * lean (bending lowers the pelvis).
- Observations: actor 66 -> 67, critic 78 -> 79. The height stays at index 6, the lean
  command is APPENDED (actor index 66, critic index 78).
- Rewards: torso_upright / body_orientation_l2 now measure the torso against the
  commanded lean (pitch) and keep penalizing roll. Same weights / std. At lean 0 they are
  the old terms exactly. Everything else unchanged.
- Curriculum (iterations from the start of this run): max lean 10 deg -> 20 (300) -> 30 (700).
- Play / eval: max lean 30 deg.

apply_lean() also builds the arms-fixed eval task (Robust env + lean).
"""

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg
from .env_cfgs_upright_deep_robust_arms_v5 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg,
)

LEAN_MAX_DEG = 30.0
LEAN_STAGES_DEG = ((0, 10.0), (300, 20.0), (700, LEAN_MAX_DEG))
LEAN_REL_UPRIGHT = 0.3
LEAN_RATE = (0.17, 0.7)  # rad/s (10-40 deg/s)
LEAN_HEIGHT_DROP_PER_RAD = 0.05  # m/rad: 30 deg -> max height 0.754 m


def apply_lean(
  cfg: ManagerBasedRlEnvCfg,
  play: bool,
  lean_max_deg: float = LEAN_MAX_DEG,
  stages_deg: tuple[tuple[int, float], ...] = LEAN_STAGES_DEG,
  height_drop_per_rad: float = LEAN_HEIGHT_DROP_PER_RAD,
) -> ManagerBasedRlEnvCfg:
  """Turn a squat env cfg into its lean version (command, observations, rewards, curriculum).

  Defaults = Lean-V1. Lean-V2 (env_cfgs_upright_deep_robust_lean_v2.py) passes its own
  max lean / stages / height cap.
  """
  ##
  # Command: same height settings, plus lean.
  ##
  old = cfg.commands["squat"]
  kw = {
    f.name: getattr(old, f.name)
    for f in dataclasses.fields(old)
    if f.init and f.name != "ranges"
  }
  lean_max = math.radians(lean_max_deg if play else stages_deg[0][1])
  cfg.commands["squat"] = mdp.PelvisHeightLeanCommandCfg(
    **kw,
    rel_upright_envs=LEAN_REL_UPRIGHT,
    height_drop_per_rad=height_drop_per_rad,
    ranges=mdp.PelvisHeightLeanCommandCfg.Ranges(
      height=old.ranges.height,
      rate=old.ranges.rate,
      lean=(0.0, lean_max),
      lean_rate=LEAN_RATE,
    ),
  )

  ##
  # Observations: height keeps its index, lean appended at the end of both groups.
  ##
  height_obs = ObservationTermCfg(
    func=mdp.command_slice, params={"command_name": "squat", "start": 0, "end": 1}
  )
  lean_obs = ObservationTermCfg(
    func=mdp.command_slice, params={"command_name": "squat", "start": 1, "end": 2}
  )
  for group in ("actor", "critic"):
    g = cfg.observations[group]
    terms = dict(g.terms)
    if "command" not in terms:
      raise RuntimeError(f"[lean cfg] observation group {group} has no 'command' term")
    terms["command"] = height_obs
    terms["lean_command"] = lean_obs  # appended -> last column
    g.terms = terms

  ##
  # Rewards: upright terms follow the commanded lean.
  ##
  r = cfg.rewards
  # One SceneEntityCfg per term: mjlab resolves (mutates) it in place, and a shared instance
  # fails the second resolution (tuple vs list names) when the cfg is deep-copied (play/eval).
  def torso() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=("torso_link",))

  if "torso_upright" in r:
    old_t = r["torso_upright"]
    r["torso_upright"] = RewardTermCfg(
      func=mdp.torso_lean_exp,
      weight=old_t.weight,
      params={"command_name": "squat", "std": old_t.params["std"], "asset_cfg": torso()},
    )
  old_b = r["body_orientation_l2"]
  r["body_orientation_l2"] = RewardTermCfg(
    func=mdp.torso_lean_l2,
    weight=old_b.weight,
    params={"command_name": "squat", "asset_cfg": torso()},
  )

  ##
  # Curriculum: raise the max lean (training only).
  ##
  cfg.curriculum = dict(cfg.curriculum or {})
  if not play:
    cfg.curriculum["lean_max"] = CurriculumTermCfg(
      func=mdp.lean_max_stages,
      params={
        "command_name": "squat",
        "stages": [
          {"step": it * STEPS_PER_ITER, "max_lean": math.radians(d)} for it, d in stages_deg
        ],
      },
    )
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_lean_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Arms-V4 final envelope (moving arms) + lean. Training task."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  return apply_lean(cfg, play)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v1_fixed_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Robust env (arms held at the default pose) + lean. Evaluation only."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  return apply_lean(cfg, play)
