"""Unitree G1-23DOF squat + torso lean, Lean-V3: deploy-PC backpack + stronger pushes.

Fine-tune of Lean-V2 (model_11798, real robot OK up to lean 45 deg / 0.50 m). Same
observations (actor 67 / critic 79), actions (13), rewards, PPO and arm motion (Arms-V4
final envelope) as Lean-V2, so the ONNX / deploy.yaml / C++ side does not change.
Changes:

1. Backpack (the deploy PC on the back; mdp/backpack.py):
   a rigid box welded to torso_link behind the back, centre (-0.13, 0, 0.21) in the
   torso_link frame. Per env at startup:
     mass        1.5-3.5 kg (absolute)
     CoM offset  x -0.04..+0.03, y +-0.02, z +-0.08 m (whole back, neck to waist)
   The torso CoM randomization of the base env (+-5 cm on torso_link) stays.
2. Pushes (training only):
   - velocity push (push_robot): every 3-6 s (was 5-6 s); ranges x 1.0 -> 1.33 (300 it)
     -> 1.67 (600 it), i.e. 0.3 -> 0.5 m/s horizontal (walking-task level at the end).
   - force push (push_impulse, new): a constant force on torso_link, 15 cm above its CoM
     (= shoulder height, so it also tips the body), 0.1-0.4 s, every 3-8 s,
     each component uniform in +-20 -> 35 (300 it) -> 50 N (600 it).
3. Lean: the full 0-45 deg range from the first iteration (Lean-V2 already handles it).

Start checkpoint: tasks/mjlab_adapt_lean_input.py on model_11798 (already 67 inputs): only the
env step counter is reset to 0, so the push curricula start at their first stage.

The arms-fixed task (Lean-V3-Fixed) is for evaluation only (robust env + lean + backpack).
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.dr import body_com_offset, body_mass
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg
from .env_cfgs_upright_deep_robust_arms_v5 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg,
)
from .env_cfgs_upright_deep_robust_lean_v1 import apply_lean
from .env_cfgs_upright_deep_robust_lean_v2 import (
  LEAN_V2_HEIGHT_DROP_PER_RAD,
  LEAN_V2_MAX_DEG,
)

# Backpack.
BACKPACK_MASS_RANGE = (1.5, 3.5)  # kg
BACKPACK_COM_OFFSET = {0: (-0.04, 0.03), 1: (-0.02, 0.02), 2: (-0.08, 0.08)}  # m, added
# Velocity push (push_robot).
PUSH_INTERVAL_S = (3.0, 6.0)
PUSH_SCALE_STAGES = ((0, 1.0), (300, 4.0 / 3.0), (600, 5.0 / 3.0))  # (iteration, scale)
# Force push (push_impulse).
IMPULSE_FORCE_STAGES = ((0, 20.0), (300, 35.0), (600, 50.0))  # (iteration, max |N| per axis)
IMPULSE_DURATION_S = (0.1, 0.4)
IMPULSE_COOLDOWN_S = (3.0, 8.0)
IMPULSE_POINT_OFFSET = (0.0, 0.0, 0.15)  # m above the torso_link CoM (torso_link frame)


def _backpack_cfg() -> SceneEntityCfg:
  # A fresh instance per term (mjlab resolves SceneEntityCfg in place).
  return SceneEntityCfg("robot", body_names=(mdp.BACKPACK_BODY,))


def apply_backpack(
  cfg: ManagerBasedRlEnvCfg,
  mass_range: tuple[float, float] = BACKPACK_MASS_RANGE,
  com_offset: dict[int, tuple[float, float]] | None = None,
) -> ManagerBasedRlEnvCfg:
  """Add the backpack body to the robot and randomize its mass / CoM (startup)."""
  robot = copy.deepcopy(cfg.scene.entities["robot"])
  robot.spec_fn = mdp.get_g1_23dof_spec_with_backpack
  cfg.scene.entities["robot"] = robot
  cfg.events["backpack_mass"] = EventTermCfg(
    func=body_mass,
    mode="startup",
    params={"ranges": tuple(mass_range), "operation": "abs", "asset_cfg": _backpack_cfg()},
  )
  cfg.events["backpack_com"] = EventTermCfg(
    func=body_com_offset,
    mode="startup",
    params={
      "ranges": dict(com_offset if com_offset is not None else BACKPACK_COM_OFFSET),
      "operation": "add",
      "asset_cfg": _backpack_cfg(),
    },
  )
  return cfg


def apply_push_v3(
  cfg: ManagerBasedRlEnvCfg,
  play: bool,
  push_scale_stages: tuple[tuple[int, float], ...] = PUSH_SCALE_STAGES,
  impulse_force_stages: tuple[tuple[int, float], ...] = IMPULSE_FORCE_STAGES,
) -> ManagerBasedRlEnvCfg:
  """Stronger velocity pushes + force pushes with curricula (training only).

  Stages are (iteration, value); a single stage = constant strength from the start.
  """
  if play:
    # Play / eval: no random pushes (eval_squat.py applies its own push).
    cfg.events.pop("push_robot", None)
    return cfg
  push = cfg.events["push_robot"]
  base = {k: tuple(v) for k, v in push.params["velocity_range"].items()}
  push.interval_range_s = PUSH_INTERVAL_S
  s0 = push_scale_stages[0][1]
  push.params["velocity_range"] = {k: (lo * s0, hi * s0) for k, (lo, hi) in base.items()}

  f0 = impulse_force_stages[0][1]
  cfg.events["push_impulse"] = EventTermCfg(
    func=apply_body_impulse,
    mode="step",
    params={
      "force_range": (-f0, f0),
      "torque_range": (0.0, 0.0),
      "duration_s": IMPULSE_DURATION_S,
      "cooldown_s": IMPULSE_COOLDOWN_S,
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "body_point_offset": IMPULSE_POINT_OFFSET,
    },
  )

  cfg.curriculum = dict(cfg.curriculum or {})
  cfg.curriculum["push_scale"] = CurriculumTermCfg(
    func=mdp.event_param_scale_stages,
    params={
      "event_name": "push_robot",
      "param": "velocity_range",
      "base": base,
      "stages": [{"step": it * STEPS_PER_ITER, "scale": s} for it, s in push_scale_stages],
    },
  )
  cfg.curriculum["impulse_force"] = CurriculumTermCfg(
    func=mdp.event_param_scale_stages,
    params={
      "event_name": "push_impulse",
      "param": "force_range",
      "base": (-1.0, 1.0),
      "stages": [{"step": it * STEPS_PER_ITER, "scale": f} for it, f in impulse_force_stages],
    },
  )
  return cfg


def _apply_lean_v3(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
  # Full 0-45 deg from the first iteration (single-stage lean curriculum).
  return apply_lean(
    cfg,
    play,
    lean_max_deg=LEAN_V2_MAX_DEG,
    stages_deg=((0, LEAN_V2_MAX_DEG),),
    height_drop_per_rad=LEAN_V2_HEIGHT_DROP_PER_RAD,
  )


def unitree_g1_23dof_squat_upright_deep_robust_lean_v3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Arms-V4 final envelope + lean 0-45 deg + backpack + stronger pushes. Training task."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  cfg = _apply_lean_v3(cfg, play)
  cfg = apply_backpack(cfg)
  return apply_push_v3(cfg, play)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v3_fixed_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Robust env (arms held at the default pose) + lean 0-45 deg + backpack. Evaluation only."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  cfg = _apply_lean_v3(cfg, play)
  cfg = apply_backpack(cfg)
  return apply_push_v3(cfg, play)
