"""Unitree G1-23DOF upright deep squat with moving arms, v5: arm physics randomization.

Stage 3-B of the moving-arms plan. Starts from the stage 3-A policy (Arms-V4, model_8800).
The arm motion is the final v4 one from the first iteration (amplitude 1.0, 3.0 rad/s,
overhead / sync / via / one-arm / stop-dead). Rewards / PPO: the robust ones (unchanged).
The arm observation distribution is the same as v4, so no normalizer rewrite is needed.

Added (arms only, so that the policy does not over-fit to the simulated arms):
  hand payload   : 0-0.5 kg point mass added to each *_wrist_roll_rubber_hand  (startup)
  arm PD gains   : kp, kd x 0.8-1.2                                            (startup)
  arm friction   : joint frictionloss 0-0.3 Nm                                  (startup)
  arm delay      : arm actuators wrapped in DelayedActuatorCfg, 0-4 physics steps
                   (0-20 ms at dt 0.005), one lag per env, resampled at reset
Each item can be switched off with the ARM_DR_* flags below (smoke tests / ablations).
Play / eval use the same randomization (to measure the robustness under it). To check
that nothing got worse without it, evaluate on the Arms-V4 task.
"""

import copy
import dataclasses

from mjlab.actuator import DelayedActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.dr.actuator import sync_actuator_delays
from mjlab.envs.mdp.dr.body import body_mass
from mjlab.envs.mdp.dr.joint import joint_friction
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from gym_modules.mjlab.squat.mdp.dr_arms import arm_pd_gains

from .env_cfgs import ARM_JOINTS
from .env_cfgs_upright_deep_robust_arms_v4 import (
  ARM_SPEED_STAGES_V4,
  unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg,
)

HAND_BODIES = (r".*_wrist_roll_rubber_hand",)
ARM_DR_PAYLOAD = (0.0, 0.5)  # kg added to each hand
ARM_DR_KP = (0.8, 1.2)  # x default
ARM_DR_KD = (0.8, 1.2)
ARM_DR_FRICTION = (0.0, 0.3)  # Nm
ARM_DR_MAX_LAG = 4  # physics steps (dt 0.005 -> 20 ms); 0 disables the delay wrapper


def _is_arm_actuator(a) -> bool:
  exprs = getattr(a, "target_names_expr", ()) or ()
  return any(k in e for e in exprs for k in ("shoulder", "elbow", "wrist"))


def _wrap_arm_actuators_with_delay(cfg: ManagerBasedRlEnvCfg, max_lag: int) -> None:
  """Replace the arm actuator cfg by a DelayedActuatorCfg around it (robot cfg copied)."""
  robot = copy.deepcopy(cfg.scene.entities["robot"])
  art = robot.articulation
  acts = list(art.actuators)
  idx = [i for i, a in enumerate(acts) if _is_arm_actuator(a)]
  if len(idx) != 1:
    raise RuntimeError(f"expected exactly one arm actuator cfg, found {idx}: {acts}")
  base = acts[idx[0]]
  # Only pass init arguments: target names / armature / ... are taken from base_cfg.
  wanted = {
    "base_cfg": base,
    "delay_target": "position",
    "delay_min_lag": 0,
    "delay_max_lag": max_lag,
  }
  init_ok = {f.name for f in dataclasses.fields(DelayedActuatorCfg) if f.init}
  missing = [k for k in ("base_cfg", "delay_max_lag") if k not in init_ok]
  if missing:
    raise RuntimeError(f"DelayedActuatorCfg does not accept {missing}; init fields: {sorted(init_ok)}")
  acts[idx[0]] = DelayedActuatorCfg(**{k: v for k, v in wanted.items() if k in init_ok})
  art.actuators = type(art.actuators)(acts)
  cfg.scene.entities["robot"] = robot
  print(f"[arms v5 cfg] arm actuators wrapped in DelayedActuatorCfg (lag 0-{max_lag} physics steps)")


def apply_arm_dr(
  cfg: ManagerBasedRlEnvCfg,
  payload: tuple[float, float] | None = ARM_DR_PAYLOAD,
  kp: tuple[float, float] | None = ARM_DR_KP,
  kd: tuple[float, float] | None = ARM_DR_KD,
  friction: tuple[float, float] | None = ARM_DR_FRICTION,
  lag: tuple[int, int] | None = (0, ARM_DR_MAX_LAG),
) -> ManagerBasedRlEnvCfg:
  """Add the arm randomization events to cfg (None switches an item off).

  The ranges are parameters so that the stress-eval tasks (v5_stress) can reuse this
  with ranges beyond the training ones. lag is (min, max) in physics steps.
  """
  # NOTE: mjlab's dr.actuator functions index actuator *groups*; arm_pd_gains finds the
  # arm group itself, and the delay sync applies to every delayed group (= the arms only).
  if payload is not None:
    cfg.events["hand_payload"] = EventTermCfg(
      func=body_mass,
      mode="startup",
      params={
        "ranges": payload,
        "operation": "add",
        "asset_cfg": SceneEntityCfg("robot", body_names=HAND_BODIES),
      },
    )
  if kp is not None:
    cfg.events["arm_pd_gains"] = EventTermCfg(
      func=arm_pd_gains,
      mode="startup",
      params={"kp_range": kp, "kd_range": kd if kd is not None else kp, "operation": "scale"},
    )
  if friction is not None:
    cfg.events["arm_friction"] = EventTermCfg(
      func=joint_friction,
      mode="startup",
      params={
        "ranges": friction,
        "operation": "abs",
        "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
      },
    )
  if lag is not None and lag[1] > 0:
    _wrap_arm_actuators_with_delay(cfg, lag[1])
    cfg.events["arm_delay"] = EventTermCfg(
      func=sync_actuator_delays,
      mode="reset",
      params={"lag_range": tuple(lag), "asset_cfg": SceneEntityCfg("robot")},
    )
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """The v4 env with the final v4 arm envelope from the first iteration (no arm DR)."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg(play=play)
  # Final v4 arm envelope from the first iteration (the policy already handles it).
  arm = cfg.actions["arm_motion"]
  arm.amp_stages = ((0, 1.0),)
  arm.speed_stages = ((0, ARM_SPEED_STAGES_V4[-1][1]),)
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_arms_v5_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  return apply_arm_dr(
    cfg,
    payload=ARM_DR_PAYLOAD,
    kp=ARM_DR_KP,
    kd=ARM_DR_KD,
    friction=ARM_DR_FRICTION,
    lag=(0, ARM_DR_MAX_LAG) if ARM_DR_MAX_LAG > 0 else None,
  )
