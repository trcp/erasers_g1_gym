"""Unitree G1-23DOF upright deep squat with moving arms, v2 (conservative fine-tune).

v1 (env_cfgs_upright_deep_robust_arms.py) gained a little arm robustness but learned to
shuffle the feet and lost quality with the arms fixed (eval 2026-11-01: foot drift
5 -> 40-56 cm, height error 0.17 -> 0.6 cm). Likely causes and the v2 answer:

- com_lateral (CoM vs feet midpoint) could be reduced by moving the feet  -> removed.
- Slow foot drift was barely penalized                                    -> foot_slip -3, feet_air -4.
- leg_symmetry was relaxed                                                -> back to -0.5.
- Arm motion too violent (hand to face, 1.5 rad/s, amp 1.0)               -> narrower box,
  0.3-1.0 rad/s, amplitude 0.25 -> 0.5 -> 0.8.
- 30 % of the goals keep the arms fixed (was 20 %).
- Normalizer count is NOT lowered any more (tasks/mjlab_adapt_arm_normalizer.py --ranges v2),
  and the PPO update is more conservative (register_arms.py).

Built directly on the robust config (not on v1), so every other term is the robust one.
"""

import inspect

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs import ARM_JOINTS, LEG_WAIST_JOINTS
from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg

# (iteration from the start of this run, arm amplitude). Final amplitude 0.8.
ARM_AMP_STAGES_V2 = ((0, 0.25), (300, 0.5), (700, 0.8))
ARM_AMP_PLAY_V2 = 0.8


def _legs_only(term: RewardTermCfg) -> bool:
  if "asset_cfg" not in inspect.signature(term.func).parameters:
    return False
  term.params = dict(term.params or {})
  term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS)
  return True


def unitree_g1_23dof_squat_upright_deep_robust_arms_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)

  stages = (
    ((0, ARM_AMP_PLAY_V2),)
    if play
    else tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES_V2)
  )
  cfg.actions = {
    "joint_pos": cfg.actions["joint_pos"],
    "arm_motion": mdp.ArmMotionActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
      mode_probs=(0.3, 0.4, 0.3),
      speed=(0.3, 1.0),
      amp_stages=stages,
      random_range=dict(mdp.ARM_RANDOM_RANGE_V2),
      reach_range=dict(mdp.ARM_REACH_RANGE_V2),
    ),
  }

  r = cfg.rewards
  # Keep the feet where they are: penalize slow drift and lifting harder than robust.
  r["foot_slip"].weight = -3.0  # robust: -1.0
  r["feet_air"].weight = -4.0  # robust: -2.0
  # Arm swing creates angular momentum the policy cannot cancel.
  r["angular_momentum"].weight = -0.01  # robust: -0.025
  # Arm joint limits / accelerations are not the policy's doing.
  for name in ("joint_pos_limits", "joint_acc_l2"):
    if not _legs_only(r[name]):
      print(f"[arms v2 cfg] WARNING: {name} has no asset_cfg; left on all joints")
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Ablation: the robust env with ONLY the v2 arm motion added (robust rewards untouched)."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  stages = (
    ((0, ARM_AMP_PLAY_V2),)
    if play
    else tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES_V2)
  )
  cfg.actions = {
    "joint_pos": cfg.actions["joint_pos"],
    "arm_motion": mdp.ArmMotionActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
      mode_probs=(0.3, 0.4, 0.3),
      speed=(0.3, 1.0),
      amp_stages=stages,
      random_range=dict(mdp.ARM_RANDOM_RANGE_V2),
      reach_range=dict(mdp.ARM_REACH_RANGE_V2),
    ),
  }
  return cfg
