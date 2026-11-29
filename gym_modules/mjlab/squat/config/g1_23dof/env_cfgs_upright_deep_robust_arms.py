"""Unitree G1-23DOF upright deep squat, robust, *with moving arms*.

Fine-tune of the upright-deep-robust policy (model_5498). Goal: keep the upright squat
while an external upper-body controller (IK / VLA, later) moves the arms.

- Arms are still NOT policy actions (observation 66 / action 13 unchanged, resume OK,
  C++ deploy unchanged). They are moved by ArmMotionAction (random / reach / fixed
  goals, rate-limited 0.3-1.5 rad/s). Amplitude curriculum 0.25 -> 1.0.
- The arm entries of the observation normalizer must be rewritten before resuming
  (tasks/mjlab_adapt_arm_normalizer.py): the old policy only ever saw the arms at default.
- Rewards: the policy should not be charged for what the arms do, and should keep the
  CoM centred left-right when one arm reaches out.
"""

import inspect

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs import ARM_JOINTS, FOOT_SITES, LEG_WAIST_JOINTS
from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg

# (iteration from the start of this run, arm amplitude)
ARM_AMP_STAGES = ((0, 0.25), (300, 0.5), (700, 0.75), (1100, 1.0))


def _legs_only(term: RewardTermCfg) -> bool:
  """Restrict a joint reward to legs + waist if its function takes asset_cfg."""
  if "asset_cfg" not in inspect.signature(term.func).parameters:
    return False
  term.params = dict(term.params or {})
  term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS)
  return True


def unitree_g1_23dof_squat_upright_deep_robust_arms_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)

  ##
  # Actions: legs + waist by the policy ("joint_pos", 13), arms moved externally (0-dim).
  ##
  stages = ((0, 1.0),) if play else tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES)
  cfg.actions = {
    "joint_pos": cfg.actions["joint_pos"],
    "arm_motion": mdp.ArmMotionActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
      amp_stages=stages,
    ),
  }

  ##
  # Rewards
  ##
  r = cfg.rewards
  # One arm reaching out needs an asymmetric leg posture to re-centre the CoM.
  r["leg_symmetry"].weight = -0.2  # was -0.5
  # Arm swing creates whole-body angular momentum the policy cannot cancel.
  r["angular_momentum"].weight = -0.01  # was -0.025
  # Joint limits / accelerations of the arms are not the policy's doing.
  for name in ("joint_pos_limits", "joint_acc_l2"):
    if not _legs_only(r[name]):
      print(f"[arms cfg] WARNING: {name} has no asset_cfg; left on all joints")
  # Keep the CoM centred left-right (3 cm dead band).
  r["com_lateral"] = RewardTermCfg(
    func=mdp.com_lateral_excess,
    weight=-5.0,
    params={"deadband": 0.03, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
  )
  return cfg
