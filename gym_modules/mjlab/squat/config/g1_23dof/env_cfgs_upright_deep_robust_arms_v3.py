"""Unitree G1-23DOF upright deep squat with moving arms, v3: raise higher and swing.

Stage 2 of the moving-arms plan. Starts from the stage-1 policy (Arms-V2-Base, model_6497)
with the arm normalizer re-adapted to the v3 distribution
(tasks/mjlab_adapt_arm_normalizer.py --ranges v3).

Same rules as stage 1 (Arms-V2-Base): rewards and PPO are the robust ones, only the
arm motion changes. Arm motion (ArmMotionAction):
- Box ARM_RANDOM_RANGE_V3: forward raise to pitch -2.4 (~45 deg above horizontal),
  sideways raise to roll +-1.5 (~horizontal), yaw +-0.5, elbow -0.2..1.4.
- ELBOW_COUPLING_V3: a raised arm is kept nearly straight (no hand to face / head).
- Modes (fixed, random, reach, swing) = (0.2, 0.3, 0.2, 0.3). Swing: shoulder pitch /
  roll / elbow oscillate +-0.6 rad max at 0.5-1.5 Hz around a random centre pose.
- Curriculum (iterations from the start of this run):
    amplitude 0.55 (~ stage-1 envelope) -> 0.7 (200) -> 0.85 (500) -> 1.0 (800)
    max speed 1.0 rad/s -> 1.5 (300) -> 2.0 (900)
- Play / eval: amplitude 1.0, max speed 2.0 (the final envelope).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs import ARM_JOINTS
from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg

ARM_AMP_STAGES_V3 = ((0, 0.55), (200, 0.7), (500, 0.85), (800, 1.0))
ARM_SPEED_STAGES_V3 = ((0, 1.0), (300, 1.5), (900, 2.0))
ARM_MODE_PROBS_V3 = (0.2, 0.3, 0.2, 0.3)
ARM_SWING_AMP_V3 = 0.6


def unitree_g1_23dof_squat_upright_deep_robust_arms_v3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  if play:
    amp_stages = ((0, 1.0),)
    speed_stages = ((0, ARM_SPEED_STAGES_V3[-1][1]),)
  else:
    amp_stages = tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES_V3)
    speed_stages = tuple((it * STEPS_PER_ITER, v) for it, v in ARM_SPEED_STAGES_V3)
  cfg.actions = {
    "joint_pos": cfg.actions["joint_pos"],
    "arm_motion": mdp.ArmMotionActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
      mode_probs=ARM_MODE_PROBS_V3,
      speed=(0.3, ARM_SPEED_STAGES_V3[-1][1]),
      speed_stages=speed_stages,
      amp_stages=amp_stages,
      random_range=dict(mdp.ARM_RANDOM_RANGE_V3),
      reach_range=dict(mdp.ARM_REACH_RANGE_V3),
      swing_amp=ARM_SWING_AMP_V3,
      elbow_coupling=mdp.ELBOW_COUPLING_V3,
    ),
  }
  return cfg
