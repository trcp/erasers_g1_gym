"""Unitree G1-23DOF upright deep squat with moving arms, v4: overhead + complex motion.

Stage 3-A of the moving-arms plan. Starts from the stage-2 policy (Arms-V3, model_7996)
with the arm normalizer re-adapted to the v4 distribution
(tasks/mjlab_adapt_arm_normalizer.py --ranges v4).

Rewards / PPO: the robust ones (unchanged). Only the arm motion changes:
- Box ARM_RANDOM_RANGE_V4: overhead allowed (pitch to -2.9, roll to +-2.0),
  yaw +-0.6, wrist +-1.2.
- ELBOW_COUPLING_V4: the elbow limit now follows the forward AND the sideways raise
  (v3 only looked at pitch, so pitch + roll could bring a bent arm next to the head).
- Modes (fixed, random, reach, swing, sync, via) = (0.15, 0.15, 0.10, 0.15, 0.25, 0.20)
    sync: both arms coordinated (in phase / anti phase / one arm), 2 harmonics,
          all 5 arm joints oscillate, 0.3-2.0 Hz
    via : new goal every 0.3-1.0 s without stopping
- 30 % of random / via goals move one arm only; 15 % of the segments stop dead.
- Curriculum (iterations from the start of this run):
    amplitude 0.8 (~ v3 envelope) -> 0.9 (400) -> 1.0 (800)
    max speed 2.0 rad/s -> 2.5 (300) -> 3.0 (700)
- Play / eval: amplitude 1.0, max speed 3.0.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs import ARM_JOINTS
from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg

ARM_AMP_STAGES_V4 = ((0, 0.8), (400, 0.9), (800, 1.0))
ARM_SPEED_STAGES_V4 = ((0, 2.0), (300, 2.5), (700, 3.0))
ARM_MODE_PROBS_V4 = (0.15, 0.15, 0.10, 0.15, 0.25, 0.20)
ARM_SWING_JOINTS_V4 = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
ARM_MOTION_V4 = dict(
  mode_probs=ARM_MODE_PROBS_V4,
  swing_joints=ARM_SWING_JOINTS_V4,
  swing_amp=0.6,
  swing_amp_frac=(0.3, 1.0),
  swing_freq=(0.3, 2.0),
  harmonic_frac=(0.0, 0.4),
  harmonic_mult=(2, 3),
  sync_pattern_probs=(0.35, 0.35, 0.15, 0.15),
  via_dt=(0.3, 1.0),
  one_arm_prob=0.3,
  freeze_prob=0.15,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  vmax = ARM_SPEED_STAGES_V4[-1][1]
  if play:
    amp_stages = ((0, 1.0),)
    speed_stages = ((0, vmax),)
  else:
    amp_stages = tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES_V4)
    speed_stages = tuple((it * STEPS_PER_ITER, v) for it, v in ARM_SPEED_STAGES_V4)
  cfg.actions = {
    "joint_pos": cfg.actions["joint_pos"],
    "arm_motion": mdp.ArmMotionActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
      speed=(0.3, vmax),
      speed_stages=speed_stages,
      amp_stages=amp_stages,
      random_range=dict(mdp.ARM_RANDOM_RANGE_V4),
      reach_range=dict(mdp.ARM_REACH_RANGE_V4),
      elbow_coupling=mdp.ELBOW_COUPLING_V4,
      **ARM_MOTION_V4,
    ),
  }
  return cfg
