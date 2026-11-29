"""Unitree G1-23DOF squat + torso lean, Lean-V5: arm motion close to the joint limits.

Fine-tune of Lean-V4 (model_14796 = squat/v3). Legs, lean, backpack (0 / 0.5-3.5 kg) and
pushes exactly as Lean-V4; only the externally driven arm motion changes:

- Box ARM_RANDOM_RANGE_FULL (~0.1 rad inside the XML limits): pitch -3.0..0.8,
  roll -0.3..2.15 (outward +), yaw +-1.5, elbow -0.9..1.9, wrist +-1.85.
  Reach (right arm forward / down) ARM_REACH_RANGE_FULL. ELBOW_COUPLING_FULL.
- Goals from a contact-free bank (gym_modules/mjlab/squat/data/arm_bank_full.npz, made by
  tasks/mjlab_arm_pose_check.py --save-bank): random / via goals, swing / sync centres and
  reach goals never touch the torso, head, pelvis, the deploy-PC case or the other arm
  (1 cm clearance, collision geoms + the case box). The box alone: ~22 % of random goals.
  Left over (oscillations, arm_pose_check.py --use-bank): ~5.5 % of the goal poses, about
  the Arms-V4 level; contacts on the robot itself are internal forces.
- Modes (fixed, random, reach, swing, sync, via) = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20):
  reach 0.10 -> 0.15 (laundry), sync 0.25 -> 0.20.
- Amplitude curriculum (iterations from the start of this run): 0.85 -> 0.93 (300) -> 1.0
  (600). Speed and the other arm-motion settings as Lean-V4 (3.0 rad/s max).
- Play / eval: amplitude 1.0.

Observations unchanged (actor 67 / critic 79): ONNX / deploy.yaml / C++ as squat/v2 / v3.
Start checkpoint: tasks/mjlab_adapt_arm_normalizer.py --ranges full --amp 1.0 on Lean-V4
model_14796 (arm normalizer entries -> full distribution, step counter -> 0).
The arms-fixed task (Lean-V5-Fixed = Lean-V4-Fixed) is for evaluation only.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from gym_modules.mjlab.squat.mdp.arm_motion import (
  ARM_RANDOM_RANGE_FULL,
  ARM_REACH_RANGE_FULL,
  ELBOW_COUPLING_FULL,
)

from .env_cfgs_upright_deep import STEPS_PER_ITER
from .env_cfgs_upright_deep_robust_lean_v4 import (
  unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg,
)

ARM_BANK_FULL = "gym_modules/mjlab/squat/data/arm_bank_full.npz"  # relative to the repository root
ARM_MODE_PROBS_FULL = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20)
ARM_AMP_STAGES_FULL = ((0, 0.85), (300, 0.93), (600, 1.0))


def apply_arms_full(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
  """Widen the ArmMotionAction of a Lean-V4 config to the full ranges + goal bank."""
  arm = cfg.actions["arm_motion"]
  arm.random_range = dict(ARM_RANDOM_RANGE_FULL)
  arm.reach_range = dict(ARM_REACH_RANGE_FULL)
  arm.elbow_coupling = ELBOW_COUPLING_FULL
  arm.mode_probs = ARM_MODE_PROBS_FULL
  arm.goal_bank = ARM_BANK_FULL
  if play:
    arm.amp_stages = ((0, 1.0),)
  else:
    arm.amp_stages = tuple((it * STEPS_PER_ITER, a) for it, a in ARM_AMP_STAGES_FULL)
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_lean_v5_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Lean-V4 + full-range arm motion from the contact-free bank."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg(play=play)
  return apply_arms_full(cfg, play)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v5_fixed_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Arms held (= Lean-V4-Fixed). Evaluation only."""
  return unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg(play=play)
