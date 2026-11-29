"""Unitree G1-23DOF upright deep squat, *robust*: fine-tune of the upright-deep policy.

The upright-deep policy tracks 0.50-0.78 m with ramped commands (C++ deploy: 0.3 m/s)
but falls when the height command jumps (it only ever saw 0.15-0.5 m/s ramps).
Sensitivity to fast command changes also hints at little margin against pushes, so:
- Command speed range widened to 0.15-1.0 m/s.
- 10 % of the resamples jump instantly (no ramp).
- Full range 0.50-0.78 m from the start (no curriculum; the depth is already learned).
Rewards, posture terms and pushes are unchanged (same as upright-deep).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .env_cfgs_upright_deep import DEEP_MIN_HEIGHT, unitree_g1_23dof_squat_upright_deep_env_cfg


def unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_env_cfg(play=play)
  cmd = cfg.commands["squat"]
  cmd.ranges.height = (DEEP_MIN_HEIGHT, cmd.standing_height)
  cmd.ranges.rate = (0.15, 1.0)
  cmd.rel_instant = 0.1
  cfg.curriculum = {}
  return cfg
