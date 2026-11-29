"""Unitree G1-23DOF deep squat with a commanded torso forward lean, Lean-V2 (0-45 deg).

Fine-tune of Lean-V1 (model_10299). Same observation layout (actor 67 / critic 79, lean
command appended), same rewards / PPO / arm motion (Arms-V4 final envelope). Changes:
- Max lean 30 -> 35 (300) -> 40 (600) -> 45 deg (900 iterations from the start of this run).
  Play / eval: 45 deg. 30 % of the resamples stay upright (lean 0).
- Height cap 0.78 - 0.065 * lean [rad] (V1: 0.05). Lean-V1 eval (768 trials, 30 deg) sat
  0.6 cm below the 0.754 m cap at the standing height -> 30 deg: 0.746 m, 45 deg: 0.729 m.
  The C++ deploy must use the same coefficient.

Start checkpoint: tasks/mjlab_adapt_lean_input.py on model_10299 (already 67 inputs): only the
lean normalizer entry (0-45 deg distribution) and the env step counter (-> 0) are rewritten.

Deploy note: the C++ auto-Passive check (tilt > 1.0 rad = 57 deg) leaves only 12 deg above a
45 deg lean; make it relative to the commanded lean before using V2 on the robot.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg
from .env_cfgs_upright_deep_robust_arms_v5 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg,
)
from .env_cfgs_upright_deep_robust_lean_v1 import apply_lean

LEAN_V2_MAX_DEG = 45.0
LEAN_V2_STAGES_DEG = ((0, 30.0), (300, 35.0), (600, 40.0), (900, LEAN_V2_MAX_DEG))
LEAN_V2_HEIGHT_DROP_PER_RAD = 0.065


def _apply_lean_v2(cfg: ManagerBasedRlEnvCfg, play: bool) -> ManagerBasedRlEnvCfg:
  return apply_lean(
    cfg,
    play,
    lean_max_deg=LEAN_V2_MAX_DEG,
    stages_deg=LEAN_V2_STAGES_DEG,
    height_drop_per_rad=LEAN_V2_HEIGHT_DROP_PER_RAD,
  )


def unitree_g1_23dof_squat_upright_deep_robust_lean_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Arms-V4 final envelope (moving arms) + lean 0-45 deg. Training task."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  return _apply_lean_v2(cfg, play)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v2_fixed_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Robust env (arms held at the default pose) + lean 0-45 deg. Evaluation only."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  return _apply_lean_v2(cfg, play)
