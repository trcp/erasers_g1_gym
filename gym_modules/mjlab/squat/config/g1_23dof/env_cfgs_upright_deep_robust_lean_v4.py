"""Unitree G1-23DOF squat + torso lean, Lean-V4: with AND without the deploy PC.

Fine-tune of Lean-V3 (model_13297). Lean-V3 always carried 1.5-3.5 kg on the back; without
it the precision dropped (upright: height error 0.24 -> 0.44 cm, lean error 0.36 -> 0.73
deg vs Lean-V2). Lean-V4 trains one policy for both cases, without telling it the payload
(observations unchanged: actor 67 / critic 79, so ONNX / deploy.yaml / C++ as v2 / v3).

Changes from Lean-V3:
1. Backpack mass per env at startup (mdp.backpack_mass_mix): 25 % no PC (~0 kg),
   otherwise uniform 0.5-3.5 kg; the inertia scales with the mass. CoM offset as V3.
2. Pushes at the final Lean-V3 strength from the first iteration (velocity x 5/3 =
   0.5 m/s horizontal every 3-6 s, force push +-50 N per axis).
3. Lean 0-45 deg from the start (as V3).

Start checkpoint: tasks/mjlab_adapt_lean_input.py on Lean-V3 model_13297 (step counter -> 0).
The arms-fixed task (Lean-V4-Fixed) is for evaluation only.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg
from .env_cfgs_upright_deep_robust_arms_v5 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg,
)
from .env_cfgs_upright_deep_robust_lean_v3 import (
  IMPULSE_FORCE_STAGES,
  PUSH_SCALE_STAGES,
  _apply_lean_v3,
  apply_backpack,
  apply_push_v3,
)

BACKPACK_V4_MASS_RANGE = (0.5, 3.5)  # kg, when the PC is on
BACKPACK_V4_ZERO_PROB = 0.25  # share of envs without the PC
# Final Lean-V3 strength from iteration 0 (one stage = constant).
PUSH_V4_SCALE_STAGES = ((0, PUSH_SCALE_STAGES[-1][1]),)  # x 5/3
IMPULSE_V4_FORCE_STAGES = ((0, IMPULSE_FORCE_STAGES[-1][1]),)  # 50 N


def apply_backpack_v4(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """V3 backpack body + CoM randomization, mass event replaced by the 0 / 0.5-3.5 kg mix."""
  cfg = apply_backpack(cfg)
  cfg.events["backpack_mass"] = EventTermCfg(
    func=mdp.backpack_mass_mix,
    mode="startup",
    params={
      "mass_range": BACKPACK_V4_MASS_RANGE,
      "zero_prob": BACKPACK_V4_ZERO_PROB,
      "asset_cfg": SceneEntityCfg("robot", body_names=(mdp.BACKPACK_BODY,)),
    },
  )
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Arms-V4 final envelope + lean 0-45 deg + backpack 0 / 0.5-3.5 kg + strong pushes."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  cfg = _apply_lean_v3(cfg, play)
  cfg = apply_backpack_v4(cfg)
  return apply_push_v3(cfg, play, PUSH_V4_SCALE_STAGES, IMPULSE_V4_FORCE_STAGES)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Robust env (arms held) + lean + backpack mix. Evaluation only."""
  cfg = unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=play)
  cfg = _apply_lean_v3(cfg, play)
  cfg = apply_backpack_v4(cfg)
  return apply_push_v3(cfg, play, PUSH_V4_SCALE_STAGES, IMPULSE_V4_FORCE_STAGES)
