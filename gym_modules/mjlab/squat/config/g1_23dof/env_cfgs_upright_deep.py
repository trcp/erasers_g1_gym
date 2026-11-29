"""Unitree G1-23DOF upright squat, *deeper*: fine-tune of the upright policy.

Same posture objectives as env_cfgs_upright.py (torso vertical, feet flat and planted).
Only the depth side changes:
- The minimum commanded height is lowered step by step 0.58 -> 0.55 -> 0.52 -> 0.50 m
  (curriculum, logged as Curriculum/height_min/min_height).
- 30 % of the resamples are drawn from the deepest 6 cm band, so the new bottom is
  practised even though it is a small part of the full range.
- A tight height-tracking term (std 3 cm) is added. The v1 term (std 10 cm) barely
  cares about the last few cm, which is exactly where "a bit deeper" lives.

Why 0.50 m: with the pelvis upright, feet flat, the ankle inside its soft limit and the
CoM >= 4 cm inside the heel edge, the static limit of this model is ~0.50 m
(knee ~1.95 rad). The upright policy stopped at ~0.58 m because it keeps a larger
balance margin; going deeper means accepting a CoM closer to the heel, not bending the
ankle further (the joint-limit penalty is unchanged on purpose).

Intended to be started from the upright checkpoint (see the README / chat notes for
the --agent.resume procedure). Observation / action shapes are identical (66 -> 13).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs_upright import UPRIGHT_MIN_HEIGHT, unitree_g1_23dof_squat_upright_env_cfg

DEEP_MIN_HEIGHT = 0.50
# (iteration, min height). Iterations count from the start of this fine-tune run.
DEEP_STAGES = ((0, UPRIGHT_MIN_HEIGHT), (200, 0.55), (500, 0.52), (800, DEEP_MIN_HEIGHT))
STEPS_PER_ITER = 24  # rl_cfg num_steps_per_env


def unitree_g1_23dof_squat_upright_deep_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_env_cfg(play=play)

  cmd = cfg.commands["squat"]
  cmd.rel_deep_envs = 0.3
  cmd.deep_band = 0.06

  if play:
    # Evaluation / viewing: the final range, no curriculum.
    cmd.ranges.height = (DEEP_MIN_HEIGHT, cmd.standing_height)
  else:
    cmd.ranges.height = (UPRIGHT_MIN_HEIGHT, cmd.standing_height)
    cfg.curriculum = {
      "height_min": CurriculumTermCfg(
        func=mdp.height_min_stages,
        params={
          "command_name": "squat",
          "stages": [
            {"step": it * STEPS_PER_ITER, "min_height": h} for it, h in DEEP_STAGES
          ],
        },
      )
    }

  # Tight tracking near the target: 1 cm -> 0.89, 3 cm -> 0.37, 5 cm -> 0.06.
  cfg.rewards["track_height_fine"] = RewardTermCfg(
    func=mdp.track_pelvis_height,
    weight=1.0,
    params={"command_name": "squat", "std": 0.03},
  )
  return cfg
