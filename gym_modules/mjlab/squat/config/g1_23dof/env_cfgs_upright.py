"""Unitree G1-23DOF *upright* squat: keep the torso vertical and both feet flat.

Stage 2 of the laundry plan: squat to an arbitrary height without leaning the
upper body (so that the right arm can later reach into a washing machine).

Differences from the v1 squat config (env_cfgs.py):
- Torso uprightness is a main objective (exp kernel + stronger L2), not a weak penalty.
- Feet must stay flat (heel / toe / edge lift is penalized) and planted (stronger).
- The height command ramps at a random speed instead of jumping (matches the C++
  deploy ``max_rate``), and episodes start from the standing height.
- Height range starts at 0.58 m: with the pelvis upright and the feet flat, the ankle
  dorsiflexion limit (soft limit -0.80 rad) puts the static limit around 0.55 m with
  the CoM over the ankle, so 0.58 m keeps a small margin (see README / notes).
- A weak leg-torque penalty (real-robot load / heating).

Joint 13 is waist *yaw* only on the 23DoF G1, so torso pitch/roll == pelvis pitch/roll:
keeping the torso upright means keeping the pelvis upright, and the squat has to come
from knees-forward + ankle dorsiflexion.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp

from .env_cfgs import LEG_WAIST_JOINTS, unitree_g1_23dof_squat_env_cfg

# Lowest commanded pelvis height [m] for the upright squat. Lower it (e.g. 0.55) only
# after the evaluation shows the torso stays upright and the ankles have margin.
UPRIGHT_MIN_HEIGHT = 0.58
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def unitree_g1_23dof_squat_upright_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_env_cfg(play=play)

  ##
  # Command: ramp toward the sampled height (0.15-0.5 m/s), start standing.
  ##
  cmd = cfg.commands["squat"]
  cmd.ranges.height = (UPRIGHT_MIN_HEIGHT, cmd.standing_height)
  cmd.ranges.rate = (0.15, 0.5)

  ##
  # Rewards
  ##
  r = cfg.rewards
  torso = SceneEntityCfg("robot", body_names=("torso_link",))

  # Upper body vertical: dense reward near 0 deg + stronger L2 for large angles.
  #   exp(-sin^2 / 0.1^2): 3 deg -> 0.76, 6 deg -> 0.33, 10 deg -> 0.05
  r["torso_upright"] = RewardTermCfg(
    func=mdp.body_upright_exp,
    weight=2.0,
    params={"std": 0.1, "asset_cfg": torso},
  )
  r["body_orientation_l2"].weight = -2.0  # v1: -0.5
  r["body_ang_vel"].weight = -0.1  # v1: -0.05 (torso wobble)

  # Feet flat and planted.
  r["feet_flat"] = RewardTermCfg(
    func=mdp.feet_flat_l2,
    weight=-10.0,  # 7 deg lift on one foot -> -0.15 / s
    params={"asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES)},
  )
  r["feet_air"].weight = -2.0  # v1: -1.0
  r["foot_slip"].weight = -1.0  # v1: -0.25

  # Weak leg torque penalty: 28 Nm knee hold ~ -0.02 / s, keeps the squat from
  # being done with unnecessary co-contraction.
  r["leg_torques"] = RewardTermCfg(
    func=mdp.joint_torques_l2,
    weight=-1e-5,
    params={"asset_cfg": SceneEntityCfg("robot", actuator_names=LEG_WAIST_JOINTS)},
  )

  return cfg
