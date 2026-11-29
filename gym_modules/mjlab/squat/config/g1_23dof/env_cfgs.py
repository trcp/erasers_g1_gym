"""Unitree G1-23DOF squat (pelvis-height tracking) environment configuration.

Built on top of the G1-23DOF flat velocity config (robot, sensors, domain
randomization, terminations), replacing commands / actions / observations /
rewards for squatting in place.

- Policy actions: legs (12) + waist yaw (1) = 13 joints.
- Arms (10): held at the default pose by PD (not part of the action space).
- Command: target pelvis height in [0.55, 0.78] m, resampled every 3-6 s.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import gym_modules.mjlab.squat.mdp as mdp
from gym_modules.mjlab.robots import G1_23DOF_ACTION_SCALE
from gym_modules.mjlab.velocity.config.g1_23dof.env_cfgs import unitree_g1_23dof_flat_env_cfg

LEG_WAIST_JOINTS = (
  r".*_hip_pitch_joint",
  r".*_hip_roll_joint",
  r".*_hip_yaw_joint",
  r".*_knee_joint",
  r".*_ankle_pitch_joint",
  r".*_ankle_roll_joint",
  r"waist_yaw_joint",
)
ARM_JOINTS = (
  r".*_shoulder_pitch_joint",
  r".*_shoulder_roll_joint",
  r".*_shoulder_yaw_joint",
  r".*_elbow_joint",
  r".*_wrist_roll_joint",
)
_ARM_KEYWORDS = ("shoulder", "elbow", "wrist")

FOOT_SITES = ("left_foot", "right_foot")

LEG_PAIRS = (
  ("left_hip_pitch_joint", "right_hip_pitch_joint"),
  ("left_knee_joint", "right_knee_joint"),
  ("left_ankle_pitch_joint", "right_ankle_pitch_joint"),
)


def unitree_g1_23dof_squat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_flat_env_cfg(play=play)

  ##
  # Simulation: GTX 1080 Ti (Pascal, sm_61) workaround.
  # Newton solver / dense factorization use wp.tile_cholesky (MathDx), which is
  # not available for sm_61. Sparse Jacobian + CG avoids it.
  ##
  cfg.sim.mujoco.jacobian = "sparse"
  cfg.sim.mujoco.solver = "cg"

  ##
  # Commands
  ##
  cfg.commands = {
    "squat": mdp.PelvisHeightCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 6.0),
      standing_height=0.78,
      rel_standing_envs=0.2,
      ranges=mdp.PelvisHeightCommandCfg.Ranges(height=(0.55, 0.78)),
    )
  }

  ##
  # Actions: legs + waist by the policy, arms held at the default pose.
  # The leg/waist term must stay named "joint_pos" (used by the ONNX exporter).
  ##
  leg_scale = {
    k: v
    for k, v in G1_23DOF_ACTION_SCALE.items()
    if not any(w in k for w in _ARM_KEYWORDS)
  }
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=LEG_WAIST_JOINTS,
      scale=leg_scale,
      use_default_offset=True,
    ),
    "arm_hold": mdp.JointPositionHoldActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      scale=1.0,
      use_default_offset=True,
    ),
  }

  ##
  # Observations
  # actor : ang vel 3 + gravity 3 + height cmd 1 + joint pos 23 + joint vel 23
  #         + last action 13 = 66
  # critic: actor + base lin vel 3 + pelvis height 1 + foot contact 2
  #         + foot contact forces 6 = 78
  ##
  actor = cfg.observations["actor"]
  critic = cfg.observations["critic"]
  old_a = actor.terms
  old_c = critic.terms
  command_obs = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "squat"}
  )
  actor.terms = {
    "base_ang_vel": old_a["base_ang_vel"],
    "projected_gravity": old_a["projected_gravity"],
    "command": command_obs,
    "joint_pos": old_a["joint_pos"],
    "joint_vel": old_a["joint_vel"],
    "actions": old_a["actions"],
  }
  critic.terms = {
    "base_ang_vel": old_c["base_ang_vel"],
    "projected_gravity": old_c["projected_gravity"],
    "command": command_obs,
    "joint_pos": old_c["joint_pos"],
    "joint_vel": old_c["joint_vel"],
    "actions": old_c["actions"],
    "base_lin_vel": old_c["base_lin_vel"],
    "pelvis_height": ObservationTermCfg(func=mdp.pelvis_height),
    "foot_contact": old_c["foot_contact"],
    "foot_contact_forces": old_c["foot_contact_forces"],
  }

  ##
  # Rewards
  ##
  old_r = cfg.rewards
  cfg.rewards = {
    # Task.
    "track_height": RewardTermCfg(
      func=mdp.track_pelvis_height,
      weight=2.0,
      params={"command_name": "squat", "std": 0.1},
    ),
    "stay_in_place": RewardTermCfg(
      func=mdp.base_lin_vel_xy_exp,
      weight=1.0,
      params={"std": math.sqrt(0.1)},
    ),
    "no_turning": RewardTermCfg(
      func=mdp.base_yaw_rate_exp,
      weight=0.5,
      params={"std": math.sqrt(0.25)},
    ),
    # Posture / contacts.
    "body_orientation_l2": old_r["body_orientation_l2"],  # torso upright
    "joint_deviation": RewardTermCfg(
      func=mdp.joint_deviation_l2,
      weight=-0.5,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=(
            r".*_hip_roll_joint",
            r".*_hip_yaw_joint",
            r".*_ankle_roll_joint",
            r"waist_yaw_joint",
          ),
        )
      },
    ),
    "leg_symmetry": RewardTermCfg(
      func=mdp.leg_symmetry_l2,
      weight=-0.5,
      params={"joint_pairs": LEG_PAIRS},
    ),
    "feet_air": RewardTermCfg(
      func=mdp.feet_air,
      weight=-1.0,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip_always,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
      },
    ),
    "body_ang_vel": old_r["body_ang_vel"],
    "angular_momentum": old_r["angular_momentum"],
    # Smoothness / safety.
    "is_terminated": old_r["is_terminated"],
    "joint_acc_l2": old_r["joint_acc_l2"],
    "joint_pos_limits": old_r["joint_pos_limits"],
    "action_rate_l2": old_r["action_rate_l2"],
    "self_collisions": old_r["self_collisions"],
  }
  # Only the waist yaw joint exists; a deep squat needs some forward lean.
  cfg.rewards["body_orientation_l2"].weight = -0.5

  ##
  # Events: weaker pushes than walking (squatting has a smaller support margin).
  ##
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.3, 0.3),
      "y": (-0.3, 0.3),
      "z": (-0.2, 0.2),
      "roll": (-0.3, 0.3),
      "pitch": (-0.3, 0.3),
      "yaw": (-0.4, 0.4),
    }

  # No velocity curriculum (it refers to the "twist" command).
  cfg.curriculum = {}

  return cfg
