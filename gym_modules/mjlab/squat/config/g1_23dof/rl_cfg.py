"""RL configuration for the Unitree G1-23DOF squat task."""

from gym_modules.mjlab.velocity.config.g1_23dof.rl_cfg import unitree_g1_23dof_ppo_runner_cfg


def unitree_g1_23dof_squat_ppo_runner_cfg():
  cfg = unitree_g1_23dof_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat"
  cfg.max_iterations = 3001
  cfg.save_interval = 100
  # All squat stages log to the same W&B project (the mjlab default is "mjlab").
  cfg.wandb_project = "g1_mjlab"
  return cfg


def unitree_g1_23dof_squat_upright_ppo_runner_cfg():
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright"
  return cfg


def unitree_g1_23dof_squat_upright_deep_ppo_runner_cfg():
  """Fine-tune of the upright policy: 1500 more iterations (resume continues the count)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep"
  cfg.max_iterations = 1500
  return cfg


def unitree_g1_23dof_squat_upright_deep_robust_ppo_runner_cfg():
  """Fine-tune of the upright-deep policy: 1000 more iterations (resume continues the count)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust"
  cfg.max_iterations = 1000
  return cfg
