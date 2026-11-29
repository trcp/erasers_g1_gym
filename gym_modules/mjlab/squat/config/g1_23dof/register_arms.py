"""Registers the moving-arms fine-tune task (imported from __init__.py)."""

from mjlab.tasks.registry import register_mjlab_task
from gym_modules.mjlab.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs_upright_deep_robust_arms import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_env_cfg,
)
from .env_cfgs_upright_deep_robust_arms_v2 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_arms_v2_env_cfg,
)
from .env_cfgs_upright_deep_robust_arms_v3 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v3_env_cfg,
)
from .env_cfgs_upright_deep_robust_arms_v4 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg,
)
from .env_cfgs_upright_deep_robust_arms_v5 import (
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_env_cfg,
)
from .rl_cfg import unitree_g1_23dof_squat_ppo_runner_cfg


def unitree_g1_23dof_squat_upright_deep_robust_arms_ppo_runner_cfg():
  """Fine-tune of the robust policy: 2000 more iterations (5498 -> last save 7497)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms"
  cfg.max_iterations = 2000
  return cfg


# Stage 3: upright deep squat while the arms are moved externally (fine-tune from robust).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v2_ppo_runner_cfg():
  """v2: 1500 iterations (5498 -> last save 6997), more conservative PPO updates."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms_v2"
  cfg.max_iterations = 1500
  cfg.algorithm.desired_kl = 0.005  # was 0.01: smaller steps for a fine-tune
  cfg.algorithm.entropy_coef = 0.005  # was 0.01: do not push the action noise up
  return cfg


# Stage 3 v2: conservative moving-arms fine-tune from robust (see the v2 env cfg docstring).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V2",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_ppo_runner_cfg():
  """Ablation: robust PPO settings unchanged (short diagnostic runs)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms_v2_base"
  cfg.max_iterations = 1000
  return cfg


# Ablation: robust env + v2 arm motion only (no reward / PPO changes).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V2-Base",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v2_base_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v3_ppo_runner_cfg():
  """Stage 2: robust PPO settings, 1500 iterations (6497 -> last save 7996)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms_v3"
  cfg.max_iterations = 1500
  return cfg


# Stage 2: raise the arms higher and swing them (fine-tune from stage 1, Arms-V2-Base).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V3",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v3_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v3_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v4_ppo_runner_cfg():
  """Stage 3-A: robust PPO settings, 1500 iterations (7996 -> last save 9495)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms_v4"
  cfg.max_iterations = 1500
  return cfg


# Stage 3-A: overhead raises + coordinated / via-point / one-arm / stop-dead arm motion.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V4",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v4_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v4_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


def unitree_g1_23dof_squat_upright_deep_robust_arms_v5_ppo_runner_cfg():
  """Stage 3-B: robust PPO settings, 1000 iterations (8800 -> last save 9799)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_arms_v5"
  cfg.max_iterations = 1000
  return cfg


# Stage 3-B: v4 arm motion + arm physics randomization (payload, PD gains, friction, delay).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V5",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v5_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v5_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v5_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


# Stress evaluation only (arm physics beyond the v5 training ranges); never train on these.
from .env_cfgs_upright_deep_robust_arms_v5_stress import (  # noqa: E402
  STRESS_CASES,
  arms_v5_stress_env_cfg,
)

for _case in STRESS_CASES:
  register_mjlab_task(
    task_id=f"Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Arms-V5-Stress-{_case}",
    env_cfg=arms_v5_stress_env_cfg(_case),
    play_env_cfg=arms_v5_stress_env_cfg(_case, play=True),
    rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_arms_v5_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
