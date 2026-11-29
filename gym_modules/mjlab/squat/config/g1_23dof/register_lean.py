"""Registers the torso-lean tasks (imported from __init__.py)."""

from mjlab.tasks.registry import register_mjlab_task
from gym_modules.mjlab.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs_upright_deep_robust_lean_v1 import (
  unitree_g1_23dof_squat_upright_deep_robust_lean_v1_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v1_fixed_env_cfg,
)
from .rl_cfg import unitree_g1_23dof_squat_ppo_runner_cfg


def unitree_g1_23dof_squat_upright_deep_robust_lean_v1_ppo_runner_cfg():
  """Lean-V1: robust PPO settings, 1500 iterations (8800 -> last save 10299)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_lean_v1"
  cfg.max_iterations = 1500
  return cfg


# Lean-V1: commanded torso forward lean 0-30 deg on top of the Arms-V4 policy.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V1",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Evaluation only: arms held at the default pose + lean (never train on this).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V1-Fixed",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_fixed_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_fixed_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


from .env_cfgs_upright_deep_robust_lean_v2 import (  # noqa: E402
  unitree_g1_23dof_squat_upright_deep_robust_lean_v2_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v2_fixed_env_cfg,
)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v2_ppo_runner_cfg():
  """Lean-V2: robust PPO settings, 1500 iterations (10299 -> last save 11798)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_lean_v2"
  cfg.max_iterations = 1500
  return cfg


# Lean-V2: commanded torso forward lean 0-45 deg (fine-tune of Lean-V1 model_10299).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V2",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Evaluation only: arms held at the default pose + lean 0-45 deg (never train on this).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V2-Fixed",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_fixed_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_fixed_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


from .env_cfgs_upright_deep_robust_lean_v3 import (  # noqa: E402
  unitree_g1_23dof_squat_upright_deep_robust_lean_v3_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v3_fixed_env_cfg,
)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v3_ppo_runner_cfg():
  """Lean-V3: robust PPO settings, 1500 iterations (11798 -> last save 13297)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_lean_v3"
  cfg.max_iterations = 1500
  return cfg


# Lean-V3: Lean-V2 + deploy-PC backpack (1.5-3.5 kg on the back) + stronger pushes.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V3",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Evaluation only: arms held at the default pose + lean + backpack (never train on this).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V3-Fixed",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_fixed_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_fixed_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


from .env_cfgs_upright_deep_robust_lean_v4 import (  # noqa: E402
  unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg,
)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v4_ppo_runner_cfg():
  """Lean-V4: robust PPO settings, 1500 iterations (13297 -> last save 14796)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_lean_v4"
  cfg.max_iterations = 1500
  return cfg


# Lean-V4: Lean-V3 with and without the deploy PC (25 % ~0 kg, else 0.5-3.5 kg).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V4",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Evaluation only: arms held at the default pose + lean + backpack mix.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V4-Fixed",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_fixed_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v4_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


from .env_cfgs_upright_deep_robust_lean_v5 import (  # noqa: E402
  unitree_g1_23dof_squat_upright_deep_robust_lean_v5_env_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_lean_v5_fixed_env_cfg,
)


def unitree_g1_23dof_squat_upright_deep_robust_lean_v5_ppo_runner_cfg():
  """Lean-V5: robust PPO settings, 1500 iterations (14796 -> last save 16295)."""
  cfg = unitree_g1_23dof_squat_ppo_runner_cfg()
  cfg.experiment_name = "g1_23dof_squat_upright_deep_robust_lean_v5"
  cfg.max_iterations = 1500
  return cfg


# Lean-V5: Lean-V4 + arm motion near the joint limits, goals from the contact-free bank.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Evaluation only: arms held at the default pose + lean + backpack mix (= Lean-V4-Fixed).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5-Fixed",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_fixed_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_fixed_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_lean_v5_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
