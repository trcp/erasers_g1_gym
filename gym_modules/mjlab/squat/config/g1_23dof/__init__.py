from mjlab.tasks.registry import register_mjlab_task
from gym_modules.mjlab.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_g1_23dof_squat_env_cfg
from .env_cfgs_upright import unitree_g1_23dof_squat_upright_env_cfg
from .env_cfgs_upright_deep import unitree_g1_23dof_squat_upright_deep_env_cfg
from .env_cfgs_upright_deep_robust import unitree_g1_23dof_squat_upright_deep_robust_env_cfg
from .rl_cfg import (
  unitree_g1_23dof_squat_ppo_runner_cfg,
  unitree_g1_23dof_squat_upright_deep_ppo_runner_cfg,
  unitree_g1_23dof_squat_upright_deep_robust_ppo_runner_cfg,
  unitree_g1_23dof_squat_upright_ppo_runner_cfg,
)

from . import register_arms  # noqa: F401  (Stage 3: moving arms)
from . import register_lean  # noqa: F401  (torso forward lean)

# VelocityOnPolicyRunner only adds ONNX export on save; it is task-agnostic.
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat",
  env_cfg=unitree_g1_23dof_squat_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 2: torso upright + feet flat (logs: logs/rsl_rl/g1_23dof_squat_upright).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright",
  env_cfg=unitree_g1_23dof_squat_upright_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 2b: upright + deeper (fine-tune from the upright checkpoint).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep",
  env_cfg=unitree_g1_23dof_squat_upright_deep_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Stage 2c: upright + deep + robust to fast / instant commands (fine-tune from upright-deep).
register_mjlab_task(
  task_id="Unitree-G1-23Dof-Squat-Upright-Deep-Robust",
  env_cfg=unitree_g1_23dof_squat_upright_deep_robust_env_cfg(),
  play_env_cfg=unitree_g1_23dof_squat_upright_deep_robust_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_squat_upright_deep_robust_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
