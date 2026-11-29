"""Stress-evaluation envs for the moving-arms policies (EVALUATION ONLY, do not train).

Same arm motion as v5 (v4 envelope, amplitude 1.0, 3.0 rad/s), with arm physics pushed
beyond the v5 training ranges (payload 0-0.5 kg, kp/kd x0.8-1.2, friction 0-0.3 Nm,
delay 0-20 ms), to see whether the v5 arm-DR fine-tune is more robust than 8800.

  Payload : 1.4-1.5 kg on each hand                       (others off)
  Delay   : arm delay 6-8 physics steps = 30-40 ms        (others off)
  Soft    : arm kp, kd x0.5-0.6 (arms lag / sag)          (others off)
  All     : payload 0.8-1.0 kg, kp/kd x0.6-1.4, friction 0.3-0.5 Nm, delay 4-8 steps

Ranges are kept with low < high (uniform samplers may reject an empty range).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .env_cfgs_upright_deep_robust_arms_v5 import (
  apply_arm_dr,
  unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg,
)

STRESS_CASES = {
  "Payload": dict(payload=(1.4, 1.5), kp=None, kd=None, friction=None, lag=None),
  "Delay": dict(payload=None, kp=None, kd=None, friction=None, lag=(6, 8)),
  "Soft": dict(payload=None, kp=(0.5, 0.6), kd=(0.5, 0.6), friction=None, lag=None),
  "All": dict(payload=(0.8, 1.0), kp=(0.6, 1.4), kd=(0.6, 1.4), friction=(0.3, 0.5), lag=(4, 8)),
}


def arms_v5_stress_env_cfg(case: str, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_23dof_squat_upright_deep_robust_arms_v5_base_env_cfg(play=play)
  apply_arm_dr(cfg, **STRESS_CASES[case])
  print(f"[arms v5 stress] {case}: {STRESS_CASES[case]}")
  return cfg
