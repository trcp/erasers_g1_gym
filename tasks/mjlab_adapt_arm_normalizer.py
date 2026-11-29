"""Rewrite the arm joint-position entries of the observation normalizer in a checkpoint.

The squat policies up to upright-deep-robust only saw the arms at the default pose, so
the running std of the arm joint_pos_rel entries is ~0.01-0.03 rad. With moving arms
(0.5 rad) those inputs would be 15-50 sigma and break the policy. This script sets the
arm entries (actor and critic, indices 20-29) to the distribution of the ArmMotionAction
goals. The shared sample count is kept by default (v2): lowering it (v1, --count 1e7)
let ALL statistics, legs included, drift during the fine-tune.

Only joint_pos is rewritten: joint_vel std is ~0.9 already (dominated by the +-1.5
uniform observation noise), which covers arm speeds up to 1.5 rad/s.

Also resets the env step counter (infos.env_state.common_step_counter) to --step-counter
(default 0), same as adapt_lean_input.py. mjlab restores it on resume, so without the reset
every curriculum keyed on common_step_counter (arm amp/speed stages, lean_max_stages,
backpack/push stages) would start already at its last stage.

Writes a NEW checkpoint; the source is never modified.

Usage (from the repository root):
  pixi run -e mjlab python -m tasks.mjlab_adapt_arm_normalizer \
    --src logs/rsl_rl/g1_23dof_squat_upright_deep_robust/2026-10-27_16-09-01/model_5498.pt \
    --dst logs/rsl_rl/g1_23dof_squat_upright_deep_robust_arms_v2/0000_init_robust/model_5498.pt \
    --ranges v2

Lean-V5 (full ranges + contact-free goal bank, see tasks/mjlab_arm_pose_check.py):
  pixi run -e mjlab python -m tasks.mjlab_adapt_arm_normalizer --ranges full --amp 1.0 \
    --src <Lean-V4 run>/model_14796.pt --dst <lean_v5>/0000_init_v4/model_14796.pt
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_modules.mjlab.squat.mdp.arm_motion import (  # noqa: E402
  ARM_RANDOM_RANGE,
  ARM_RANDOM_RANGE_V2,
  ARM_REACH_RANGE,
  ARM_REACH_RANGE_V2,
  ARM_RANDOM_RANGE_V3,
  ARM_REACH_RANGE_V3,
  ELBOW_COUPLING_V3,
  ARM_RANDOM_RANGE_V4,
  ARM_REACH_RANGE_V4,
  ELBOW_COUPLING_V4,
  ARM_RANDOM_RANGE_FULL,
  ARM_REACH_RANGE_FULL,
  ELBOW_COUPLING_FULL,
  load_goal_bank,
  arm_tables,
  sample_arm_pose_stats,
  sample_arm_goals,
)

# Sim joint order j13..j22 (joint_ids_map 15..19, 22..26). Consistent with the stored
# normalizer means: shoulder_pitch j13/j18 ~ -0.035 (gravity sag), elbows j16/j21 ~ +0.025.
ARM_ORDER = [
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
]
ARM_DEFAULT = {
  "left_shoulder_pitch_joint": 0.35,
  "left_shoulder_roll_joint": 0.18,
  "left_shoulder_yaw_joint": 0.0,
  "left_elbow_joint": 0.87,
  "left_wrist_roll_joint": 0.0,
  "right_shoulder_pitch_joint": 0.35,
  "right_shoulder_roll_joint": -0.18,
  "right_shoulder_yaw_joint": 0.0,
  "right_elbow_joint": 0.87,
  "right_wrist_roll_joint": 0.0,
}
POS_START = 7 + 13  # joint_pos_rel starts at 7 (ang vel 3, gravity 3, cmd 1); arms j13..


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--dst", required=True)
  ap.add_argument("--amp", type=float, default=0.5, help="arm amplitude the stats assume")
  ap.add_argument("--mode-probs", type=float, nargs="+", default=None,
                  help="(fixed, random, reach); default: v1 0.2 0.5 0.3 / v2 0.3 0.4 0.3")
  ap.add_argument("--count", type=float, default=None,
                  help="lower the normalizer sample count to this (default: keep; v1 used 1e7)")
  ap.add_argument("--ranges", choices=("v1", "v2", "v3", "v4", "full"), default="v2", help="arm range set")
  ap.add_argument("--bank", default="gym_modules/mjlab/squat/data/arm_bank_full.npz",
                  help="--ranges full: contact-free goal bank (relative to the repository root)")
  ap.add_argument("--std-min", type=float, default=0.05)
  ap.add_argument("--step-counter", type=int, default=0,
                  help="env common_step_counter stored in the new checkpoint (curricula start from it)")
  ap.add_argument("--force", action="store_true", help="overwrite --dst if it exists")
  args = ap.parse_args()

  if os.path.abspath(args.src) == os.path.abspath(args.dst):
    raise SystemExit("--dst must differ from --src")
  if os.path.exists(args.dst) and not args.force:
    raise SystemExit(f"{args.dst} exists (use --force)")

  # Distribution of the goal poses (relative to default), same sampler as training.
  n = 200_000
  default = torch.tensor([ARM_DEFAULT[j] for j in ARM_ORDER]).expand(n, -1).clone()
  if args.ranges == "full":
    # Lean-V5: like v4 (sync / via / one-arm), full box, goals and centres from the bank.
    probs = tuple(args.mode_probs) if args.mode_probs is not None else (0.15, 0.15, 0.15, 0.15, 0.20, 0.20)
    bank = load_goal_bank(args.bank, ARM_ORDER)
    print(f"ranges full, mode probs {probs}, amp {args.amp}, bank {args.bank} "
          f"(random {len(bank['random'])}, reach {0 if bank['reach'] is None else len(bank['reach'])})")
    rel = sample_arm_pose_stats(
      ARM_ORDER, default[0], ARM_RANDOM_RANGE_FULL, ARM_REACH_RANGE_FULL, probs, args.amp,
      swing_amp=0.6,
      swing_joints=("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"),
      coupling=ELBOW_COUPLING_FULL, n=n, one_arm_prob=0.3, harmonic_frac=(0.0, 0.4),
      swing_amp_frac=(0.3, 1.0), bank=bank,
    ) - default
  elif args.ranges == "v4":
    # Same sampler as ArmMotionAction v4 (sync / via / one-arm, pitch + roll coupling).
    probs = tuple(args.mode_probs) if args.mode_probs is not None else (0.15, 0.15, 0.10, 0.15, 0.25, 0.20)
    print(f"ranges v4, mode probs {probs}, amp {args.amp}, swing 0.6 rad (all joints), one-arm 0.3")
    rel = sample_arm_pose_stats(
      ARM_ORDER, default[0], ARM_RANDOM_RANGE_V4, ARM_REACH_RANGE_V4, probs, args.amp,
      swing_amp=0.6,
      swing_joints=("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"),
      coupling=ELBOW_COUPLING_V4, n=n, one_arm_prob=0.3, harmonic_frac=(0.0, 0.4),
      swing_amp_frac=(0.3, 1.0),
    ) - default
  elif args.ranges == "v3":
    # Same sampler as ArmMotionAction v3 (swing mode + elbow coupling).
    probs = tuple(args.mode_probs) if args.mode_probs is not None else (0.2, 0.3, 0.2, 0.3)
    print(f"ranges v3, mode probs {probs}, amp {args.amp}, swing 0.6 rad, elbow coupling")
    rel = sample_arm_pose_stats(
      ARM_ORDER, default[0], ARM_RANDOM_RANGE_V3, ARM_REACH_RANGE_V3, probs, args.amp,
      swing_amp=0.6, swing_joints=("shoulder_pitch", "shoulder_roll", "elbow"),
      coupling=ELBOW_COUPLING_V3, n=n,
    ) - default
  else:
    if args.ranges == "v2":
      rand_r, reach_r, probs = ARM_RANDOM_RANGE_V2, ARM_REACH_RANGE_V2, (0.3, 0.4, 0.3)
    else:
      rand_r, reach_r, probs = ARM_RANDOM_RANGE, ARM_REACH_RANGE, (0.2, 0.5, 0.3)
    if args.mode_probs is not None:
      probs = tuple(args.mode_probs)
    print(f"ranges {args.ranges}, mode probs {probs}, amp {args.amp}")
    tables = arm_tables(ARM_ORDER, rand_r, reach_r)
    mode = torch.multinomial(torch.tensor(probs), n, replacement=True)
    rel = sample_arm_goals(mode, default, tables, 0.2, args.amp) - default
  mean = rel.mean(dim=0)
  std = rel.std(dim=0).clamp(min=args.std_min)

  ck = torch.load(args.src, map_location="cpu", weights_only=False)
  sl = slice(POS_START, POS_START + len(ARM_ORDER))
  for key in ("actor_state_dict", "critic_state_dict"):
    sd = ck[key]
    m, v, s = (sd[f"obs_normalizer.{k}"] for k in ("_mean", "_var", "_std"))
    c = sd["obs_normalizer.count"]
    new_c = float(c) if args.count is None else min(float(c), args.count)
    print(f"== {key}  count {float(c):.3g} -> {new_c:.3g}")
    for j, name in enumerate(ARM_ORDER):
      i = POS_START + j
      print(
        f"  [{i}] {name:28s} mean {float(m[0, i]):+.4f} -> {float(mean[j]):+.4f}"
        f"   std {float(s[0, i]):.4f} -> {float(std[j]):.4f}"
      )
    m[0, sl] = mean
    v[0, sl] = std**2
    s[0, sl] = std
    c.fill_(new_c)

  env_state = (ck.get("infos") or {}).get("env_state")
  if isinstance(env_state, dict) and "common_step_counter" in env_state:
    print(f"common_step_counter {env_state['common_step_counter']} -> {args.step_counter}")
    env_state["common_step_counter"] = args.step_counter
  else:
    print("[WARN] no infos.env_state.common_step_counter in the checkpoint (left as is)")

  os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
  torch.save(ck, args.dst)
  print("saved", args.dst)


if __name__ == "__main__":
  main()
