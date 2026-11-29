#!/usr/bin/env python3
"""Offline check of the arm goal poses against the body and the deploy-PC case (CPU only).

Lean-V5 stage 1. Draws arm poses the way ArmMotionAction does (same sampler, ranges,
elbow coupling) and tests them with MuJoCo collision geoms:

  arm geoms : {left,right}_{shoulder_yaw,elbow_yaw,hand}_collision
  targets   : torso, head, pelvis, backpack (box added with contacts here only),
              the other arm, legs (hips / thighs, legs straight: reported, not filtered)

Reports
  1. contact rate per mode (fixed / random / reach / swing / sync / via) and per target
  2. contact rate along rate-limited transitions between contact-free goals
     (same step / elbow-coupling rule as ArmMotionAction, 3.0 rad/s, 50 Hz)
  3. right / left hand reach (hand capsule centre in the torso_link frame)
and writes the contact-free random-mode poses to logs/arm_pose/<ranges>_<time>/bank.npz.

--save-bank PATH  also writes the goal bank used in training (ArmMotionActionCfg.goal_bank):
                  --bank-size random poses + --reach-bank-size reach poses (both checked).
--use-bank PATH   draws the goals like ArmMotionAction does with that bank, so section 1
                  shows what is left (swing / sync oscillations, one-arm, amp).

The robot model is the raw g1_23dof.xml (legs straight, waist 0, torso upright). The
arm pose relative to the torso does not depend on the legs, so torso / head / backpack /
other-arm contacts are exact for the collision geoms; leg contacts are only indicative.

Usage (from the repository root, CPU):
  CUDA_VISIBLE_DEVICES="" pixi run -e mjlab python -m tasks.mjlab_arm_pose_check --ranges v4     # baseline
  CUDA_VISIBLE_DEVICES="" pixi run -e mjlab python -m tasks.mjlab_arm_pose_check --ranges full
  CUDA_VISIBLE_DEVICES="" pixi run -e mjlab python -m tasks.mjlab_arm_pose_check --ranges full \
      --save-bank gym_modules/mjlab/squat/data/arm_bank_full.npz
  CUDA_VISIBLE_DEVICES="" pixi run -e mjlab python -m tasks.mjlab_arm_pose_check --ranges full \
      --use-bank gym_modules/mjlab/squat/data/arm_bank_full.npz
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import mujoco
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_arm_motion():
  """arm_motion.py by path (avoids importing the task package / registering tasks)."""
  path = os.path.join(ROOT, "gym_modules", "mjlab", "squat", "mdp", "arm_motion.py")
  spec = importlib.util.spec_from_file_location("arm_motion_offline", path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = mod
  spec.loader.exec_module(mod)
  return mod


am = load_arm_motion()

# Sim joint order j13..j22 (same as tasks/mjlab_adapt_arm_normalizer.py).
ARM_ORDER = [
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint",
]
ARM_DEFAULT = [0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0]

# Lean-V5 ranges live in arm_motion.py (ARM_*_FULL, ELBOW_COUPLING_FULL).
MODE_PROBS_FULL = (0.15, 0.15, 0.15, 0.15, 0.20, 0.20)  # reach 0.10 -> 0.15 (from sync)
MODE_PROBS_V4 = (0.15, 0.15, 0.10, 0.15, 0.25, 0.20)
SAMPLER_KW = dict(  # ARM_MOTION_V4 (env_cfgs_upright_deep_robust_arms_v4.py)
  other_delta=0.2, swing_amp=0.6,
  swing_joints=("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"),
  one_arm_prob=0.3, harmonic_frac=(0.0, 0.4), swing_amp_frac=(0.3, 1.0),
)
RANGES = {
  "v4": (am.ARM_RANDOM_RANGE_V4, am.ARM_REACH_RANGE_V4, am.ELBOW_COUPLING_V4, MODE_PROBS_V4),
  "full": (am.ARM_RANDOM_RANGE_FULL, am.ARM_REACH_RANGE_FULL, am.ELBOW_COUPLING_FULL, MODE_PROBS_FULL),
}
MODE_NAMES = ("fixed", "random", "reach", "swing", "sync", "via")

ARM_GEOMS = {
  "L": ("left_shoulder_yaw_collision", "left_elbow_yaw_collision", "left_hand_collision"),
  "R": ("right_shoulder_yaw_collision", "right_elbow_yaw_collision", "right_hand_collision"),
}
TARGETS = {
  "torso": ("torso_collision",),
  "head": ("head_collision",),
  "pelvis": ("pelvis_collision",),
  "backpack": ("backpack_collision",),
  "legs": ("left_hip_collision", "right_hip_collision", "left_thigh_collision", "right_thigh_collision"),
}
CATS = ("torso", "head", "pelvis", "backpack", "arm-arm", "legs")
FILTER_CATS = ("torso", "head", "pelvis", "backpack", "arm-arm")


class Checker:
  def __init__(self, xml, bp_pos, bp_half, margin, backpack=True):
    spec = mujoco.MjSpec.from_file(xml)
    if backpack:
      body = spec.body("torso_link").add_body(name="backpack", pos=list(bp_pos))
      body.add_geom(name="backpack_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(bp_half),
                    mass=1.0)
    m = spec.compile()
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    # left arm 1, right arm 2, targets 4: arm-target and left-right collide, nothing else.
    self.cat = {}
    for side, bit, other in (("L", 1, 2), ("R", 2, 1)):
      for n in ARM_GEOMS[side]:
        g = gid(n)
        m.geom_contype[g], m.geom_conaffinity[g], m.geom_margin[g] = bit, 4 | other, margin
        self.cat[g] = side
    for c, names in TARGETS.items():
      for n in names:
        g = gid(n)
        if g < 0:
          continue
        m.geom_contype[g], m.geom_conaffinity[g] = 4, 0
        self.cat[g] = c
    self.m, self.d = m, mujoco.MjData(m)
    self.qadr = np.array([m.joint(n).qposadr[0] for n in ARM_ORDER])
    self.d.qpos[:] = 0.0
    self.d.qpos[2], self.d.qpos[3] = 0.78, 1.0
    self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    self.hand = {s: gid(ARM_GEOMS[s][2]) for s in ("L", "R")}
    self.ignored = set()
    flags = self._contacts(np.array(ARM_DEFAULT), record=True)
    if self.ignored:
      print("[WARN] in contact at the default pose (pairs ignored):",
            sorted(self.ignored_names))

  def _contacts(self, q, record=False):
    d, m = self.d, self.m
    d.qpos[self.qadr] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    hit = set()
    for i in range(d.ncon):
      c = d.contact[i]
      a, b = int(c.geom[0]), int(c.geom[1])
      key = (min(a, b), max(a, b))
      if record:
        self.ignored.add(key)
        continue
      if key in self.ignored:
        continue
      ca, cb = self.cat.get(a), self.cat.get(b)
      if {ca, cb} == {"L", "R"}:
        hit.add("arm-arm")
      else:
        hit.add(cb if ca in ("L", "R") else ca)
    return hit

  @property
  def ignored_names(self):
    nm = lambda g: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g)
    return [(nm(a), nm(b)) for a, b in self.ignored]

  def check(self, poses):
    """poses (n, 10) -> bool array (n, len(CATS))."""
    out = np.zeros((len(poses), len(CATS)), dtype=bool)
    for k, q in enumerate(poses):
      hit = self._contacts(q)
      for j, c in enumerate(CATS):
        out[k, j] = c in hit
    return out

  def hand_pos(self, poses, side):
    """Hand capsule centre in the torso_link frame (n, 3) [m]."""
    out = np.zeros((len(poses), 3))
    d, m, g = self.d, self.m, self.hand[side]
    for k, q in enumerate(poses):
      d.qpos[self.qadr] = q
      mujoco.mj_kinematics(m, d)
      out[k] = d.xmat[self.torso].reshape(3, 3).T @ (d.geom_xpos[g] - d.xpos[self.torso])
    return out


def sample(ranges, mode_probs, n, amp, one_arm=True, bank=None):
  rr, reach, coup, _ = ranges
  kw = dict(SAMPLER_KW)
  if not one_arm:
    kw["one_arm_prob"] = 0.0
  g = am.sample_arm_pose_stats(ARM_ORDER, torch.tensor(ARM_DEFAULT), rr, reach, mode_probs, amp,
                               coupling=coup, n=n, bank=bank, **kw)
  return g.numpy().astype(np.float64)


def fmt_rates(flags):
  r = 100.0 * flags.mean(axis=0)
  anyf = 100.0 * flags[:, [CATS.index(c) for c in FILTER_CATS]].any(axis=1).mean()
  return f"{anyf:6.2f} | " + " ".join(f"{x:7.2f}" for x in r)


def transitions(chk, bank, n_tr, vmax, coupling, rng):
  """Rate-limited moves between contact-free goals (ArmMotionAction step rule)."""
  layout = am._Layout(ARM_ORDER)
  step = torch.full((1, 1), vmax * 0.02)
  bad_tr, n_steps, bad_steps, cats = 0, 0, 0, np.zeros(len(CATS))
  fidx = [CATS.index(c) for c in FILTER_CATS]
  for _ in range(n_tr):
    a, b = bank[rng.integers(len(bank), size=2)]
    t = torch.tensor(a, dtype=torch.float)[None]
    g = torch.tensor(b, dtype=torch.float)[None]
    hit_any = False
    for _k in range(400):
      t = am.step_with_coupling(t, g, step, layout, coupling)
      f = chk.check(t.numpy().astype(np.float64))[0]
      n_steps += 1
      if f[fidx].any():
        bad_steps += 1
        hit_any = True
      cats += f
      if float((t - g).abs().max()) < 1e-6:
        break
    bad_tr += hit_any
  return bad_tr / n_tr, bad_steps / max(n_steps, 1), 100.0 * cats / max(n_steps, 1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ranges", choices=tuple(RANGES), default="full")
  ap.add_argument("--xml", default=os.path.join(ROOT, "assets/robots/unitree_g1_mjlab/g1_23dof.xml"))
  ap.add_argument("--n", type=int, default=50_000, help="poses per mode")
  ap.add_argument("--bank-candidates", type=int, default=300_000)
  ap.add_argument("--transitions", type=int, default=2000)
  ap.add_argument("--amp", type=float, default=1.0)
  ap.add_argument("--vmax", type=float, default=3.0)
  ap.add_argument("--margin", type=float, default=0.01, help="clearance [m] counted as contact")
  ap.add_argument("--backpack-pos", type=float, nargs=3, default=[-0.13, 0.0, 0.21])
  ap.add_argument("--backpack-half", type=float, nargs=3, default=[0.03, 0.10, 0.15])
  ap.add_argument("--no-backpack", action="store_true")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out-dir", default=None)
  ap.add_argument("--use-bank", default=None, help="sample goals from this bank (section 1)")
  ap.add_argument("--save-bank", default=None, help="write the training goal bank here")
  ap.add_argument("--bank-size", type=int, default=60_000)
  ap.add_argument("--reach-bank-size", type=int, default=20_000)
  ap.add_argument("--force", action="store_true", help="overwrite --save-bank")
  args = ap.parse_args()

  if args.save_bank and os.path.exists(args.save_bank) and not args.force:
    raise SystemExit(f"{args.save_bank} exists (use --force)")
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  ranges = RANGES[args.ranges]
  out = args.out_dir or os.path.join("logs", "arm_pose", f"{args.ranges}_{time.strftime('%m%d_%H%M')}")
  os.makedirs(out, exist_ok=True)
  chk = Checker(args.xml, args.backpack_pos, args.backpack_half, args.margin, not args.no_backpack)
  t0 = time.time()
  print(f"ranges {args.ranges}, amp {args.amp}, margin {args.margin} m, backpack "
        f"{'off' if args.no_backpack else f'{args.backpack_pos} half {args.backpack_half}'}")
  print(f"mode probs {ranges[3]}, coupling {ranges[2]}")
  use_bank = am.load_goal_bank(args.use_bank, ARM_ORDER) if args.use_bank else None
  if use_bank is not None:
    print(f"goals from bank {args.use_bank} (random {len(use_bank['random'])}, reach "
          f"{0 if use_bank['reach'] is None else len(use_bank['reach'])})")
  print("\n1. contact rate [%] of goal poses (any = torso/head/pelvis/backpack/arm-arm; legs only reported)")
  print(f"{'mode':8s} {'any':>6s} | " + " ".join(f"{c:>7s}" for c in CATS))
  allf, allw = [], []
  for i, name in enumerate(MODE_NAMES):
    if ranges[3][i] <= 0.0:
      continue
    probs = [0.0] * len(MODE_NAMES)
    probs[i] = 1.0
    f = chk.check(sample(ranges, probs, args.n, args.amp, bank=use_bank))
    allf.append(f)
    allw.append(np.full(len(f), ranges[3][i]))
    print(f"{name:8s} {fmt_rates(f)}")
  f, w = np.concatenate(allf), np.concatenate(allw)
  wr = 100.0 * (f * w[:, None]).sum(0) / w.sum()
  fidx = [CATS.index(c) for c in FILTER_CATS]
  wany = 100.0 * (f[:, fidx].any(1) * w).sum() / w.sum()
  print(f"{'weighted':8s} {wany:6.2f} | " + " ".join(f"{x:7.2f}" for x in wr))

  print(f"\n2. bank: random-mode poses (both arms, no one-arm), {args.bank_candidates} candidates")
  probs = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
  cand = sample(ranges, probs, args.bank_candidates, 1.0, one_arm=False)
  fc = chk.check(cand)
  ok = ~fc[:, fidx].any(1)
  bank = cand[ok]
  print(f"kept {ok.sum()} / {len(cand)} ({100.0 * ok.mean():.1f} %)")
  lo, hi = bank.min(0), bank.max(0)
  for j, nm in enumerate(ARM_ORDER):
    rr = ranges[0][nm]
    print(f"  {nm:28s} box [{rr[0]:+.2f}, {rr[1]:+.2f}]  kept [{lo[j]:+.2f}, {hi[j]:+.2f}]  "
          f"mean {bank[:, j].mean():+.3f} std {bank[:, j].std():.3f}")

  bad_tr, bad_st, cats = transitions(chk, bank, args.transitions, args.vmax, ranges[2], rng)
  print(f"\n3. transitions between bank poses ({args.transitions}, {args.vmax} rad/s): "
        f"{100 * bad_tr:.1f} % touch something on the way, {100 * bad_st:.2f} % of the steps")
  print("   per target [% of steps]: " + " ".join(f"{c} {x:.2f}" for c, x in zip(CATS, cats)))

  hr, hl = chk.hand_pos(bank, "R"), chk.hand_pos(bank, "L")
  print("\n4. hand centre in the torso_link frame [m] (bank poses), percentiles 1 / 50 / 99")
  for side, h in (("right", hr), ("left", hl)):
    for k, ax in enumerate(("x fwd", "y left", "z up")):
      p = np.percentile(h[:, k], [1, 50, 99])
      print(f"  {side:5s} {ax:6s} {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}")
  if args.save_bank:
    rng2 = np.random.default_rng(args.seed + 1)
    rb = bank[rng2.choice(len(bank), size=min(args.bank_size, len(bank)), replace=False)]
    rc = sample(ranges, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 3 * args.reach_bank_size, 1.0, one_arm=False)
    rc = rc[~chk.check(rc)[:, fidx].any(1)][: args.reach_bank_size]
    os.makedirs(os.path.dirname(os.path.abspath(args.save_bank)), exist_ok=True)
    np.savez_compressed(args.save_bank, poses=rb.astype(np.float32), reach=rc.astype(np.float32),
                        names=np.array(ARM_ORDER), ranges=args.ranges, margin=args.margin,
                        backpack_pos=np.array(args.backpack_pos), backpack_half=np.array(args.backpack_half),
                        seed=args.seed)
    print(f"saved goal bank {args.save_bank}: random {len(rb)}, reach {len(rc)}")
  np.savez_compressed(os.path.join(out, "bank.npz"), poses=bank.astype(np.float32),
                      names=np.array(ARM_ORDER), hand_right=hr.astype(np.float32),
                      hand_left=hl.astype(np.float32), ranges=args.ranges, margin=args.margin)
  print(f"\nsaved {out}/bank.npz ({len(bank)} poses)  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
  main()
