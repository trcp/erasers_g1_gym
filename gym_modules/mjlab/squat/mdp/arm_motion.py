"""Action term that moves the arms along random target trajectories (0-dimensional).

The policy does not control the arms. This term plays the role of the future
upper-body controller (IK / VLA): it sends rate-limited joint targets to the arm PD
actuators, so the squat policy learns to keep its balance while the arms move.

Every 1-3 s ("segment") each environment draws a new motion with one of these modes:
  0 fixed  : default pose (keeps the old behaviour in the data)
  1 random : every arm joint uniform in ``random_range``, then hold
  2 reach  : right arm forward / down in ``reach_range``, left arm near default
  3 swing  : oscillate around a random centre, independent phase per joint (v3)
  4 sync   : coordinated swing of both arms (mirrored): in phase, anti phase, or one
             arm only; two harmonics (v4)
  5 via    : chain of random goals every ``via_dt`` s without stopping (v4)
The commanded target moves toward the goal at a random speed [rad/s] (per-joint clamp).
The deployed upper-body controller must stay inside the same ranges and speed.

Goals are scaled toward the default pose by ``amp`` (0-1). ``amp_stages`` /
``speed_stages`` raise the amplitude / max speed with the env step counter
(iterations x num_steps_per_env), counted from the start of the run.

Optional extras (v4): ``one_arm_prob`` (random / via move one arm only),
``freeze_prob`` (stop dead in the middle of a segment), and the elbow coupling, which
keeps a raised arm (forward via pitch and / or sideways via roll) nearly straight so
the hand never comes to the face / head. The coupling holds at EVERY step, not only at
the goals (joints are held back, never jumped, so the speed limit is kept).

Optional (Lean-V5): ``goal_bank`` = .npz of contact-free poses (tasks/mjlab_arm_pose_check.py
--save-bank). Random / via goals, the swing / sync centres and (if present) the reach goals
are then drawn from the bank instead of the box, so they never put an arm on the torso,
head, pelvis, the deploy-PC case or the other arm. The box still clamps every goal.

Configs written for v1-v3 behave as before (unused features default to off).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = [
  "ArmMotionAction",
  "ArmMotionActionCfg",
  "ARM_RANDOM_RANGE",
  "ARM_REACH_RANGE",
  "ARM_RANDOM_RANGE_V2",
  "ARM_REACH_RANGE_V2",
  "ARM_RANDOM_RANGE_V3",
  "ARM_REACH_RANGE_V3",
  "ELBOW_COUPLING_V3",
  "ARM_RANDOM_RANGE_V4",
  "ARM_REACH_RANGE_V4",
  "ELBOW_COUPLING_V4",
  "ARM_RANDOM_RANGE_FULL",
  "ARM_REACH_RANGE_FULL",
  "ELBOW_COUPLING_FULL",
  "load_goal_bank",
  "arm_tables",
  "sample_arm_goals",
  "couple_elbow",
  "sample_arm_pose_stats",
]

# Absolute joint angles [rad]. XML limits: shoulder_pitch -3.09..2.67,
# shoulder_roll L -1.59..2.25 / R -2.25..1.59 (outward: L +, R -), shoulder_yaw +-2.62,
# elbow -1.05..2.09, wrist_roll +-1.97. Default: pitch 0.35, roll +-0.18, elbow 0.87.
ARM_RANDOM_RANGE: dict[str, tuple[float, float]] = {
  "left_shoulder_pitch_joint": (-1.6, 0.8),
  "left_shoulder_roll_joint": (0.0, 0.8),
  "left_shoulder_yaw_joint": (-0.6, 0.6),
  "left_elbow_joint": (-0.2, 1.6),
  "left_wrist_roll_joint": (-1.0, 1.0),
  "right_shoulder_pitch_joint": (-1.6, 0.8),
  "right_shoulder_roll_joint": (-0.8, 0.0),
  "right_shoulder_yaw_joint": (-0.6, 0.6),
  "right_elbow_joint": (-0.2, 1.6),
  "right_wrist_roll_joint": (-1.0, 1.0),
}
# Right arm reaching forward / down (laundry). Joints not listed stay near default.
ARM_REACH_RANGE: dict[str, tuple[float, float]] = {
  "right_shoulder_pitch_joint": (-1.6, -0.3),
  "right_shoulder_roll_joint": (-0.4, 0.0),
  "right_shoulder_yaw_joint": (-0.3, 0.3),
  "right_elbow_joint": (-0.2, 0.8),
  "right_wrist_roll_joint": (-0.5, 0.5),
}

# v2: no hand-to-face poses (forward raise up to shoulder height, less elbow flexion,
# less cross-body yaw). The deployed IK must respect the same box.
ARM_RANDOM_RANGE_V2: dict[str, tuple[float, float]] = {
  "left_shoulder_pitch_joint": (-1.2, 0.8),
  "left_shoulder_roll_joint": (0.0, 0.8),
  "left_shoulder_yaw_joint": (-0.4, 0.4),
  "left_elbow_joint": (-0.2, 1.3),
  "left_wrist_roll_joint": (-1.0, 1.0),
  "right_shoulder_pitch_joint": (-1.2, 0.8),
  "right_shoulder_roll_joint": (-0.8, 0.0),
  "right_shoulder_yaw_joint": (-0.4, 0.4),
  "right_elbow_joint": (-0.2, 1.3),
  "right_wrist_roll_joint": (-1.0, 1.0),
}
ARM_REACH_RANGE_V2: dict[str, tuple[float, float]] = {
  "right_shoulder_pitch_joint": (-1.2, -0.3),
  "right_shoulder_roll_joint": (-0.4, 0.0),
  "right_shoulder_yaw_joint": (-0.3, 0.3),
  "right_elbow_joint": (-0.2, 0.8),
  "right_wrist_roll_joint": (-0.5, 0.5),
}

# v3: raise the arms higher (forward ~45 deg above horizontal, sideways to horizontal)
# and swing them. Hand-to-face is prevented by ELBOW_COUPLING_V3, not by the box.
ARM_RANDOM_RANGE_V3: dict[str, tuple[float, float]] = {
  "left_shoulder_pitch_joint": (-2.4, 0.8),
  "left_shoulder_roll_joint": (0.0, 1.5),
  "left_shoulder_yaw_joint": (-0.5, 0.5),
  "left_elbow_joint": (-0.2, 1.4),
  "left_wrist_roll_joint": (-1.0, 1.0),
  "right_shoulder_pitch_joint": (-2.4, 0.8),
  "right_shoulder_roll_joint": (-1.5, 0.0),
  "right_shoulder_yaw_joint": (-0.5, 0.5),
  "right_elbow_joint": (-0.2, 1.4),
  "right_wrist_roll_joint": (-1.0, 1.0),
}
ARM_REACH_RANGE_V3: dict[str, tuple[float, float]] = dict(ARM_REACH_RANGE_V2)
# (pitch_hi, elbow_max_hi, pitch_lo, elbow_max_lo): elbow <= 1.3 while pitch >= -1.0,
# linearly down to elbow <= 0.3 at pitch -2.4 (arm raised high -> nearly straight).
ELBOW_COUPLING_V3: tuple[float, float, float, float] = (-1.0, 1.3, -2.4, 0.3)

# v4: overhead allowed (forward raise to pitch -2.9 ~ 165 deg from hanging, sideways
# raise to roll +-2.0 ~ 115 deg), more yaw / wrist. The coupling now also looks at the
# sideways raise: in v3, pitch + roll together could put a bent arm next to the head.
ARM_RANDOM_RANGE_V4: dict[str, tuple[float, float]] = {
  "left_shoulder_pitch_joint": (-2.9, 0.8),
  "left_shoulder_roll_joint": (0.0, 2.0),
  "left_shoulder_yaw_joint": (-0.6, 0.6),
  "left_elbow_joint": (-0.2, 1.4),
  "left_wrist_roll_joint": (-1.2, 1.2),
  "right_shoulder_pitch_joint": (-2.9, 0.8),
  "right_shoulder_roll_joint": (-2.0, 0.0),
  "right_shoulder_yaw_joint": (-0.6, 0.6),
  "right_elbow_joint": (-0.2, 1.4),
  "right_wrist_roll_joint": (-1.2, 1.2),
}
ARM_REACH_RANGE_V4: dict[str, tuple[float, float]] = dict(ARM_REACH_RANGE_V2)
# (pitch_hi, pitch_lo, roll_out_lo, roll_out_hi, elbow_max_hi, elbow_max_lo):
# raise = max(forward raise from pitch -1.0 -> -2.9, outward roll 1.0 -> 2.0) in [0, 1];
# elbow <= 1.3 - 1.0 * raise (fully raised -> elbow <= 0.3, nearly straight).
ELBOW_COUPLING_V4: tuple[float, ...] = (-1.0, -2.9, 1.0, 2.0, 1.3, 0.3)

# full (Lean-V5): close to the XML limits (~0.1 rad margin). The box alone puts ~22 % of the
# random goals on the torso / head / case / other arm (arm_pose_check.py, 1 cm clearance);
# use it with ``goal_bank`` (contact-free poses drawn from this box with ELBOW_COUPLING_FULL).
ARM_RANDOM_RANGE_FULL: dict[str, tuple[float, float]] = {
  "left_shoulder_pitch_joint": (-3.0, 0.8),
  "left_shoulder_roll_joint": (-0.3, 2.15),
  "left_shoulder_yaw_joint": (-1.5, 1.5),
  "left_elbow_joint": (-0.9, 1.9),
  "left_wrist_roll_joint": (-1.85, 1.85),
  "right_shoulder_pitch_joint": (-3.0, 0.8),
  "right_shoulder_roll_joint": (-2.15, 0.3),
  "right_shoulder_yaw_joint": (-1.5, 1.5),
  "right_elbow_joint": (-0.9, 1.9),
  "right_wrist_roll_joint": (-1.85, 1.85),
}
# Right arm forward / down (laundry), wider than v2-v4.
ARM_REACH_RANGE_FULL: dict[str, tuple[float, float]] = {
  "right_shoulder_pitch_joint": (-1.8, -0.2),
  "right_shoulder_roll_joint": (-0.6, 0.2),
  "right_shoulder_yaw_joint": (-0.8, 0.8),
  "right_elbow_joint": (-0.6, 1.2),
  "right_wrist_roll_joint": (-1.0, 1.0),
}
ELBOW_COUPLING_FULL: tuple[float, ...] = (-1.0, -3.0, 1.0, 2.15, 1.9, 0.3)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
  os.path.abspath(__file__))))))  # repository root (erasers_g1_gym/)


def load_goal_bank(path, names, device="cpu"):
  """{"random": (N, J), "reach": (M, J) or None} in the order of ``names``.

  ``path`` may be relative to the repository root. The bank stores its own joint names.
  """
  import numpy as np

  p = path if os.path.isabs(path) else os.path.join(_ROOT, path)
  z = np.load(p)
  bank_names = [str(n) for n in z["names"]]
  missing = [n for n in names if n not in bank_names]
  if missing:
    raise KeyError(f"goal bank {p} has no joints {missing}")
  idx = [bank_names.index(n) for n in names]
  out = {"random": torch.as_tensor(z["poses"][:, idx], dtype=torch.float, device=device)}
  out["reach"] = (
    torch.as_tensor(z["reach"][:, idx], dtype=torch.float, device=device) if "reach" in z else None
  )
  return out


MODE_FIXED, MODE_RANDOM, MODE_REACH, MODE_SWING, MODE_SYNC, MODE_VIA = 0, 1, 2, 3, 4, 5
N_MODES = 6
# sync patterns
PAT_IN, PAT_ANTI, PAT_LEFT, PAT_RIGHT = 0, 1, 2, 3


def _norm_coupling(c):
  """-> (p_hi, p_lo, r_lo, r_hi, e_hi, e_lo) with r_lo None when roll is not used."""
  if c is None:
    return None
  if len(c) == 4:  # v3: (p_hi, e_hi, p_lo, e_lo)
    p_hi, e_hi, p_lo, e_lo = c
    return (p_hi, p_lo, None, None, e_hi, e_lo)
  return tuple(c)


def arm_tables(names, random_range, reach_range, device="cpu"):
  """Per-joint bounds (J,) for the given joint names."""
  missing = [n for n in names if n not in random_range]
  if missing:
    raise KeyError(f"random_range has no entry for {missing}")
  rand_lo = torch.tensor([random_range[n][0] for n in names], device=device)
  rand_hi = torch.tensor([random_range[n][1] for n in names], device=device)
  reach_mask = torch.tensor([n in reach_range for n in names], device=device)
  reach_lo = torch.tensor([reach_range.get(n, (0.0, 0.0))[0] for n in names], device=device)
  reach_hi = torch.tensor([reach_range.get(n, (0.0, 0.0))[1] for n in names], device=device)
  return rand_lo, rand_hi, reach_lo, reach_hi, reach_mask


def sample_arm_goals(mode, default, tables, other_delta, amp, bank=None):
  """Goal poses (n, J). mode (n,) long, default (n, J), tables from arm_tables().

  bank: load_goal_bank() result; random (and reach, if stored) goals come from it.
  """
  rand_lo, rand_hi, reach_lo, reach_hi, reach_mask = tables
  n, j = default.shape
  u1 = torch.rand(n, j, device=default.device)
  u2 = torch.rand(n, j, device=default.device)
  g_rand = rand_lo + u1 * (rand_hi - rand_lo)
  g_reach = torch.where(
    reach_mask, reach_lo + u2 * (reach_hi - reach_lo), default + (2.0 * u2 - 1.0) * other_delta
  )
  if bank is not None:
    b = bank["random"]
    g_rand = b[torch.randint(len(b), (n,), device=b.device)].to(default.device)
    if bank.get("reach") is not None:
      r = bank["reach"]
      g_reach = r[torch.randint(len(r), (n,), device=r.device)].to(default.device)
  g = torch.where((mode == MODE_RANDOM)[:, None], g_rand, default)
  g = torch.where((mode == MODE_REACH)[:, None], g_reach, g)
  # Never leave random_range (e.g. reach mode's +-delta around the left arm default).
  g = torch.maximum(torch.minimum(g, rand_hi), rand_lo)
  return default + amp * (g - default)


# ---------------------------------------------------------------------------------------
# Joint layout helpers
# ---------------------------------------------------------------------------------------
_MIRROR_SIGN = {"shoulder_pitch": 1.0, "shoulder_roll": -1.0, "shoulder_yaw": -1.0,
                "elbow": 1.0, "wrist_roll": -1.0}


class _Layout:
  """Index helpers for the arm joints (any order)."""

  def __init__(self, names, device="cpu"):
    names = list(names)
    self.names = names
    j = len(names)
    self.sides = []  # (pitch, roll, elbow, outward sign)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
      try:
        self.sides.append((
          names.index(f"{side}_shoulder_pitch_joint"),
          names.index(f"{side}_shoulder_roll_joint"),
          names.index(f"{side}_elbow_joint"),
          sgn,
        ))
      except ValueError:
        pass
    mirror = list(range(j))
    sign = [1.0] * j
    for i, n in enumerate(names):
      other = n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_")
      if other in names:
        mirror[i] = names.index(other)
      for k, s in _MIRROR_SIGN.items():
        if k in n:
          sign[i] = s
    self.mirror = torch.tensor(mirror, device=device)
    self.sign = torch.tensor(sign, device=device)
    self.is_left = torch.tensor([n.startswith("left_") for n in names], device=device)
    self.is_right = torch.tensor([n.startswith("right_") for n in names], device=device)

  def mirror_left_to_right(self, x):
    """Right joints := mirrored left joints (left joints unchanged)."""
    m = x[:, self.mirror] * self.sign
    return torch.where(self.is_right, m, x)


# ---------------------------------------------------------------------------------------
# Elbow coupling
# ---------------------------------------------------------------------------------------
def _raise(p, r_out, c):
  p_hi, p_lo, r_lo, r_hi, _, _ = c
  t = ((p_hi - p) / (p_hi - p_lo)).clamp(0.0, 1.0)
  if r_lo is not None:
    t = torch.maximum(t, ((r_out - r_lo) / (r_hi - r_lo)).clamp(0.0, 1.0))
  return t


def _elbow_limit(p, r_out, c):
  e_hi, e_lo = c[4], c[5]
  return e_hi + (e_lo - e_hi) * _raise(p, r_out, c)


def _allowed_raise(e, c):
  e_hi, e_lo = c[4], c[5]
  return ((e_hi - e) / (e_hi - e_lo)).clamp(0.0, 1.0)


def couple_elbow(goal, layout_or_pairs, coupling):
  """Clamp the elbow of a pose so that a raised arm stays nearly straight."""
  c = _norm_coupling(coupling)
  if c is None:
    return goal
  sides = layout_or_pairs.sides if isinstance(layout_or_pairs, _Layout) else layout_or_pairs
  goal = goal.clone()
  for ip, ir, ie, sgn in sides:
    lim = _elbow_limit(goal[:, ip], sgn * goal[:, ir], c)
    goal[:, ie] = torch.minimum(goal[:, ie], lim)
  return goal


def step_with_coupling(target, goal, step, layout, coupling):
  """Rate-limited step that keeps elbow <= limit(pitch, roll) at EVERY step.

  The elbow may not flex past the limit of the current shoulder pose, and the shoulder
  may not rise (pitch forward / roll outward) past what the new elbow angle allows.
  Joints are only held back, never jumped, so the speed limit is never exceeded.
  """
  new = target + torch.clamp(goal - target, -step, step)
  c = _norm_coupling(coupling)
  if c is None:
    return new
  p_hi, p_lo, r_lo, r_hi = c[0], c[1], c[2], c[3]
  for ip, ir, ie, sgn in layout.sides:
    p_old, r_old, e_old = target[:, ip], sgn * target[:, ir], target[:, ie]
    e_cap = torch.maximum(_elbow_limit(p_old, r_old, c), e_old)
    e_new = torch.minimum(new[:, ie], e_cap)
    s = _allowed_raise(e_new, c)
    p_min = torch.where(s >= 1.0, torch.full_like(s, -1e9), p_hi - s * (p_hi - p_lo))
    new[:, ip] = torch.maximum(new[:, ip], torch.minimum(p_min, p_old))
    if r_lo is not None:
      r_max = torch.where(s >= 1.0, torch.full_like(s, 1e9), r_lo + s * (r_hi - r_lo))
      r_new = torch.minimum(sgn * new[:, ir], torch.maximum(r_max, r_old))
      new[:, ir] = sgn * r_new
    new[:, ie] = e_new
  return new


def _swing_mask(names, keywords, device):
  return torch.tensor([any(k in n for k in keywords) for n in names], device=device)


def _one_arm(goal, default, layout, prob):
  """With probability prob, keep one (random) arm at default."""
  if prob <= 0.0:
    return goal
  n = goal.shape[0]
  pick = torch.rand(n, device=goal.device) < prob
  left_still = torch.rand(n, device=goal.device) < 0.5
  still = (pick & left_still)[:, None] & layout.is_left | (pick & ~left_still)[:, None] & layout.is_right
  return torch.where(still, default, goal)


# ---------------------------------------------------------------------------------------
# Statistics (normalizer) helper
# ---------------------------------------------------------------------------------------
def sample_arm_pose_stats(
  names, default, random_range, reach_range, mode_probs, amp,
  other_delta=0.2, swing_amp=0.0, swing_joints=(), coupling=None, n=200_000,
  one_arm_prob=0.0, harmonic_frac=(0.0, 0.0), swing_amp_frac=(0.0, 1.0), bank=None,
):
  """Poses (n, J) drawn like ArmMotionAction does (for the normalizer statistics).

  Swing / sync poses are the centre plus the oscillation at a random phase; via poses
  are random goals. Approximate (it ignores the rate limit), which is enough for a
  mean / std.
  """
  layout = _Layout(names)
  default = torch.as_tensor(default, dtype=torch.float).expand(n, -1).clone()
  tables = arm_tables(names, random_range, reach_range)
  probs = torch.tensor(list(mode_probs) + [0.0] * (N_MODES - len(mode_probs)), dtype=torch.float)
  mode = torch.multinomial(probs, n, replacement=True)
  base = torch.where(mode >= MODE_SWING, torch.full_like(mode, MODE_RANDOM), mode)
  g = sample_arm_goals(base, default, tables, other_delta, amp, bank=bank)
  rand_like = (mode == MODE_RANDOM) | (mode == MODE_VIA)
  g = torch.where(rand_like[:, None], _one_arm(g, default, layout, one_arm_prob), g)
  if swing_amp > 0.0:
    j = len(names)
    mask = _swing_mask(names, swing_joints, "cpu")
    lo, hi = swing_amp_frac
    a = (lo + (hi - lo) * torch.rand(n, j)) * swing_amp * amp * mask
    h = harmonic_frac[0] + (harmonic_frac[1] - harmonic_frac[0]) * torch.rand(n, 1)
    osc = a * (torch.sin(2 * math.pi * torch.rand(n, j)) + h * torch.sin(2 * math.pi * torch.rand(n, j)))
    sync = mode == MODE_SYNC
    g_sync = layout.mirror_left_to_right(g + osc)
    g = torch.where((mode == MODE_SWING)[:, None], g + osc, g)
    g = torch.where(sync[:, None], g_sync, g)
  g = torch.maximum(torch.minimum(g, tables[1]), tables[0])
  return couple_elbow(g, layout, coupling)


# ---------------------------------------------------------------------------------------
# Action term
# ---------------------------------------------------------------------------------------
class ArmMotionAction(JointPositionAction):
  """Moves the selected (arm) joints along random rate-limited targets. 0-dim action."""

  cfg: ArmMotionActionCfg

  def __init__(self, cfg: ArmMotionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._arm_env = env
    ids = self._target_ids
    all_names = list(self._entity.joint_names)
    if isinstance(ids, slice):
      idx = list(range(len(all_names)))[ids]
    elif torch.is_tensor(ids):
      idx = ids.tolist()
    else:
      idx = list(ids)
    self.arm_joint_names = [all_names[i] for i in idx]

    dflt = self._entity.data.default_joint_pos[:, ids].clone()
    self._dev = dflt.device
    self._num = dflt.shape[0]
    n, j = self._num, len(self.arm_joint_names)
    self._tables = arm_tables(
      self.arm_joint_names, cfg.random_range, cfg.reach_range, device=self._dev
    )
    self._layout = _Layout(self.arm_joint_names, device=self._dev)
    probs = list(cfg.mode_probs) + [0.0] * (N_MODES - len(cfg.mode_probs))
    self._probs = torch.tensor(probs, dtype=torch.float, device=self._dev)
    self._swing_mask = _swing_mask(self.arm_joint_names, cfg.swing_joints, self._dev)
    self._bank = None
    if cfg.goal_bank:
      self._bank = load_goal_bank(cfg.goal_bank, self.arm_joint_names, device=self._dev)
      nr = 0 if self._bank["reach"] is None else len(self._bank["reach"])
      print(f"[ArmMotionAction] goal bank {cfg.goal_bank}: random {len(self._bank['random'])}, reach {nr}")
    self._target = dflt.clone()
    self._goal = dflt.clone()
    self._center = dflt.clone()
    self._speed = torch.zeros(n, 1, device=self._dev)
    self._timer = torch.zeros(n, device=self._dev)
    self._mode = torch.zeros(n, dtype=torch.long, device=self._dev)
    # oscillation state (swing / sync)
    self._osc_a = torch.zeros(n, j, device=self._dev)
    self._osc_phi = torch.zeros(n, j, device=self._dev)
    self._osc_phi2 = torch.zeros(n, j, device=self._dev)
    self._osc_f = torch.zeros(n, 1, device=self._dev)
    self._osc_k = torch.ones(n, 1, device=self._dev)
    self._osc_h = torch.zeros(n, 1, device=self._dev)
    self._t_seg = torch.zeros(n, 1, device=self._dev)
    # via / freeze state
    self._via_timer = torch.zeros(n, device=self._dev)
    self._freeze_at = torch.full((n,), float("inf"), device=self._dev)
    self._frozen = torch.zeros(n, dtype=torch.bool, device=self._dev)
    self.amp = float(cfg.amp_stages[0][1])
    self.speed_max = float(cfg.speed[1])
    self._warned = False
    print(f"[ArmMotionAction] joints: {self.arm_joint_names}")
    extra = probs[MODE_SWING:] != [0.0] * (N_MODES - MODE_SWING)
    if extra or cfg.elbow_coupling is not None or cfg.speed_stages:
      print(
        f"[ArmMotionAction] mode_probs {tuple(probs)}, swing joints "
        f"{[nm for nm, m in zip(self.arm_joint_names, self._swing_mask.tolist()) if m]}, "
        f"elbow coupling {_norm_coupling(cfg.elbow_coupling)} on sides "
        f"{[s[:3] for s in self._layout.sides]}, speed_stages {cfg.speed_stages}, "
        f"one_arm {cfg.one_arm_prob}, freeze {cfg.freeze_prob}"
      )

  @property
  def action_dim(self) -> int:
    return 0

  def _default(self, env_ids):
    return self._entity.data.default_joint_pos[env_ids][:, self._target_ids]

  def _update_stages(self) -> None:
    step = getattr(self._arm_env, "common_step_counter", None)
    if step is None:
      if not self._warned:
        print("[ArmMotionAction] WARNING: env has no common_step_counter; stages stay at start")
        self._warned = True
      return
    amp = self.cfg.amp_stages[0][1]
    for s, a in self.cfg.amp_stages:
      if step >= s:
        amp = a
    self.amp = float(amp)
    if self.cfg.speed_stages:
      vmax = self.cfg.speed_stages[0][1]
      for s, v in self.cfg.speed_stages:
        if step >= s:
          vmax = v
      self.speed_max = float(vmax)

  # kept for backwards compatibility (older code called _update_amp)
  _update_amp = _update_stages

  def _new_speed(self, k):
    vmin = min(self.cfg.speed[0], self.speed_max)
    return torch.empty(k, device=self._dev).uniform_(vmin, self.speed_max)

  def _random_goal(self, env_ids, mode):
    """Random / reach goal (swing, sync and via sample their centre / goal like random)."""
    d = self._default(env_ids)
    smp = torch.where(mode >= MODE_SWING, torch.full_like(mode, MODE_RANDOM), mode)
    g = sample_arm_goals(smp, d, self._tables, self.cfg.reach_other_delta, self.amp, bank=self._bank)
    rand_like = (mode == MODE_RANDOM) | (mode == MODE_VIA)
    if self.cfg.one_arm_prob > 0.0 and bool(rand_like.any()):
      g = torch.where(rand_like[:, None], _one_arm(g, d, self._layout, self.cfg.one_arm_prob), g)
    return couple_elbow(g, self._layout, self.cfg.elbow_coupling)

  def _resample(self, env_ids: torch.Tensor) -> None:
    n, j = len(env_ids), self._goal.shape[1]
    dev = self._dev
    mode = torch.multinomial(self._probs, n, replacement=True)
    # The oscillating modes start from a random centre (one-arm handled per pattern).
    centre = self._random_goal(env_ids, mode)
    # oscillation parameters
    lo, hi = self.cfg.swing_amp_frac
    a = torch.empty(n, j, device=dev).uniform_(lo, hi) * self.cfg.swing_amp * self.amp
    a = a * self._swing_mask
    phi = 2 * math.pi * torch.rand(n, j, device=dev)
    phi2 = 2 * math.pi * torch.rand(n, j, device=dev)
    f = torch.empty(n, 1, device=dev).uniform_(*self.cfg.swing_freq)
    k = torch.randint(self.cfg.harmonic_mult[0], self.cfg.harmonic_mult[1] + 1, (n, 1), device=dev).float()
    h = torch.empty(n, 1, device=dev).uniform_(*self.cfg.harmonic_frac)
    # sync: mirror the left arm onto the right arm, choose a pattern
    sync = mode == MODE_SYNC
    if bool(sync.any()):
      lay = self._layout
      pat = torch.multinomial(
        torch.tensor(self.cfg.sync_pattern_probs, dtype=torch.float, device=dev), n, replacement=True
      )
      d = self._default(env_ids)
      c_m = lay.mirror_left_to_right(centre)
      # right arm copies the left amplitude / phase; the mirror sign is applied to the
      # oscillation in _update_oscillation (right = sign * (left centre + left osc)).
      a_m = torch.where(lay.is_right, a[:, lay.mirror], a)
      phi_m = torch.where(lay.is_right, phi[:, lay.mirror], phi)
      phi2_m = torch.where(lay.is_right, phi2[:, lay.mirror], phi2)
      anti = (pat == PAT_ANTI)[:, None] & lay.is_right
      phi_m = phi_m + math.pi * anti
      phi2_m = phi2_m + math.pi * anti
      # one-arm patterns: the other arm stays at default and does not oscillate
      still = ((pat == PAT_LEFT)[:, None] & lay.is_right) | ((pat == PAT_RIGHT)[:, None] & lay.is_left)
      one = (pat >= PAT_LEFT)[:, None]
      c_s = torch.where(one, centre, c_m)  # one arm: keep its own random centre
      c_s = torch.where(still, d, c_s)
      a_s = torch.where(one, a, a_m)
      a_s = torch.where(still, torch.zeros_like(a_s), a_s)
      p_s = torch.where(one, phi, phi_m)
      p2_s = torch.where(one, phi2, phi2_m)
      c_s = couple_elbow(c_s, lay, self.cfg.elbow_coupling)
      sm = sync[:, None]
      centre = torch.where(sm, c_s, centre)
      a = torch.where(sm, a_s, a)
      phi = torch.where(sm, p_s, phi)
      phi2 = torch.where(sm, p2_s, phi2)
    self._mode[env_ids] = mode
    self._center[env_ids] = centre
    self._goal[env_ids] = centre
    self._osc_a[env_ids] = a
    self._osc_phi[env_ids] = phi
    self._osc_phi2[env_ids] = phi2
    self._osc_f[env_ids] = f
    self._osc_k[env_ids] = k
    self._osc_h[env_ids] = torch.where((mode == MODE_SYNC)[:, None], h, torch.zeros_like(h))
    self._t_seg[env_ids] = 0.0
    self._speed[env_ids, 0] = self._new_speed(n)
    seg = torch.empty(n, device=dev).uniform_(*self.cfg.resample_time)
    self._timer[env_ids] = seg
    self._via_timer[env_ids] = torch.empty(n, device=dev).uniform_(*self.cfg.via_dt)
    frz = torch.rand(n, device=dev) < self.cfg.freeze_prob
    frz = frz & (mode != MODE_FIXED)
    at = seg * torch.empty(n, device=dev).uniform_(0.2, 0.8)
    self._freeze_at[env_ids] = torch.where(frz, at, torch.full_like(at, float("inf")))
    self._frozen[env_ids] = False

  def _update_oscillation(self, ids: torch.Tensor) -> None:
    w = 2 * math.pi * self._osc_f[ids] * self._t_seg[ids]
    osc = torch.sin(w + self._osc_phi[ids]) + self._osc_h[ids] * torch.sin(
      self._osc_k[ids] * w + self._osc_phi2[ids]
    )
    sign = torch.where(
      (self._mode[ids] == MODE_SYNC)[:, None] & self._layout.is_right,
      self._layout.sign, torch.ones_like(self._layout.sign),
    )
    g = self._center[ids] + self._osc_a[ids] * osc * sign
    g = torch.maximum(torch.minimum(g, self._tables[1]), self._tables[0])
    self._goal[ids] = couple_elbow(g, self._layout, self.cfg.elbow_coupling)

  def process_actions(self, actions: torch.Tensor) -> None:
    # Called once per policy step: advance the arm target trajectory.
    self._update_stages()
    dt = self._arm_env.step_dt
    self._timer -= dt
    self._t_seg += dt
    due = (self._timer <= 0.0).nonzero(as_tuple=False).squeeze(-1)
    if due.numel() > 0:
      self._resample(due)
    # stop dead in the middle of a segment
    newly = (~self._frozen) & (self._t_seg[:, 0] >= self._freeze_at)
    if bool(newly.any()):
      self._goal[newly] = self._target[newly]
      self._frozen |= newly
    active = ~self._frozen
    # via: next goal without stopping
    via = (self._mode == MODE_VIA) & active
    if bool(via.any()):
      self._via_timer -= dt * via.float()
      nxt = (via & (self._via_timer <= 0.0)).nonzero(as_tuple=False).squeeze(-1)
      if nxt.numel() > 0:
        md = torch.full((nxt.numel(),), MODE_VIA, dtype=torch.long, device=self._dev)
        self._goal[nxt] = self._random_goal(nxt, md)
        self._speed[nxt, 0] = self._new_speed(nxt.numel())
        self._via_timer[nxt] = torch.empty(nxt.numel(), device=self._dev).uniform_(*self.cfg.via_dt)
    osc = (((self._mode == MODE_SWING) | (self._mode == MODE_SYNC)) & active).nonzero(as_tuple=False).squeeze(-1)
    if osc.numel() > 0:
      self._update_oscillation(osc)
    step = self._speed * dt
    self._target = step_with_coupling(
      self._target, self._goal, step, self._layout, self.cfg.elbow_coupling
    )

  def apply_actions(self) -> None:
    ids = self._target_ids
    target = self._target - self._entity.data.encoder_bias[:, ids]
    self._entity.set_joint_position_target(target, joint_ids=ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self._num, device=self._dev)
    if len(env_ids) == 0:
      return
    d = self._default(env_ids)
    self._target[env_ids] = d
    self._goal[env_ids] = d
    self._center[env_ids] = d
    self._mode[env_ids] = MODE_FIXED
    self._speed[env_ids] = 0.0
    self._t_seg[env_ids] = 0.0
    self._freeze_at[env_ids] = float("inf")
    self._frozen[env_ids] = False
    # Start from the default pose; the first goal comes within the first second.
    self._timer[env_ids] = torch.rand(len(env_ids), device=self._dev)


@dataclass(kw_only=True)
class ArmMotionActionCfg(JointPositionActionCfg):
  """Config for :class:`ArmMotionAction`."""

  mode_probs: tuple[float, ...] = (0.2, 0.5, 0.3)
  """Probabilities of (fixed, random, reach[, swing[, sync[, via]]]) per segment."""
  resample_time: tuple[float, float] = (1.0, 3.0)
  """Seconds per segment (new mode / goal)."""
  speed: tuple[float, float] = (0.3, 1.5)
  """Per-joint target speed range [rad/s]."""
  reach_other_delta: float = 0.2
  """Reach mode: +- range [rad] around default for the joints not in reach_range."""
  amp_stages: tuple[tuple[int, float], ...] = ((0, 1.0),)
  """(env step, amplitude) stages. Steps count from the start of the run."""
  speed_stages: tuple[tuple[int, float], ...] = ()
  """(env step, max speed [rad/s]) stages; empty = speed[1] always."""
  swing_joints: tuple[str, ...] = ("shoulder_pitch", "shoulder_roll", "elbow")
  """Name keywords of the joints that oscillate in swing / sync mode."""
  swing_amp: float = 0.6
  """Max oscillation amplitude [rad] (scaled by amp and a per-joint random fraction)."""
  swing_amp_frac: tuple[float, float] = (0.3, 1.0)
  swing_freq: tuple[float, float] = (0.5, 1.5)
  """Oscillation frequency [Hz]. The speed limit still applies (fast swings get flattened)."""
  harmonic_frac: tuple[float, float] = (0.0, 0.0)
  """Sync mode: relative amplitude of the 2nd harmonic."""
  harmonic_mult: tuple[int, int] = (2, 3)
  """Sync mode: frequency multiple of the 2nd harmonic (inclusive range)."""
  sync_pattern_probs: tuple[float, float, float, float] = (0.35, 0.35, 0.15, 0.15)
  """Sync mode: (in phase, anti phase, left only, right only)."""
  via_dt: tuple[float, float] = (0.3, 1.0)
  """Via mode: seconds between goals (no stop in between)."""
  one_arm_prob: float = 0.0
  """Random / via: probability that one arm stays at default."""
  freeze_prob: float = 0.0
  """Probability per segment of stopping dead at a random time inside the segment."""
  elbow_coupling: tuple[float, ...] | None = None
  """v3 (pitch_hi, e_hi, pitch_lo, e_lo) or v4 (pitch_hi, pitch_lo, roll_lo, roll_hi,
  e_hi, e_lo); None = no coupling."""
  goal_bank: str | None = None
  """.npz of contact-free poses (relative to the repository root or absolute); None = box only."""
  random_range: dict[str, tuple[float, float]] = field(
    default_factory=lambda: dict(ARM_RANDOM_RANGE)
  )
  reach_range: dict[str, tuple[float, float]] = field(
    default_factory=lambda: dict(ARM_REACH_RANGE)
  )

  def build(self, env: ManagerBasedRlEnv) -> ArmMotionAction:
    return ArmMotionAction(self, env)
