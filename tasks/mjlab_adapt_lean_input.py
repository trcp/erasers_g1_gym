"""Add the lean-command input to a squat checkpoint (66/78 -> 67/79 observations).

Lean-V1 appends one observation (the commanded torso lean [rad]) at the END of the actor
and critic observations. This script makes a checkpoint for it from an existing one
(e.g. Arms-V4 model_8800):

- first Linear layer (mlp.0.weight) of actor and critic: one new input column = 0
  -> with any lean value the outputs are exactly those of the source network, so at
     lean 0 (and before any training) the policy behaves like the source;
- observation normalizer: one new entry, mean / std of the planned lean distribution
  (P(0) = --upright-prob, else uniform in [0, --lean-max-deg]); count unchanged;
- Adam state of those two weights: zero column (fresh moments for the new input);
- env step counter (infos.env_state.common_step_counter): reset to --step-counter (0).
  mjlab restores it on resume, so without the reset every curriculum keyed on
  common_step_counter (lean_max_stages, arm amp/speed stages) would start already at its
  last stage (8800 carries ~211k steps > 700 iterations x 24).

If the source already has the lean input (a Lean-V1 checkpoint, 67 / 79 inputs), only the
step counter is reset (Lean-V2 start); network, normalizer and optimizer are kept. The lean
weights are trained now, so rewriting the lean normalizer entry WOULD change the outputs at
lean != 0 (--rewrite-lean-stats does it anyway; 45 deg is only ~3.5 sigma of the V1 stats).

Writes a NEW checkpoint; the source is never modified.

Usage (from the repository root):
  pixi run -e mjlab python -m tasks.mjlab_adapt_lean_input \
    --src logs/rsl_rl/g1_23dof_squat_upright_deep_robust_arms_v4/2026-11-02_15-43-53/model_8800.pt \
    --dst logs/rsl_rl/g1_23dof_squat_upright_deep_robust_lean_v1/0000_init_v4/model_8800.pt
"""

import argparse
import math
import os

import torch

ACTOR_IN, CRITIC_IN = 66, 78


def lean_stats(lean_max_deg: float, upright_prob: float) -> tuple[float, float]:
  b = math.radians(lean_max_deg)
  p = 1.0 - upright_prob
  mean = p * b / 2
  ex2 = p * b * b / 3
  return mean, math.sqrt(max(ex2 - mean * mean, 1e-8))


def _add_col(t: torch.Tensor, value: float = 0.0) -> torch.Tensor:
  col = torch.full((*t.shape[:-1], 1), value, dtype=t.dtype)
  return torch.cat((t, col), dim=-1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--dst", required=True)
  ap.add_argument("--lean-max-deg", type=float, default=30.0)
  ap.add_argument("--upright-prob", type=float, default=0.3)
  ap.add_argument("--step-counter", type=int, default=0,
                  help="env common_step_counter stored in the new checkpoint (curricula start from it)")
  ap.add_argument("--rewrite-lean-stats", action="store_true",
                  help="already-adapted source: also rewrite the lean normalizer entry (changes outputs)")
  ap.add_argument("--force", action="store_true", help="overwrite --dst if it exists")
  args = ap.parse_args()

  if os.path.abspath(args.src) == os.path.abspath(args.dst):
    raise SystemExit("--dst must differ from --src")
  if os.path.exists(args.dst) and not args.force:
    raise SystemExit(f"{args.dst} exists (use --force)")

  ck = torch.load(args.src, map_location="cpu", weights_only=False)
  mean, std = lean_stats(args.lean_max_deg, args.upright_prob)
  print(f"lean distribution: mean {mean:.4f} rad, std {std:.4f} rad "
        f"(max {args.lean_max_deg} deg, upright {args.upright_prob})")

  n_actor = ck["actor_state_dict"]["mlp.0.weight"].shape[1]
  if n_actor == ACTOR_IN + 1:
    # Already has the lean input: keep the network (and, by default, the normalizer).
    for key, n_in in (("actor_state_dict", ACTOR_IN), ("critic_state_dict", CRITIC_IN)):
      sd = ck[key]
      if sd["mlp.0.weight"].shape[1] != n_in + 1:
        raise SystemExit(f"{key}: unexpected input size {sd['mlp.0.weight'].shape[1]}")
      m, v, s = (sd[f"obs_normalizer.{k}"] for k in ("_mean", "_var", "_std"))
      if args.rewrite_lean_stats:
        print(f"== {key}: lean entry [{n_in}] mean {float(m[0, -1]):.4f} -> {mean:.4f}, "
              f"std {float(s[0, -1]):.4f} -> {std:.4f} (outputs at lean != 0 change)")
        m[0, -1] = mean
        v[0, -1] = std * std
        s[0, -1] = std
      else:
        print(f"== {key}: already {n_in + 1} inputs; lean entry [{n_in}] kept "
              f"(mean {float(m[0, -1]):.4f}, std {float(s[0, -1]):.4f}); network / optimizer unchanged")
  elif n_actor != ACTOR_IN:
    raise SystemExit(f"actor mlp.0.weight has {n_actor} inputs, expected {ACTOR_IN} or {ACTOR_IN + 1}")
  else:
    _add_lean_input(ck, mean, std)

  env_state = (ck.get("infos") or {}).get("env_state")
  if isinstance(env_state, dict) and "common_step_counter" in env_state:
    print(f"common_step_counter {env_state['common_step_counter']} -> {args.step_counter}")
    env_state["common_step_counter"] = args.step_counter
  else:
    print("[WARN] no infos.env_state.common_step_counter in the checkpoint (left as is)")

  os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
  torch.save(ck, args.dst)
  print("saved", args.dst)


def _add_lean_input(ck: dict, mean: float, std: float) -> None:
  """66 / 78 -> 67 / 79 inputs (zero weights), normalizer entry, Adam moments."""
  old_shapes = {}
  for key, n_in in (("actor_state_dict", ACTOR_IN), ("critic_state_dict", CRITIC_IN)):
    sd = ck[key]
    w = sd["mlp.0.weight"]
    if w.shape[1] != n_in:
      raise SystemExit(f"{key}: mlp.0.weight has {w.shape[1]} inputs, expected {n_in}")
    old_shapes[key] = tuple(w.shape)
    sd["mlp.0.weight"] = _add_col(w, 0.0)
    for k in ("_mean", "_var", "_std"):
      t = sd[f"obs_normalizer.{k}"]
      if t.shape[-1] != n_in:
        raise SystemExit(f"{key}: obs_normalizer.{k} has shape {tuple(t.shape)}")
    sd["obs_normalizer._mean"] = _add_col(sd["obs_normalizer._mean"], mean)
    sd["obs_normalizer._var"] = _add_col(sd["obs_normalizer._var"], std * std)
    sd["obs_normalizer._std"] = _add_col(sd["obs_normalizer._std"], std)
    print(f"== {key}: mlp.0.weight {old_shapes[key]} -> {tuple(sd['mlp.0.weight'].shape)}, "
          f"normalizer {n_in} -> {n_in + 1}, count {float(sd['obs_normalizer.count']):.3g} (kept)")

  # Adam moments of the two first-layer weights.
  opt = ck.get("optimizer_state_dict")
  n_fixed = 0
  if opt is not None:
    targets = set(old_shapes.values())
    for st in opt["state"].values():
      for k in ("exp_avg", "exp_avg_sq"):
        t = st.get(k)
        if torch.is_tensor(t) and tuple(t.shape) in targets:
          st[k] = _add_col(t, 0.0)
          n_fixed += 1
  print(f"optimizer moments widened: {n_fixed} (expected 4)")
  if opt is not None and n_fixed != 4:
    raise SystemExit("unexpected optimizer state layout; nothing written")


if __name__ == "__main__":
  main()
