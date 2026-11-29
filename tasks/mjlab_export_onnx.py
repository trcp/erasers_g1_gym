"""Export one checkpoint (.pt) to ONNX without training or uploading anything.

The training runner only exports the latest weights to <run>/policy.onnx on every save.
This script exports any .pt (e.g. a normalizer-adapted init checkpoint) with the same
exporter and metadata, so the result can go through the parity test and the deploy.

Output: <checkpoint dir>/exported/<checkpoint stem>.onnx (overwritten if it exists).
Nothing is sent to W&B.

Usage (from the repository root):
  pixi run -e mjlab python -m tasks.mjlab_export_onnx Unitree-G1-23Dof-Squat-Upright-Deep-Robust \
    --checkpoint-file logs/rsl_rl/.../model_5498.pt
  # optional: compare with an existing ONNX on random inputs
  pixi run -e mjlab python -m tasks.mjlab_export_onnx <task> --checkpoint-file <pt> --compare-with <other.onnx>
"""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

try:  # task registration (same as the train / play scripts)
  import gym_modules.mjlab.tasks  # noqa: E402, F401
except ImportError as e:  # pragma: no cover
  print(f"[WARN] import gym_modules.mjlab.tasks failed ({e}); relying on mjlab's task registry")


def compare(a: str, b: str, n: int = 4096) -> None:
  import numpy as np
  import onnxruntime as ort

  sa, sb = ort.InferenceSession(a), ort.InferenceSession(b)
  ia, ib = sa.get_inputs()[0], sb.get_inputs()[0]
  dim = ia.shape[-1]
  if ib.shape[-1] != dim:
    print(f"[compare] input dims differ: {dim} vs {ib.shape[-1]}")
    return
  rng = np.random.default_rng(0)
  diffs = []
  for x in (rng.normal(0, 1, (n, dim)), rng.normal(0, 0.1, (n, dim))):
    x = x.astype(np.float32)
    ya = np.concatenate([sa.run(None, {ia.name: x[i : i + 1]})[0] for i in range(0, n, 64)])
    yb = np.concatenate([sb.run(None, {ib.name: x[i : i + 1]})[0] for i in range(0, n, 64)])
    diffs.append(float(np.abs(ya - yb).max()))
  print(f"[compare] max |diff| on random inputs: {diffs[0]:.3e} (N(0,1)), {diffs[1]:.3e} (N(0,0.1))")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint-file", required=True)
  ap.add_argument("--out-dir", default=None, help="default: <checkpoint dir>/exported")
  ap.add_argument("--name", default=None, help="default: <checkpoint stem>.onnx")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  ap.add_argument("--compare-with", default=None, help="ONNX to compare outputs with")
  args = ap.parse_args()

  ckpt = Path(args.checkpoint_file)
  if not ckpt.is_file():
    raise SystemExit(f"not found: {ckpt}")
  out_dir = Path(args.out_dir) if args.out_dir else ckpt.parent / "exported"
  name = args.name or f"{ckpt.stem}.onnx"
  out_dir.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.sim.mujoco.jacobian = "sparse"  # GTX 1080 Ti (sm_61) workaround
  env_cfg.sim.mujoco.solver = "cg"
  env_cfg.scene.num_envs = 1
  agent_cfg = load_rl_cfg(args.task)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)

  runner.export_policy_to_onnx(str(out_dir) + os.sep, name)
  path = out_dir / name
  attach_metadata_to_onnx(str(path), get_base_metadata(env.unwrapped, f"export:{ckpt.name}"))
  print(f"[export] {ckpt} -> {path}")

  if args.compare_with:
    compare(str(path), args.compare_with)
  env.close()


if __name__ == "__main__":
  main()
