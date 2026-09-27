#!/usr/bin/env python3
"""
Reinforcement Learning Training Entrypoint for Unitree R1 with Genesis & rsl_rl.
"""

import shutil
import sys
from datetime import datetime
from pathlib import Path

# Ensure repository root is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Sanitize sys.argv for Hydra defaults compatibility
for i, arg in enumerate(sys.argv):
    if arg.startswith("+robot="):
        sys.argv[i] = arg[1:]  # convert +robot= to robot=

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from rsl_rl.runners import OnPolicyRunner

from envs.unitree_r1_env import UnitreeR1Env


@hydra.main(version_base=None, config_path="../config", config_name="config")
def train(cfg: DictConfig) -> None:
    # Convert OmegaConf to standard dict
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    env_cfg = cfg_dict.get("env", {})
    robot_cfg = cfg_dict.get("robot", {})
    train_cfg = cfg_dict.get("train", {})

    # CLI overrides
    if cfg.get("num_envs") is not None:
        env_cfg["num_envs"] = int(cfg.num_envs)
    if cfg.get("max_iterations") is not None:
        train_cfg["max_iterations"] = int(cfg.max_iterations)

    headless = bool(cfg.get("headless", True))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    # Hardware / Device determination
    device = str(cfg.get("device", "cuda:0"))
    if not torch.cuda.is_available():
        print("CUDA not available. Falling back to CPU backend.")
        device = "cpu"

    print("=" * 65)
    print("NGS R1 Gym - Training Initialization")
    print("=" * 65)
    print(f"Device           : {device}")
    print(f"Num Envs         : {env_cfg.get('num_envs')}")
    print(f"Max Iterations   : {train_cfg.get('max_iterations')}")
    print(f"Headless Mode    : {headless}")
    print("=" * 65)

    # Prepare logging directory
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_name = train_cfg.get("experiment_name", "r1_walk")
    log_dir = Path("logs") / experiment_name / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint output directory
    checkpoint_dir = Path("logs") / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Create vectorized environment
    env = UnitreeR1Env(
        env_cfg=env_cfg,
        robot_cfg=robot_cfg,
        device=device,
        show_viewer=not headless,
    )

    # Initialize OnPolicyRunner
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=str(log_dir),
        device=device,
    )

    # Start RL training loop
    max_iterations = int(train_cfg.get("max_iterations", 1500))
    print(f"Starting PPO learning loop for {max_iterations} iterations...")
    runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)

    # Save final policy checkpoint
    final_checkpoint_path = log_dir / "model_final.pt"
    runner.save(str(final_checkpoint_path))
    print(f"Saved final model to: {final_checkpoint_path}")

    # Copy / update latest checkpoint
    latest_path = checkpoint_dir / "model_latest.pt"
    shutil.copyfile(final_checkpoint_path, latest_path)
    print(f"Updated latest checkpoint: {latest_path}")


if __name__ == "__main__":
    train()
