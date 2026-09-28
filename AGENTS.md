# AGENTS.md — Genesis RL Gym Environment Workspace Guidelines

You are an expert AI coding agent specialized in Robotics Reinforcement Learning (RL) and Physics Simulation using the Genesis World framework (`genesis-world`), PyTorch, and Gymnasium.

---

## 1. Project Overview & Tech Stack (WHAT)
- **Framework**: Genesis Physics Engine (`genesis-world`), PyTorch, Gymnasium
- **RL Libraries**: RSL-RL / FastSAC / Stable-Baselines3
- **Package & Environment Manager**: `pixi` or `uv`
  - *STRICT RULE*: All environment dependencies, lockfiles, and script executions MUST use `pixi` or `uv` (e.g., `pixi run python ...` or `uv run python ...`). Never use system-global `pip` or unmanaged `python`.
- **Configuration Management**: Hydra / Dataclass
  - *About Hydra*: A hierarchical configuration management framework developed by Meta. It allows loading YAML files and dynamically overriding parameters via the CLI (e.g., `+robot=g1_23dof num_envs=4096`) without modifying source code directly.
  - *About Dataclass*: Configuration schema definitions utilizing Python's `dataclass` feature. It provides type hinting and structural validation for YAML configurations to prevent runtime errors.
- **Target Robots**:
  - **Unitree R1** (121cm / 25kg ultra-lightweight compact research humanoid)
  - **Unitree G1 23 DOF** (Full-body 23 active degrees of freedom controlled humanoid)
- **Architecture Note**: Genesis is a pure-Python, GPU-vectorized simulator. All environment states, observations, and actions MUST remain as `torch.Tensor` on GPU memory without converting to NumPy.

---

## 2. Directory Structure (Router Pattern)
For detailed domain knowledge, refer to `docs/` rather than expanding this file:
- `assets/` : URDF/MJCF robot models (`unitree_r1/`, `unitree_g1_23dof/`), meshes, and motion datasets
- `config/` : Hydra YAML configs & Dataclass schema definitions (`env/`, `robot/`, `train/`)
- `envs/` : Gymnasium-compatible vectorized environment implementations
  - `base_env.py` : Base `gs.Scene` lifecycle & vectorized tensor allocations
  - `unitree_r1_env.py` : Unitree R1 specific environment
  - `unitree_g1_23dof_env.py` : Unitree G1 23 DOF specific environment
- `managers/` : Modularized logic (`observations.py`, `rewards.py`, `domain_rand.py`)
- `scripts/` : Entrypoint scripts (`train.py`, `play.py`, `export_onnx.py`)
- `docs/` : Detailed guides
  - `docs/physics_tuning.md` : Genesis solver parameters & friction/contact setups
  - `docs/reward_design.md` : Reward function definitions and curriculum scaling
  - `docs/sim2real.md` : Domain randomization ranges and hardware latency specs

---

## 3. Key Executable Commands (HOW)

All commands MUST be executed via `pixi` or `uv`:

### Environment Setup & Dependency Management
- **Sync / Install Dependencies**:
  - Pixi: `pixi install`
  - uv: `uv sync`

### RL Training & Evaluation
- **Train Unitree G1 23 DOF (Headless)**:
  `pixi run python scripts/train.py +robot=g1_23dof num_envs=4096 headless=True`
- **Train Unitree R1 (Headless)**:
  `pixi run python scripts/train.py +robot=r1 num_envs=2048 headless=True`
- **Evaluate / Visualize Policy (Viewer)**:
  `pixi run python scripts/play.py +robot=g1_23dof checkpoint=logs/checkpoints/model_latest.pt`
- **Record Evaluation Video (Offscreen or GUI)**:
  `pixi run play record=True checkpoint=logs/checkpoints/model_latest.pt`
- **Export Policy to ONNX**:

  `pixi run python scripts/export_onnx.py --checkpoint logs/checkpoints/model_latest.pt`

### Testing & Code Quality
- **Run Unit Tests**: `pixi run pytest tests/ -v` (or `uv run pytest tests/ -v`)
- **Lint & Format**: `pixi run ruff check .`

---

## 4. Development Conventions & Rules

1. **Strict Environment Execution (`pixi` / `uv`)**:
   - Direct execution of system-level `pip install` or unmanaged `python` commands is strictly prohibited. Always use `pixi run` or `uv run` to maintain environment reproducibility.
2. **Vectorized PyTorch Tensor Pipeline**:
   - Within `envs/`, `step()` and `reset()` MUST NOT perform any `numpy.ndarray` conversions; they must consistently handle operations using PyTorch tensor batches on the GPU.
3. **Configuration-Driven Development**:
   - When adding or modifying parameters, observation dimensions, or initial postures, avoid hardcoding them directly into the source code. Instead, update the Dataclass schemas in `config/` and manage them via Hydra YAML configurations.
4. **Genesis Scene Handling**:
   - Building the `gs.Scene` (`scene.build()`) is a heavy operation and MUST be executed only once during `__init__` or the environment setup phase.
5. **Reward & Penalty Scaling**:
   - Reward functions must clearly categorize positive reward terms and penalty terms (such as contacts, joint accelerations, and action rate changes). Apply scaling and curricula to penalty terms to stabilize early training.
6. **Domain Randomization**:
   - Initialization scripts for physical parameters (mass, friction, Kp/Kd gains, and delays) must be separated into `managers/domain_rand.py` and batch-processed using tensor operations during `reset()`.

---

## 5. Boundaries & Safeguards

- ✅ **Always Do**:
  - Use `pixi run` or `uv run` for all command executions.
  - Register any newly added environment classes in the Gym registry within `envs/__init__.py`.
  - Run tests via `pixi run pytest tests/` to verify that there are no tensor shape mismatches or GPU memory leaks.
- ⚠️ **Ask First**:
  - When modifying physics step sizes (`dt`), PD gains, or the dimensions of basic observation vectors in `config/`.
  - When adding or replacing large-scale motion datasets (`.npz` / `.pkl`) in `assets/`.
- 🚫 **Never Do**:
  - Pollute the environment using system-global `pip install` or bare `python` commands.
  - Write slow CPU loops (such as Python `for` loops iterating over environments) inside the `envs/` step loop.
  - Modify `scene.build()` configurations without prior validation before committing.
