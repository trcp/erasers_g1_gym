---
name: environment-setup
description: Set up, install dependencies, and verify the development environment for ngs_r1_gym (Unitree R1 RL using Genesis World) with pixi or uv.
---

# Environment Setup Skill — `ngs_r1_gym`

## Objective
This skill provides a standardized, repeatable procedure to initialize, install, and verify the Python development environment and GPU/CPU physics dependencies for **`ngs_r1_gym`** (Unitree R1 Reinforcement Learning on Genesis World).

---

## Technical Prerequisites
- **Package & Environment Managers**: `pixi` (recommended) or `uv`
- **Python Version**: Python 3.10 or 3.11
- **Physics Engine**: `genesis-world` (Pure-Python, GPU/CPU-vectorized physics simulator)
- **Deep Learning Framework**: PyTorch (with CUDA 11.8/12.1+ support for Linux/Windows, or Metal/MPS for macOS)
- **RL Infrastructure**: `rsl_rl` or `gymnasium`
- **Robot Assets**: Unitree R1 URDF/MJCF models located in `assets/robots/unitree_r1/`

---

## Setup Steps

### 1. Environment Synchronization
Choose either `pixi` or `uv` based on the workspace configuration:

#### Option A: Using `pixi` (Recommended)
```bash
# Sync dependencies and lockfile
pixi install

# Verify workspace activation
pixi run python --version
```

#### Option B: Using `uv`
```bash
# Create virtual environment and sync packages
uv sync

# Activate virtual environment
source .venv/bin/activate
```
*Rule*: Do **NOT** use system-wide `pip install` or unmanaged `python`. All operations must run via `pixi run` or `uv run`.

### 2. Dependency Verification
Verify that PyTorch, CUDA/MPS acceleration, and Genesis World are correctly installed and detected:
```bash
# Check PyTorch & GPU acceleration
pixi run python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA Available: {torch.cuda.is_available()اعدة}')"

# Check Genesis Physics Engine
pixi run python -c "import genesis as gs; gs.init(); print(f'Genesis Version: {gs.__version__}')"
```

### 3. Robot Asset Inspection
Ensure Unitree R1 model URDF and mesh files exist and are readable:
```bash
# Check Unitree R1 URDF asset path
pixi run python -c "import os; assert os.path.exists('assets/robots/unitree_r1/r1.urdf'), 'Unitree R1 URDF asset missing!'"
```

### 4. Headless Environment Sanity Check
Run a minimal Genesis headless scene test to verify tensor allocation and physics stepping:
```bash
pixi run python -c "
import genesis as gs
import torch

gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu)

scene = gs.Scene(show_viewer=False)
plane = scene.add_entity(gs.morphs.Plane())

scene.build()
for _ in range(10):
scene.step()
print('Genesis minimal environment test PASSED!')
"
```

---

## Troubleshooting & Edge Cases

| Issue | Root Cause | Resolution |
| --- | --- | --- |
| **CUDA out of memory during `scene.build()**` | Too many parallel envs requested for GPU VRAM | Reduce `num_envs` in `config/env/` (e.g., from 4096 to 2048) |
| **`ImportError: libGL.so.1 missing`** | Headless Linux server missing OpenGL drivers | Install `libgl1-mesa-glx` or run with `headless=True` |
| **Genesis viewer crashes on macOS** | Metal/macOS display backend conflict | Set `gs.init(backend=gs.cpu)` for viewer or run in headless mode |
| **Unitree R1 joint limits error** | URDF DoF configuration mismatch | Verify joint limits in `config/robot/r1.yaml` match the specification |

---

## Safety & Boundaries
* ✅ **Always Do**: Run setup verification (`pixi run pytest tests/test_env_setup.py`) before attempting RL training runs.
* ⚠️ **Ask First**: Before upgrading `genesis-world` or `torch` versions in `pixi.toml` / `pyproject.toml`.
* 🚫 **Never Do**: Manually install CUDA packages outside `pixi`/`uv` isolation. 
