---
name: development-guide
description: Governs core development rules, boundaries, and safe execution practices. Use when modifying code, executing tests, interacting with submodules, or initiating reinforcement learning training runs.
---

# Development Guide Skill

This skill enforces critical constraints regarding workspace asset protection, testing frequency, and reinforcement learning execution boundaries.

---

## 1. Asset & Submodule Protection
- **Read-Only External Repositories**: Files and assets inside submodules (e.g., repositories located in `assets/` or configured via `.gitmodules`) must **NEVER** be edited directly.
- **Modifications**: If adaptations or wrappers are required, create new files outside the submodule directory (e.g., in `envs/`, `config/`, or `managers/`) rather than altering tracked submodule files.

---

## 2. Testing Constraints (pytest)
- **Minimal Test Invocations**: Run `pytest` only when strictly necessary to verify substantial changes or environmental integrity.
- **No Redundant Loops**: Do not repeatedly execute the entire test suite across trivial iterations. Focus testing strictly on the affected scope:
    ```bash
      # Targeted test execution
    pixi run pytest tests/test_specific_feature.py -v
    ```

---

## 3. Reinforcement Learning Execution Policy

* **No Large-Scale Production Runs**: Autonomous execution of full-scale, long-running reinforcement learning training jobs is **STRICTLY PROHIBITED**.
* **Short-Term Smoke Testing Allowed**: Brief, truncated runs (e.g., 5–10 steps or minimal epochs) are permitted solely for environment/pipeline validation and sanity checks.
* **Hand Off Production Training to the User**:
* Always leave full training execution to the user.
* Formulate and provide the exact command for the user to execute manually.


### Standard Training Commands Reference
```bash
# Example: Headless full training run
pixi run python scripts/train.py +robot=r1 num_envs=2048 headless=True
```
