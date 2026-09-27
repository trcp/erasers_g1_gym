#!/usr/bin/env python3
"""
Environment verification script with Genesis GUI Viewer.
Runs for ~5 seconds to visually inspect Unitree R1 in Genesis.
"""

import time
from pathlib import Path

import genesis as gs
import torch


def verify_environment(show_viewer: bool = True, duration_sec: float = 5.0):
    print("=" * 60)
    print("NGS R1 Gym - Environment Verification & GUI Viewer Test")
    print("=" * 60)

    # 1. Device Verification
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch Version   : {torch.__version__}")
    print(f"CUDA Available    : {cuda_available}")
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Device        : {device_name}")
        print(f"Compute Capability: {capability}")
        print(f"Total VRAM        : {vram_gb:.2f} GB")
        backend = gs.gpu
    else:
        print("WARNING: CUDA not detected, falling back to CPU backend.")
        backend = gs.cpu

    # 2. Genesis Initialization (warning level only)
    gs.init(backend=backend, logging_level="warning")
    print(f"Genesis Version   : {gs.__version__}")

    # 3. Model Path Resolution
    root = Path(__file__).resolve().parent.parent
    urdf_resolved = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1_resolved.urdf"
    urdf_original = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1.urdf"

    if urdf_resolved.exists():
        model_file = str(urdf_resolved)
        print(f"Using resolved URDF: {model_file}")
    elif urdf_original.exists():
        model_file = str(urdf_original)
        print(f"Using original URDF (via symlink): {model_file}")
    else:
        raise FileNotFoundError(f"Unitree R1 model not found in {root / 'assets' / 'robots'}")

    # 4. Scene Creation with GUI Viewer
    viewer_options = gs.options.ViewerOptions(
        camera_pos=(1.8, -1.8, 1.2),
        camera_lookat=(0.0, 0.0, 0.5),
        camera_fov=45,
        res=(1280, 720),
        refresh_rate=60,
    )

    scene = gs.Scene(
        show_viewer=show_viewer,
        viewer_options=viewer_options if show_viewer else None,
        rigid_options=gs.options.RigidOptions(
            dt=0.01,
        ),
    )

    # 5. Add Entities (Plane + Unitree R1)
    print("Adding ground plane...")
    scene.add_entity(gs.morphs.Plane())

    print(f"Adding Unitree R1 entity from {model_file}...")
    _robot = scene.add_entity(
        gs.morphs.URDF(
            file=model_file,
            pos=(0.0, 0.0, 0.72),
        )
    )

    # 6. Build Scene
    print("Building Genesis scene...")
    start_build_time = time.time()
    scene.build()
    print(f"Scene built successfully in {time.time() - start_build_time:.2f}s!")

    # 7. Simulation Loop for ~5 seconds
    dt = 0.01
    total_steps = int(duration_sec / dt)
    print(f"Running simulation for {duration_sec:.1f}s ({total_steps} steps, dt={dt}s)...")

    start_sim_time = time.time()
    step_count = 0

    for step in range(total_steps):
        loop_start = time.time()
        scene.step()
        step_count += 1

        # Throttle to wall-clock time if viewing in real-time
        if show_viewer:
            elapsed_loop = time.time() - loop_start
            sleep_time = dt - elapsed_loop
            if sleep_time > 0:
                time.sleep(sleep_time)

        if (step + 1) % int(total_steps / 5) == 0:
            elapsed = time.time() - start_sim_time
            print(f"  Step {step + 1}/{total_steps} (Elapsed: {elapsed:.2f}s, Sim Time: {(step + 1) * dt:.2f}s)")

    total_elapsed = time.time() - start_sim_time
    print("=" * 60)
    print(f"Simulation completed: {step_count} steps executed in {total_elapsed:.2f}s.")
    print("Genesis GUI Viewer verification PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    verify_environment(show_viewer=True, duration_sec=5.0)
