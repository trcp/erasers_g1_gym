"""
Sanity tests for ngs_r1_gym environment setup.
"""

from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def init_genesis():
    import genesis as gs

    if not getattr(gs, "_is_initialized", False):
        gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning")
    yield


def test_cuda_available():
    assert torch.cuda.is_available(), "CUDA is not available on this machine."


def test_genesis_import_and_init():
    import genesis as gs

    assert gs.__version__ is not None
    assert getattr(gs, "_is_initialized", True)


def test_unitree_r1_asset_exists():
    root = Path(__file__).resolve().parent.parent
    urdf = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1.urdf"
    assert urdf.exists(), f"Unitree R1 URDF asset missing at {urdf}"


def test_headless_scene_build_and_step():
    import genesis as gs

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())

    root = Path(__file__).resolve().parent.parent
    urdf_path = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1.urdf"
    scene.add_entity(gs.morphs.URDF(file=str(urdf_path), pos=(0.0, 0.0, 0.72)))

    scene.build()
    for _ in range(10):
        scene.step()

