import sys
from pathlib import Path

# Ensure repository root is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pytest
import torch

from envs.unitree_r1_env import UnitreeR1Env


@pytest.fixture(scope="module")
def setup_env():
    env_cfg = {
        "num_envs": 2,
        "sim_dt": 0.005,
        "decimation": 4,
        "episode_length_s": 20.0,
        "record": True,
        "record_res": [320, 240],
        "record_follow": True,
        "commands": {
            "lin_vel_x": [0.5, 0.5],
            "lin_vel_y": [0.0, 0.0],
            "ang_vel_yaw": [0.0, 0.0],
            "deadband_lin_vel_x": 0.0,
            "deadband_lin_vel_y": 0.0,
            "deadband_ang_vel_yaw": 0.0,
        },
    }
    robot_cfg = {
        "action_scale": 0.25,
    }
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = UnitreeR1Env(
        env_cfg=env_cfg,
        robot_cfg=robot_cfg,
        device=device,
        show_viewer=False,
    )
    yield env


def test_video_recording_lifecycle(setup_env, tmp_path: Path):
    env = setup_env
    video_file = tmp_path / "test_eval_video.mp4"

    assert env.camera is not None, "Camera was not initialized despite record=True"
    assert not env.is_recording(), "Environment should not be recording before start_recording"

    # Start recording
    env.start_recording(video_file, fps=50)
    assert env.is_recording(), "Environment should be recording after start_recording"

    # Step simulation
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    for _ in range(5):
        env.step(actions)

    # Stop recording
    env.stop_recording()
    assert not env.is_recording(), "Environment should not be recording after stop_recording"

    # Verify video was created and has non-zero size
    assert video_file.exists(), f"Recorded video file does not exist at {video_file}"
    assert video_file.stat().st_size > 0, f"Recorded video file is empty: {video_file}"
