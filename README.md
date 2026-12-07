English | [日本語](README_ja.md)

# ERASERS G1 GYM <a id="erasers-g1-gym"></a>

A Genesis reinforcement learning and whole-body bipedal locomotion framework for Unitree G1 (supporting both 23-DOF `g1_23dof` and 29-DOF `g1_29dof`).

## Setup <a id="setup"></a>

1. **Initialize the robot description submodule**<br>
   Expand the `assets/robots/erasers_g1_description` submodule.
   ```bash
   git submodule update --init --recursive
   ```

1. **Install the Pixi environment**<br>
   Build the virtual environment at the project root.
   ```bash
   pixi install
   ```

1. **Verify PyTorch / CUDA**<br>
   Confirm that your GPU environment is recognized.
   ```bash
   pixi run python tests/check_pytorch.py
   ```

> [!TIP]
> Setup is successful if the output indicates that a CUDA device is available.

1. **Verify Genesis spawn & standing balance**<br>
   Specify `--robot_model` as `g1_23dof` (default) or `g1_29dof` to load the MJCF model in Genesis.
   ```bash
   pixi run python -m tests.check_genesis --robot_model g1_23dof -v
   ```
   ```bash
   pixi run python -m tests.check_genesis --robot_model g1_29dof -v
   ```
   |`g1_23dof`|`g1_29dof`|
   |:---:|:---:|
   |<img width=100% src="https://i.imgur.com/07Kag3P.gif"/>|<img width=100% src="https://i.imgur.com/nn9lq7O.gif"/>|

1. **Verify terrain spawn**<br>
   Specify `-t` or `--terrain` to spawn the robot on an arbitrary terrain configuration.
   ```bash
   pixi run python -m tests.check_terrain --robot_model g1_23dof -t config/terrain/stepping_stones_terrain.yaml
   ```
   <img width=50% src="https://i.imgur.com/nE3YjRL.gif"/>

> [!TIP]
> Specify `-r` (e.g., `logs/tests_check_terrain.mp4`) to record an MP4 video headlessly.

## Training <a id="training"></a>

1. **Start PPO training for `g1_walk` and `walk_crouch` tasks**<br>
   The default `walk` task loads `config/env/g1_walk.yaml` and `config/train/g1_ppo.yaml` (with XZ left-right symmetry data augmentation + mirror loss enabled) and trains whole-body control using the robot YAML corresponding to `--robot_model` (`config/robot/unitree_g1_23dof.yaml` or `config/robot/unitree_g1_29dof.yaml`). Specifying `--task walk_crouch` loads `config/env/g1_walk_crouch.yaml` and `config/train/g1_ppo_walk_crouch.yaml` to train crouch walking with 12-DOF lower-body control, target base height commands (`0.55` to `0.78 m`), and upper-body pose randomization.
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --max_iterations 3000
   ```
   To train the 29-DOF model:
   ```bash
   pixi run python -m tasks.train --robot_model g1_29dof --max_iterations 3000
   ```
   To train the crouch walking (`walk_crouch`) task:
   ```bash
   pixi run python -m tasks.train --task walk_crouch --robot_model g1_23dof --max_iterations 5000
   ```
   ```bash
   pixi run python -m tasks.train --task walk_crouch --robot_model g1_29dof --max_iterations 5000
   ```
   Main options:

   |Option|Description|Default|
   |:---|:---|:---|
   |`--task`|Training task type (`walk` / `walk_crouch`)|`walk`|
   |`--robot_model`|Unitree G1 model type (`g1_23dof` / `g1_29dof`)|`g1_23dof`|
   |`--num_envs`|Number of parallel environments|Config value (`4096`)|
   |`--max_iterations`|Maximum training iterations|Config value (`50000`)|
   |`-v`, `--viewer`|Launch real-time inference live viewer|Disabled|
   |`--terrain`|Path to terrain config|None|
   |`--env_cfg`|Path to environment config|Task-specific config|
   |`--train_cfg`|Path to training config|Task-specific config|
   |`--robot_cfg`|Path to robot config|`config/robot/unitree_<robot_model>.yaml`|
   |`--resume`|Path to checkpoint to resume from|None|
   |`--seed`|Random seed|`42`|
   |`--device`|Execution device|`cuda:0`|

1. **Output directories and checkpoints**<br>
   - `logs/<robot_model>_<task>/<timestamp>/`: Logs and `model_final.pt`
   - `walk` latest checkpoints: `logs/checkpoints/model_latest_<robot_model>.pt` and `logs/checkpoints/model_latest.pt`
   - `walk_crouch` latest checkpoints: `logs/checkpoints/model_latest_<robot_model>_walk_crouch.pt` and `logs/checkpoints/model_latest_walk_crouch.pt`

1. **Resume training and launch TensorBoard**<br>
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --resume logs/checkpoints/model_latest_g1_23dof.pt
   ```
   ```bash
   pixi run tensorboard --logdir ./logs/g1_23dof_walk
   ```

## Evaluation <a id="evaluation"></a>

1. **Run evaluation on a trained policy**<br>
   Loads the latest model corresponding to `--task` and `--robot_model`, runs 500 inference steps, and prints quantitative biomechanical metrics (including target base height tracking $`\text{RMSE}`$ for `walk_crouch`).
   ```bash
   pixi run python -m tasks.eval --robot_model g1_23dof -r logs/eval_g1_23dof.mp4
   ```
   To evaluate a crouch walking policy with a specified height:
   ```bash
   pixi run python -m tasks.eval --task walk_crouch --robot_model g1_23dof --command 0.4 0.0 0.0 --height 0.60 -r logs/eval_walk_crouch.mp4
   ```
   Main options:

   |Option|Description|Default|
   |:---|:---|:---|
   |`--task`|Evaluation task type (`walk` / `walk_crouch`)|`walk`|
   |`--robot_model`|Unitree G1 model type (`g1_23dof` / `g1_29dof`)|`g1_23dof`|
   |`-c`, `--checkpoint`|Path to checkpoint to evaluate|Latest model per task/model|
   |`-v`, `--viewer`|Display Genesis viewer|Disabled|
   |`-r`, `--record`|Output video file path for recording|None|
   |`--command`|Fixed velocity command `vx vy wz`|None|
   |`--height`|Fixed target base height command [m] (for `walk_crouch`)|None|
   |`--push`|Apply periodic disturbance pushes|Disabled|
   |`--push_vel`|Maximum horizontal velocity perturbation [m/s]|`0.35`|
   |`--push_interval`|Push application interval [s]|`3.0`|
   |`--num_envs`|Number of parallel environments|`1`|
   |`--camera_env`|Environment index for camera follow / initial viewer focus|Random|
   |`--steps`|Number of inference steps|`500`|
   |`--no_vectors`|Disable vector arrow rendering in viewer/recording|Disabled|
   |`--device`|Execution device|`cuda:0`|
   |`--terrain`|Path to terrain config|None|
   |`--env_cfg`|Path to environment config|Task-specific config|
   |`--train_cfg`|Path to training config|Task-specific config|
   |`--robot_cfg`|Path to robot config|`config/robot/unitree_<robot_model>.yaml`|

1. **7-scenario verification suite (`g1_23dof` example; change to `--robot_model g1_29dof` for `g1_29dof`)**<br>

   - Random commands (multi-env parallel evaluation):
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --num_envs 16 --camera_env 0 -r logs/eval_random.mp4
     ```
   - Forward walking:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/eval_forward.mp4
     ```
   - Backward walking:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command -0.4 0.0 0.0 -r logs/eval_backward.mp4
     ```
   - Lateral walking:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.25 0.0 -r logs/eval_lateral.mp4
     ```
   - In-place turning:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.5 -r logs/eval_turn.mp4
     ```
   - Standing still:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 -r logs/eval_stand.mp4
     ```
   - Push recovery:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 --push --push_vel 0.35 --push_interval 3.0 -r logs/eval_push_recovery.mp4
     ```

1. **Vector visualization specification**<br>
   |Color|Vector|Meaning|Draw Position|
   |:---|:---|:---|:---|
   |🟢|Target velocity|Body-frame velocity command $`(v_x^*, v_y^*)`$ transformed to the world frame. Indicates desired direction and speed.|0.52 m above base|
   |🔵|Actual velocity|Actual horizontal base velocity $`(v_x, v_y)`$. Closer alignment with the green arrow indicates better velocity tracking.|0.56 m above base|
   |🟡|Yaw rate command|Rotation direction of yaw angular velocity command $`\omega_z^*`$. Displayed as a tangential arrow at the front of the pelvis only when the absolute value exceeds 0.05.|Front edge of pelvis|
   |🟠|Ground reaction force|3D contact force on left/right feet. Length is proportional to force magnitude, where body weight (276.5 N) corresponds to 0.7 m. Hidden when force is 5 N or less (swing phase).|Slightly below ankle|
   |🔴|Excessive GRF|Orange arrow turns red when ground reaction force exceeds the threshold (default 360 N), indicating excessive landing impact.|Slightly below ankle|
   |🟣|Disturbance push|Direction and magnitude of velocity perturbation applied with `--push`. Displayed for 0.6 s after application.|0.15 m above base|

> [!NOTE]
> Velocity arrow length is actual speed [m/s] multiplied by `0.8` [m], disturbance arrow length is velocity perturbation multiplied by `1.5`, and ground reaction force is scaled so that standard body weight `343.0 N` corresponds to `0.7 m`.

## MuJoCo Sim2Sim (`-e mujoco` environment) <a id="mujoco-sim2sim"></a>

<img width=50% src="https://i.imgur.com/rIAeGdl.gif"/>

1. **Single-process Sim2Sim inference & video recording**<br>
   Loads a checkpoint trained in Genesis (auto-selected based on `--task` and `--robot_model`) into a single-process MuJoCo instance (`third_party/unitree_mujoco/unitree_robots/g1/scene_<23|29>dof.xml`) and verifies it at `50 Hz` policy inference + `500 Hz` physics stepping.
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/sim2sim_g1_23dof_forward.mp4
   ```
   To evaluate a crouch walking (`walk_crouch`) model at a specified height:
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_23dof --command 0.4 0.0 0.0 --height 0.60 -v
   ```
   To evaluate and view the 29-DOF model:
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_29dof --command 0.4 0.0 0.0 --height 0.60 -v
   ```

1. **Real-time keyboard teleoperation (`--teleop`)**<br>
   Adding `--teleop` launches a dedicated GLFW interactive window. For safety, it starts with **hanging enabled (Hang ON) and policy paused (`PAUSED`)** while physics time advances; **press `P` to activate the policy**. In the `walk_crouch` task, `U` / `J` / `I` keys smoothly control the target height.
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_23dof --teleop
   ```

   |Key|Function|Notes|
   |:---|:---|:---|
   |`W` (hold)|Forward|Returns to stop on release|
   |`S` (hold)|Back|Returns to stop on release|
   |`A` (hold)|Left|Returns to stop on release|
   |`D` (hold)|Right|Returns to stop on release|
   |`Q` (hold)|CCW (turn left)|Returns to stop on release|
   |`E` (hold)|CW (turn right)|Returns to stop on release|
   |`[W/A/S/D/Q/E]` + `R`|Increase speed|Steps up the held directional component|
   |`[W/A/S/D/Q/E]` + `F`|Decrease speed|Steps down the held directional component|
   |`U` (hold)|Crouching Up (raise target height)|Smoothly rises at `--height_rate` (default `0.15 m/s`)|
   |`J` (hold)|Crouching Down (lower target height)|Smoothly lowers at `--height_rate`|
   |`I` (press)|Init Pose (return to nominal height)|Smoothly returns to `nominal_base_height` (`0.78 m`) without step jumps|
   |`9`|Toggle Hang ON / OFF|Default is ON (hanging)|
   |`7` / `8`|Shorten / lengthen hang rope|Adjusts hang height in `0.1 m` increments|
   |`P`|Start / Pause policy|Starts paused (physics advancing)|
   |`X`|Emergency stop (kill task)|Immediately stops physics and closes window|

## Sim2Real Hardware Deployment (`-e mujoco` environment) <a id="sim2real"></a>

> [!WARNING]
> When running on a real Unitree G1, always suspend the robot with a crane/gantry, ensure surrounding safety, and specify the correct network interface name (`--interface`).

1. **Run hardware deployment (`g1_23dof` / `g1_29dof`)**<br>
   Launch `tasks.deploy` with the network interface connected to Unitree G1 (e.g., `enp3s0`). On startup, `MotionSwitcherClient` automatically releases the built-in high-level controller and waits in `ZERO_TORQUE` (all joints limp). For the `walk_crouch` policy (12 outputs), the 12 lower-body joints are driven by the policy while equipped upper-body joints (10 or 14 joints) are PD-held at `default_dof_pos` (`mode=1`).
   ```bash
   pixi run -e mujoco python -m tasks.deploy --interface enp3s0 --robot_model g1_23dof
   ```
   To deploy a `walk_crouch` policy (29-DOF example):
   ```bash
   pixi run -e mujoco python -m tasks.deploy --task walk_crouch --interface enp3s0 --robot_model g1_29dof
   ```

1. **Hardware safety state transitions and wireless controller mapping**<br>

   |State / Button / Stick|Action|Safety Mechanism & Mapping Spec|
   |:---|:---|:---|
   |`ZERO_TORQUE`|Verify communication and joint range with all joints limp|Maintains `kp=0, kd=0` on all motors (can wait supine)|
   |`Start` button|Transition to Locked Stand (`DEFAULT_POS`)|Linearly interpolates and holds standing pose over `--init_duration` (default `3.0 s`, supine allowed)|
   |`A` button (when upright)|Transition to `RUNNING_POLICY`|After lifting and confirming upright posture, runs Actor inference and stick commands at `50 Hz`|
   |`B` button|Return to Locked Stand (`DEFAULT_POS`)|Stops policy inference without going limp and resets target height to nominal (can resume with `A`)|
   |`Select` / `L1+R1`|Immediate transition to `DAMPING_STOP`|Safely damps to rest, disables torque, and exits|
   |Right stick up/down (`ry`)|Forward / Back|`vx = +ry * max_cmd[0]`|
   |Right stick left/right (`rx`)|Right / Left|`vy = -rx * max_cmd[1]`|
   |Left stick left/right (`lx`)|Yaw rotation (CW / CCW)|`wz = -lx * max_cmd[2]`|
   |Left stick up/down (`ly`)|Crouching Up / Down|Updates target height goal and tracks smoothly at `--height_rate`|
   |D-pad `Up` button|Return to nominal standing height|Ramps smoothly to `nominal_base_height` limited by `--height_rate` (prevents sudden jumps)|

> [!NOTE]
> If tilt exceeds the limit during walking (`RUNNING_POLICY`, `--max_tilt_deg` default `45.0°`) or `rt/lowstate` reception times out (`> 0.25 s`), the controller automatically transitions to `DAMPING_STOP`. CycloneDDS (`Data Distribution Service`) `KeepLast(1)` polling, `--cpu_threads` (default `1`), and cyclic GC (`Garbage Collection`) suppression during `RUNNING_POLICY` prevent latency spikes under high-frequency communication. For real-robot operation, use the default `--device cpu`, keep the host PC on AC (`Alternating Current`) power with the CPU (`Central Processing Unit`) governor set to `performance`, and disable USB-Ethernet autosuspend.

1. **Loopback (`lo`) integration test and log diagnostics without hardware**<br>
   Even without physical hardware, you can verify all state transitions by starting the MuJoCo-DDS simulator in Terminal 1 and running `--interface lo --skip_motion_switcher --dry_run_lo` in Terminal 2 (`--dry_run_lo` is rejected on non-`lo` interfaces for safety).
   Full `50 Hz` telemetry is automatically saved to `logs/deploy/<robot_model>_<timestamp>/telemetry.npz` by default (disable with `--no_log`), and diagnostic summaries can be viewed with `--analyze_log`.
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_sim --robot_model g1_23dof --elastic_band --domain_id 1 --interface lo --duration 10
   ```
   ```bash
   pixi run -e mujoco python -m tasks.deploy --interface lo --domain_id 1 --robot_model g1_23dof --skip_motion_switcher --dry_run_lo --dry_run_duration 6.0
   ```
   ```bash
   pixi run -e mujoco python -m tasks.deploy --analyze_log logs/deploy/<directory>/telemetry.npz
   ```
