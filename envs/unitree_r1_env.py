"""
Unitree R1 Vectorized Reinforcement Learning Environment for Genesis World.
Advanced locomotion setup based on SOTA Humanoid RL (ASAP, Humanoid-Gym, RuN, FastSAC).
Features observation history, gait clock conditioning, kernel-based rewards, and domain randomization.
"""

from pathlib import Path
from typing import Any

import genesis as gs
import torch
from tensordict import TensorDict

from envs.base_env import BaseEnv, get_gravity_orientation, quat_rotate_inverse, quat_to_rpy
from managers.domain_rand import DomainRandManager


class UnitreeR1Env(BaseEnv):
    """
    SOTA Gymnasium / rsl_rl compatible vectorized environment for Unitree R1 humanoid locomotion.
    """

    def __init__(
        self,
        env_cfg: dict[str, Any],
        robot_cfg: dict[str, Any],
        device: str = "cuda:0",
        show_viewer: bool = False,
    ):
        super().__init__(env_cfg, robot_cfg, device, show_viewer)

        # Parse command ranges and deadbands
        cmd_cfg = self.env_cfg.get("commands", {})
        self.command_ranges = {
            "lin_vel_x": cmd_cfg.get("lin_vel_x", [-0.8, 1.2]),
            "lin_vel_y": cmd_cfg.get("lin_vel_y", [-0.4, 0.4]),
            "ang_vel_yaw": cmd_cfg.get("ang_vel_yaw", [-1.0, 1.0]),
        }
        self.deadband_lin_vel_x = float(cmd_cfg.get("deadband_lin_vel_x", 0.3))
        self.deadband_lin_vel_y = float(cmd_cfg.get("deadband_lin_vel_y", 0.3))
        self.deadband_ang_vel_yaw = float(cmd_cfg.get("deadband_ang_vel_yaw", 0.087266))
        self.resampling_time_s = float(cmd_cfg.get("resampling_time_s", 8.0))

        # Gait clock frequency (1.5 Hz walking cycle)
        self.gait_freq = float(self.env_cfg.get("gait", {}).get("frequency", 1.5))

        # Observation history configuration
        self.history_len = int(self.env_cfg.get("history_len", 4))
        # Single frame observation: 3(cmd) + 3(gravity) + 3(ang_vel) + 3(lin_vel) + 26(dof_pos) + 26(dof_vel) + 26(action) + 4(clock) = 94
        self.single_obs_dim = 94
        self.total_obs_dim = self.single_obs_dim * self.history_len

        # Observation normalization scales
        self.obs_scales = self.env_cfg.get("obs_scales", {})
        self.reward_weights = self.env_cfg.get("rewards", {})
        self.term_cfg = self.env_cfg.get("termination", {})

        # Build Scene and Entities
        self.build_scene()

        # Allocate state and buffer tensors on GPU
        self._init_buffers()

        # Initialize Domain Randomization Manager
        dr_cfg = self.env_cfg.get("domain_rand", {})
        self.domain_rand = DomainRandManager(
            robot=self.robot,
            num_envs=self.num_envs,
            cfg=dr_cfg,
            device=self.device,
        )
        self.domain_rand.init_domain_randomization()

        # Reset all environments
        self.reset()

    def build_scene(self) -> None:
        """Create Genesis Scene, plane, and Unitree R1 entity."""
        sim_options = gs.options.SimOptions(
            dt=self.sim_dt,
        )
        rigid_options = gs.options.RigidOptions(
            dt=self.sim_dt,
        )

        viewer_options = None
        if self.show_viewer:
            if self.num_envs > 1:
                cam_pos = (7.0, -5.0, 5.0)
                cam_lookat = (2.5, 2.5, 0.6)
            else:
                cam_pos = (2.0, -2.0, 1.2)
                cam_lookat = (0.0, 0.0, 0.5)

            viewer_options = gs.options.ViewerOptions(
                camera_pos=cam_pos,
                camera_lookat=cam_lookat,
                camera_fov=45,
                res=(1280, 720),
                refresh_rate=60,
            )

        self.scene = gs.Scene(
            sim_options=sim_options,
            rigid_options=rigid_options,
            viewer_options=viewer_options,
            show_viewer=self.show_viewer,
        )

        # Ground plane
        self.plane = self.scene.add_entity(gs.morphs.Plane())

        # Resolve robot URDF path
        root = Path(__file__).resolve().parent.parent
        urdf_resolved = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1_resolved.urdf"
        urdf_original = root / "assets" / "robots" / "unitree_r1_description" / "urdf" / "r1.urdf"

        urdf_path = urdf_resolved if urdf_resolved.exists() else urdf_original
        spawn_pos = tuple(self.robot_cfg.get("spawn_pos", [0.0, 0.0, 0.72]))
        spawn_quat = tuple(self.robot_cfg.get("spawn_quat", [1.0, 0.0, 0.0, 0.0]))

        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=str(urdf_path),
                pos=spawn_pos,
                quat=spawn_quat,
            )
        )

        # Video recording camera setup
        self.camera = None
        if self.record_video:
            cam_res = tuple(self.env_cfg.get("record_res", [1280, 720]))
            cam_pos = tuple(self.env_cfg.get("record_pos", [2.5, -2.5, 1.5]))
            cam_lookat = tuple(self.env_cfg.get("record_lookat", [0.0, 0.0, 0.6]))
            cam_fov = float(self.env_cfg.get("record_fov", 50))
            cam_env_idx = int(self.env_cfg.get("record_env_idx", 0))

            self.camera = self.scene.add_camera(
                res=cam_res,
                pos=cam_pos,
                lookat=cam_lookat,
                fov=cam_fov,
                GUI=False,
                env_idx=cam_env_idx,
            )

        # Build scene with vectorized environments
        env_spacing = tuple(self.env_cfg.get("env_spacing", [2.5, 2.5]))
        self.scene.build(n_envs=self.num_envs, env_spacing=env_spacing)

        # Attach camera tracking to robot if configured
        if self.camera is not None and bool(self.env_cfg.get("record_follow", True)):
            self.camera.follow_entity(self.robot)


        # Motor DOFs (revolute joints: indices 6 through 31, 26 joints total)
        self.motor_dofs = list(range(6, 32))
        self.num_actions = len(self.motor_dofs)

        # Set joint-group specific PD control gains
        self._setup_joint_pd_gains()

        # Action scale: alpha = 0.25 rad
        self.action_scale = float(self.robot_cfg.get("action_scale", 0.25))

        # Default nominal standing posture
        default_angles_dict = self.robot_cfg.get("default_joint_angles", {})
        default_angles_list = []
        for joint in self.robot.joints[1:]:
            default_angles_list.append(default_angles_dict.get(joint.name, 0.0))
        self.default_dof_pos = torch.tensor(default_angles_list, device=self.device, dtype=torch.float32)

        # Foot link indices for tracking & clearance
        self.left_foot_idx = 6   # left_ankle_roll_link
        self.right_foot_idx = 12  # right_ankle_roll_link

    def _setup_joint_pd_gains(self) -> None:
        """Configure tuned PD gains for each joint group."""
        kp_dict = self.robot_cfg.get("joint_kp", {})
        kd_dict = self.robot_cfg.get("joint_kd", {})
        default_kp = float(self.robot_cfg.get("default_kp", 80.0))
        default_kd = float(self.robot_cfg.get("default_kd", 3.0))

        kp_list = []
        kd_list = []
        for joint in self.robot.joints[1:]:
            name = joint.name
            # Match joint names to group
            matched_kp = default_kp
            matched_kd = default_kd
            for group, val in kp_dict.items():
                if group in name:
                    matched_kp = float(val)
                    break
            for group, val in kd_dict.items():
                if group in name:
                    matched_kd = float(val)
                    break
            kp_list.append(matched_kp)
            kd_list.append(matched_kd)

        self.base_kp = torch.tensor(kp_list, device=self.device, dtype=torch.float32)
        self.base_kd = torch.tensor(kd_list, device=self.device, dtype=torch.float32)

        self.robot.set_dofs_kp(self.base_kp, dofs_idx_local=self.motor_dofs)
        self.robot.set_dofs_kv(self.base_kd, dofs_idx_local=self.motor_dofs)

    def _init_buffers(self) -> None:
        """Initialize all GPU tensor buffers."""
        self.commands = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.command_time = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Action history (t, t-1, t-2) for 1st and 2nd order smoothness penalties
        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)

        # Joint states
        self.dof_pos = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.dof_vel = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.last_dof_vel = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.dof_torques = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)

        # Base states
        self.base_pos = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.base_quat = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self.base_lin_vel = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)

        # Feet states
        self.feet_pos = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_vel = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_contact = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)

        # Gait clock phase
        self.gait_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # Observation history buffer: (num_envs, history_len, single_obs_dim)
        self.obs_history_buf = torch.zeros(
            self.num_envs, self.history_len, self.single_obs_dim, device=self.device, dtype=torch.float32
        )

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        """
        Resample target velocity commands (vx, vy, wz).
        Strictly excludes deadbands:
          - lin_vel_x, lin_vel_y in [-0.3, 0.3] m/s
          - ang_vel_yaw in [-0.087266, 0.087266] rad/s (5 deg/s)
        """
        if len(env_ids) == 0:
            return

        n = len(env_ids)

        # lin_vel_x
        min_x, max_x = self.command_ranges["lin_vel_x"]
        db_x = self.deadband_lin_vel_x
        sign_x = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        pos_span_x = max(0.01, max_x - db_x)
        neg_span_x = max(0.01, -db_x - min_x)
        val_pos_x = db_x + torch.rand(n, device=self.device) * pos_span_x
        val_neg_x = -db_x - torch.rand(n, device=self.device) * neg_span_x
        vx = torch.where(sign_x > 0, val_pos_x, val_neg_x)

        # lin_vel_y
        min_y, max_y = self.command_ranges["lin_vel_y"]
        db_y = self.deadband_lin_vel_y
        sign_y = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        pos_span_y = max(0.01, max_y - db_y)
        neg_span_y = max(0.01, -db_y - min_y)
        val_pos_y = db_y + torch.rand(n, device=self.device) * pos_span_y
        val_neg_y = -db_y - torch.rand(n, device=self.device) * neg_span_y
        vy = torch.where(sign_y > 0, val_pos_y, val_neg_y)

        # ang_vel_yaw
        min_w, max_w = self.command_ranges["ang_vel_yaw"]
        db_w = self.deadband_ang_vel_yaw
        sign_w = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        pos_span_w = max(0.01, max_w - db_w)
        neg_span_w = max(0.01, -db_w - min_w)
        val_pos_w = db_w + torch.rand(n, device=self.device) * pos_span_w
        val_neg_w = -db_w - torch.rand(n, device=self.device) * neg_span_w
        wz = torch.where(sign_w > 0, val_pos_w, val_neg_w)

        self.commands[env_ids, 0] = vx
        self.commands[env_ids, 1] = vy
        self.commands[env_ids, 2] = wz
        self.command_time[env_ids] = 0.0

    def reset(self) -> TensorDict:
        """Reset all vectorized environments."""
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(all_ids)
        return self.get_observations()

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        """Reset specified environment instances."""
        if len(env_ids) == 0:
            return

        n = len(env_ids)

        # Reset base position and orientation with slight perturbation
        spawn_pos = torch.tensor(self.robot_cfg.get("spawn_pos", [0.0, 0.0, 0.72]), device=self.device)
        new_pos = spawn_pos.unsqueeze(0).repeat(n, 1)
        new_pos[:, 0] += (torch.rand(n, device=self.device) - 0.5) * 0.1
        new_pos[:, 1] += (torch.rand(n, device=self.device) - 0.5) * 0.1

        spawn_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(n, 1)

        self.robot.set_pos(new_pos, envs_idx=env_ids)
        self.robot.set_quat(spawn_quat, envs_idx=env_ids)

        # Reset joint positions with slight random noise around default posture
        dof_noise = (torch.rand((n, self.num_actions), device=self.device) - 0.5) * 0.05
        init_dof_pos = self.default_dof_pos.unsqueeze(0).repeat(n, 1) + dof_noise

        self.robot.set_dofs_position(init_dof_pos, dofs_idx_local=self.motor_dofs, envs_idx=env_ids)
        self.robot.zero_all_dofs_velocity(envs_idx=env_ids)

        # Reset buffers for reset environments
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = False
        self.timeout_buf[env_ids] = False
        self.gait_phase[env_ids] = torch.rand(n, device=self.device) * 2.0 * torch.pi

        # Apply domain randomization reset
        self.domain_rand.reset_idx(env_ids)

        # Resample velocity commands
        self._resample_commands(env_ids)

        # Update initial states and initialize observation history
        self._update_state_tensors()
        init_obs = self._get_single_frame_obs()
        for h in range(self.history_len):
            self.obs_history_buf[env_ids, h, :] = init_obs[env_ids]

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """
        Advance simulation by decimation physics steps.
        Actions are clamp-bounded and mapped to target joint angles.
        """
        self.actions = torch.clamp(actions, -1.0, 1.0)

        # Scale actions by per-env PD gain multipliers (DR) and action scale
        effective_action = self.actions * self.domain_rand.kp_multipliers
        target_dof_pos = self.default_dof_pos.unsqueeze(0) + self.action_scale * effective_action

        # Step physics with decimation
        for _ in range(self.decimation):
            self.robot.control_dofs_position(target_dof_pos, dofs_idx_local=self.motor_dofs)
            self.scene.step()

        # Update environment states
        self.episode_length_buf += 1
        self.command_time += self.dt
        self.gait_phase = (self.gait_phase + 2.0 * torch.pi * self.gait_freq * self.dt) % (2.0 * torch.pi)

        # Periodic command resampling
        resample_mask = self.command_time >= self.resampling_time_s
        resample_ids = torch.nonzero(resample_mask).squeeze(-1)
        if len(resample_ids) > 0:
            self._resample_commands(resample_ids)

        # Periodic push perturbation (DR)
        self.domain_rand.update_pushes(self.dt)

        # Refresh state tensors from Genesis
        self._update_state_tensors()

        # Update observation history: shift older observations and append current
        current_obs = self._get_single_frame_obs()
        self.obs_history_buf = torch.roll(self.obs_history_buf, shifts=-1, dims=1)
        self.obs_history_buf[:, -1, :] = current_obs

        # Compute rewards and terminations
        self._compute_rewards()
        self._check_termination()

        # Preserve termination mask BEFORE auto-resetting
        resets_to_return = self.reset_buf.clone()

        # Auto-reset terminated environments
        env_ids_to_reset = torch.nonzero(self.reset_buf).squeeze(-1)
        if len(env_ids_to_reset) > 0:
            self.reset_idx(env_ids_to_reset)

        # Update action and velocity history
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)

        obs_dict = self.get_observations()
        return obs_dict, self.rew_buf, resets_to_return, self.extras

    def _update_state_tensors(self) -> None:
        """Query state tensors directly from Genesis on GPU."""
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_lin_vel = self.robot.get_vel()
        self.base_ang_vel = self.robot.get_ang()

        # Query motor joint positions, velocities & torques
        all_dof_pos = self.robot.get_dofs_position()
        all_dof_vel = self.robot.get_dofs_velocity()
        all_dof_forces = self.robot.get_dofs_force()
        self.dof_pos = all_dof_pos[:, self.motor_dofs]
        self.dof_vel = all_dof_vel[:, self.motor_dofs]
        self.dof_torques = all_dof_forces[:, self.motor_dofs]

        # Query foot links position, velocity, and contact force
        all_links_pos = self.robot.get_links_pos()
        all_links_vel = self.robot.get_links_vel()
        all_contact_forces = self.robot.get_links_net_contact_force()

        # Left foot (link 6) and right foot (link 12)
        foot_indices = [self.left_foot_idx, self.right_foot_idx]
        self.feet_pos = all_links_pos[:, foot_indices, :]
        self.feet_vel = all_links_vel[:, foot_indices, :]
        foot_contact_forces = all_contact_forces[:, foot_indices, :]

        # Foot contact detection: vertical normal force > 3.0 N (sensitive detection to prevent dragging)
        self.feet_contact = foot_contact_forces[:, :, 2] > 3.0


    def _get_single_frame_obs(self) -> torch.Tensor:
        """
        Compute single frame observation vector (94 dimensions):
          1. Commands (vx_cmd, vy_cmd, wz_cmd): (N, 3)
          2. Projected gravity vector (gx, gy, gz): (N, 3)
          3. Base local angular velocity: (N, 3)
          4. Base local linear velocity: (N, 3)
          5. Joint position errors (q - q_default): (N, 26)
          6. Joint velocities: (N, 26)
          7. Previous actions: (N, 26)
          8. Dual gait clock signals [sin(phi_L), cos(phi_L), sin(phi_R), cos(phi_R)]: (N, 4)
        """
        # Local velocities
        base_lin_vel_local = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        base_ang_vel_local = quat_rotate_inverse(self.base_quat, self.base_ang_vel)

        # Projected gravity vector in local base frame
        projected_gravity = get_gravity_orientation(self.base_quat)

        # Dual gait clock (left foot phi, right foot phi + pi)
        phi_l = self.gait_phase
        phi_r = self.gait_phase + torch.pi
        gait_clock = torch.stack(
            [torch.sin(phi_l), torch.cos(phi_l), torch.sin(phi_r), torch.cos(phi_r)], dim=-1
        )

        # Joint errors
        dof_pos_err = self.dof_pos - self.default_dof_pos.unsqueeze(0)

        # Concatenate single-frame observation
        obs = torch.cat(
            [
                self.commands * float(self.obs_scales.get("commands", 1.0)),
                projected_gravity,
                base_ang_vel_local * float(self.obs_scales.get("ang_vel", 0.25)),
                base_lin_vel_local * float(self.obs_scales.get("lin_vel", 2.0)),
                dof_pos_err * float(self.obs_scales.get("dof_pos", 1.0)),
                self.dof_vel * float(self.obs_scales.get("dof_vel", 0.05)),
                self.actions,
                gait_clock,
            ],
            dim=-1,
        )
        return obs

    def get_observations(self) -> TensorDict:
        """
        Assemble history-stacked observation TensorDict for policy and critic.
        Output dimension: single_obs_dim * history_len (94 * 4 = 376)
        """
        flat_history = self.obs_history_buf.reshape(self.num_envs, -1)
        self.obs_buf = TensorDict({"policy": flat_history}, batch_size=[self.num_envs], device=self.device)
        return self.obs_buf

    def _compute_rewards(self) -> None:
        """
        Compute kernel-based task tracking rewards and regularization penalties.
        Follows SOTA humanoid RL reward designs (ASAP, Humanoid-Gym, RuN).
        """
        w = self.reward_weights

        # Local velocities
        base_lin_vel_local = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        base_ang_vel_local = quat_rotate_inverse(self.base_quat, self.base_ang_vel)

        # 1. Task Rewards: Linear velocity tracking (xy) with exponential kernel
        lin_vel_err = torch.sum(torch.square(self.commands[:, :2] - base_lin_vel_local[:, :2]), dim=1)
        r_lin_vel = torch.exp(-lin_vel_err / float(w.get("tracking_sigma_v", 0.25)))

        # 2. Task Rewards: Angular velocity tracking (yaw) with exponential kernel
        ang_vel_err = torch.square(self.commands[:, 2] - base_ang_vel_local[:, 2])
        r_ang_vel = torch.exp(-ang_vel_err / float(w.get("tracking_sigma_w", 0.25)))

        # 3. Task Rewards: Gait phase matched foot contact
        # Stance phase: sin(phi) > 0 for Left foot, sin(phi + pi) > 0 for Right foot
        expected_contact_l = torch.sin(self.gait_phase) > 0.0
        expected_contact_r = torch.sin(self.gait_phase + torch.pi) > 0.0
        contact_match_l = (self.feet_contact[:, 0] == expected_contact_l).float()
        contact_match_r = (self.feet_contact[:, 1] == expected_contact_r).float()
        r_feet_contact = 0.5 * (contact_match_l + contact_match_r)

        # 4. Alive / Survival bonus
        r_alive = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)

        # 5. Regularization: 1st-order action rate penalty: -||a_t - a_{t-1}||^2
        p_action_rate = torch.sum(torch.square(self.actions - self.last_actions), dim=1)

        # 6. Regularization: 2nd-order action smoothness penalty: -||a_t - 2a_{t-1} + a_{t-2}||^2
        action_2nd_diff = self.actions - 2.0 * self.last_actions + self.last_last_actions
        p_action_smoothness = torch.sum(torch.square(action_2nd_diff), dim=1)

        # 7. Regularization: Joint acceleration & velocity penalties
        dof_acc = (self.dof_vel - self.last_dof_vel) / self.dt
        p_dof_acc = torch.sum(torch.square(dof_acc), dim=1)
        p_dof_vel = torch.sum(torch.square(self.dof_vel), dim=1)

        # 8. Regularization: Torque / Energy cost penalty: -||tau||^2
        p_dof_torques = torch.sum(torch.square(self.dof_torques), dim=1)

        # 9. Regularization: Orientation / Projected gravity XY alignment: -||g_xy||^2
        projected_gravity = get_gravity_orientation(self.base_quat)
        p_orientation = torch.sum(torch.square(projected_gravity[:, :2]), dim=1)

        # 10. Regularization: Feet slip penalty (horizontal velocity while in contact)
        feet_xy_vel_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=-1)
        p_feet_slip = torch.sum(self.feet_contact.float() * feet_xy_vel_sq, dim=-1)

        # 11. Regularization: Feet clearance penalty (swing foot below target clearance)
        target_clearance = float(w.get("feet_target_clearance", 0.08))
        feet_height = self.feet_pos[:, :, 2]
        swing_l = (~expected_contact_l).float()
        swing_r = (~expected_contact_r).float()
        clearance_err_l = torch.square(torch.clamp(target_clearance - feet_height[:, 0], min=0.0))
        clearance_err_r = torch.square(torch.clamp(target_clearance - feet_height[:, 1], min=0.0))
        p_feet_clearance = swing_l * clearance_err_l + swing_r * clearance_err_r

        # 12. Biomechanical: Base height deviation & vertical bounce velocity
        nominal_h = float(w.get("nominal_base_height", 0.71))
        p_base_height = torch.square(self.base_pos[:, 2] - nominal_h)
        p_lin_vel_z = torch.square(base_lin_vel_local[:, 2])

        # 13. Biomechanical: Knee anti-crouch penalty (straight-knee stance promotion)
        knee_angles = self.dof_pos[:, [3, 9]]  # left_knee (3), right_knee (9)
        nominal_knee = float(w.get("nominal_knee_angle", 0.40))
        p_knee_crouch = torch.sum(torch.square(torch.clamp(knee_angles - nominal_knee, min=0.0)), dim=-1)

        # 14. Biomechanical: Nominal posture regularization (legs and upper body)
        dof_err = self.dof_pos - self.default_dof_pos.unsqueeze(0)
        p_dof_pos_legs = torch.sum(torch.square(dof_err[:, :12]), dim=1)
        p_dof_pos_upper = torch.sum(torch.square(dof_err[:, 12:]), dim=1)

        # Total weighted reward
        self.rew_buf = (
            float(w.get("tracking_lin_vel", 2.5)) * r_lin_vel
            + float(w.get("tracking_ang_vel", 1.5)) * r_ang_vel
            + float(w.get("feet_contact", 1.0)) * r_feet_contact
            + float(w.get("alive", 1.5)) * r_alive
            + float(w.get("action_rate", -0.035)) * p_action_rate
            + float(w.get("action_smoothness", -0.04)) * p_action_smoothness
            + float(w.get("dof_acc", -1.0e-6)) * p_dof_acc
            + float(w.get("dof_vel", -1.0e-4)) * p_dof_vel
            + float(w.get("dof_torques", -2.0e-5)) * p_dof_torques
            + float(w.get("orientation", -3.0)) * p_orientation
            + float(w.get("feet_slip", -0.75)) * p_feet_slip
            + float(w.get("feet_clearance", -5.0)) * p_feet_clearance
            + float(w.get("base_height", -12.0)) * p_base_height
            + float(w.get("knee_crouch", -3.0)) * p_knee_crouch
            + float(w.get("dof_pos_legs", -0.4)) * p_dof_pos_legs
            + float(w.get("dof_pos_upper", -1.5)) * p_dof_pos_upper
            + float(w.get("lin_vel_z", -1.5)) * p_lin_vel_z
        )

        # Log episode metrics in extras
        self.extras["episode"] = {
            "rew_lin_vel": torch.mean(r_lin_vel).item(),
            "rew_ang_vel": torch.mean(r_ang_vel).item(),
            "rew_feet_contact": torch.mean(r_feet_contact).item(),
            "pen_action_rate": torch.mean(p_action_rate).item(),
            "pen_action_smoothness": torch.mean(p_action_smoothness).item(),
            "pen_dof_torques": torch.mean(p_dof_torques).item(),
            "pen_orientation": torch.mean(p_orientation).item(),
            "pen_feet_slip": torch.mean(p_feet_slip).item(),
            "pen_feet_clearance": torch.mean(p_feet_clearance).item(),
            "pen_knee_crouch": torch.mean(p_knee_crouch).item(),
            "pen_base_height": torch.mean(p_base_height).item(),
            "pen_dof_pos_upper": torch.mean(p_dof_pos_upper).item(),
        }


    def _check_termination(self) -> None:
        """
        Check early termination criteria:
          - Pelvis height < 0.62m (strict fall-down & anti-crouch check)
          - Excessive tilt: |roll| > 0.35 rad (20 deg) or |pitch| > 0.35 rad (20 deg)
          - Episode timeout
        """
        min_height = float(self.term_cfg.get("min_base_height", 0.62))
        max_roll = float(self.term_cfg.get("max_roll", 0.35))
        max_pitch = float(self.term_cfg.get("max_pitch", 0.35))


        rpy = quat_to_rpy(self.base_quat)
        roll = torch.abs(rpy[:, 0])
        pitch = torch.abs(rpy[:, 1])
        height = self.base_pos[:, 2]

        fall_down = height < min_height
        excess_tilt = (roll > max_roll) | (pitch > max_pitch)

        # Episode timeouts
        self.timeout_buf = self.episode_length_buf >= self.max_episode_length

        self.reset_buf = fall_down | excess_tilt | self.timeout_buf
        self.extras["time_outs"] = self.timeout_buf.clone()
        self.extras["fall_down"] = fall_down.clone()
        self.extras["excess_tilt"] = excess_tilt.clone()
