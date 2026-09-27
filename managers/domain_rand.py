"""
Domain Randomization Manager for Unitree R1 in Genesis World.
Applies physical property randomization (mass, CoM, PD gain scaling, push perturbations).
"""

from typing import Any

import torch


class DomainRandManager:
    """
    Manages domain randomization parameters across vectorized environments.
    """

    def __init__(self, robot: Any, num_envs: int, cfg: dict[str, Any], device: torch.device):
        self.robot = robot
        self.num_envs = num_envs
        self.cfg = cfg
        self.device = device

        self.randomize_friction = self.cfg.get("randomize_friction", True)
        self.friction_range = self.cfg.get("friction_range", [0.5, 1.2])

        self.randomize_mass = self.cfg.get("randomize_base_mass", True)
        self.added_mass_range = self.cfg.get("added_mass_range", [-0.10, 0.10])

        self.randomize_com = self.cfg.get("randomize_com", True)
        self.com_displacement_range = self.cfg.get("com_displacement_range", [-0.015, 0.015])

        self.randomize_gains = self.cfg.get("randomize_gains", True)
        self.gain_mult_range = self.cfg.get("gain_multiplier_range", [0.9, 1.1])

        self.push_robots = self.cfg.get("push_robots", True)
        self.push_interval_s = float(self.cfg.get("push_interval_s", 5.0))
        self.max_push_vel_xy = float(self.cfg.get("max_push_vel_xy", 0.4))

        # Cache baseline physical parameters
        self.default_masses = self.robot.get_links_mass().clone()
        self.default_com = self.robot.get_links_COM().clone()

        # Allocate per-environment PD gain multipliers: (num_envs, 1)
        self.kp_multipliers = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.float32)
        self.kd_multipliers = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.float32)

        # Push timer per environment
        self.push_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

    def init_domain_randomization(self) -> None:
        """Apply global property randomizations once during setup."""
        if self.randomize_mass:
            # Vary overall link masses by +/- 10%
            scale = 1.0 + (torch.rand(self.default_masses.shape, device=self.device) * (self.added_mass_range[1] - self.added_mass_range[0]) + self.added_mass_range[0])
            self.robot.set_links_mass(self.default_masses * scale)

        if self.randomize_com:
            # Randomize link CoMs by +/- 1.5 cm
            offset = (torch.rand(self.default_com.shape, device=self.device) * (self.com_displacement_range[1] - self.com_displacement_range[0]) + self.com_displacement_range[0])
            self.robot.set_links_COM(self.default_com + offset)

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        """Randomize parameters for reset environments."""
        if len(env_ids) == 0:
            return

        n = len(env_ids)

        # Randomize PD gain multipliers per environment [0.9, 1.1]
        if self.randomize_gains:
            low, high = self.gain_mult_range
            self.kp_multipliers[env_ids] = low + torch.rand(n, 1, device=self.device) * (high - low)
            self.kd_multipliers[env_ids] = low + torch.rand(n, 1, device=self.device) * (high - low)

        # Reset push timer with random offsets
        self.push_timer[env_ids] = torch.rand(n, device=self.device) * self.push_interval_s

    def update_pushes(self, dt: float) -> None:
        """Apply random velocity perturbations (push forces) periodically."""
        if not self.push_robots:
            return

        self.push_timer += dt
        push_mask = self.push_timer >= self.push_interval_s
        push_ids = torch.nonzero(push_mask).squeeze(-1)

        if len(push_ids) > 0:
            n = len(push_ids)
            curr_vel = self.robot.get_vel(envs_idx=push_ids)
            # Add random delta velocity in XY plane
            delta_vx = (torch.rand(n, device=self.device) * 2.0 - 1.0) * self.max_push_vel_xy
            delta_vy = (torch.rand(n, device=self.device) * 2.0 - 1.0) * self.max_push_vel_xy
            curr_vel[:, 0] += delta_vx
            curr_vel[:, 1] += delta_vy

            self.robot.set_dofs_velocity(curr_vel, dofs_idx_local=[0, 1, 2], envs_idx=push_ids)
            self.push_timer[push_ids] = 0.0
