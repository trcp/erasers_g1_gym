"""Action term that holds joints at their default pose (zero-dimensional)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["JointPositionHoldAction", "JointPositionHoldActionCfg"]


class JointPositionHoldAction(JointPositionAction):
  """Keeps the selected joints at ``default_joint_pos`` with the PD actuators.

  The term contributes 0 dimensions to the policy action, so the policy does not
  control these joints. Without it, mjlab resets the position target of joints that
  no action term writes to 0 rad (e.g. arms hanging straight down).
  Later, the target can be replaced by an external command (teleoperation, VLA...).
  """

  @property
  def action_dim(self) -> int:
    return 0

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    ids = self._target_ids
    target = (
      self._entity.data.default_joint_pos[:, ids] - self._entity.data.encoder_bias[:, ids]
    )
    self._entity.set_joint_position_target(target, joint_ids=ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    pass


@dataclass(kw_only=True)
class JointPositionHoldActionCfg(JointPositionActionCfg):
  """Config for :class:`JointPositionHoldAction`."""

  def build(self, env: ManagerBasedRlEnv) -> JointPositionHoldAction:
    return JointPositionHoldAction(self, env)
