"""屈伸ポリシー (Unitree-G1-23Dof-Squat / -Squat-Upright) の数値評価スクリプト。

画面を出さずに、目標高さごとに多数の個体を同時に動かして以下を測る:
  - 精度    : 目標高さに落ち着いたあとの誤差 (平均 / 最大)
  - 応答    : 整定時間 (誤差が tol 以内に入って出なくなるまで) / 行き過ぎ量
  - 姿勢    : 胴体の傾き (保持中の平均 / 最大 / 前傾の符号付き) / 足裏の傾き (かかと浮き)
  - 安定性  : 転倒率 / 両足接地率 / 足のずれ / 足首の可動域の余裕
  - 負荷    : 股関節・膝・足首のピークトルク (上限に対する %) / 保持中の膝トルク

1 試行の流れ (全個体共通):
  [立位 stand-s 秒] -> [目標高さへ, hold-s 秒保持] -> [立位へ戻る, return-s 秒]
指令の変え方は 2 通り:
  step : 一瞬で切り替える (学習時と同じ)
  ramp : rate [m/s] で変化させる (C++ デプロイ側 max_rate と同じ)

押しテスト: --push-speed 0.3 で、保持区間の中央に骨盤へ水平速度 0.3 m/s を加える (8 方位均等)。

使い方 (リポジトリのルートで):
  # 最新の run の最新 .pt を評価 (既定は上体直立タスク。v1 は --task Unitree-G1-23Dof-Squat)
  CUDA_VISIBLE_DEVICES=1 pixi run -e mjlab python -m tasks.mjlab_eval_squat
  # 特定の .pt (複数可)
  pixi run -e mjlab python -m tasks.mjlab_eval_squat --checkpoint-files logs/.../model_2000.pt logs/.../model_3000.pt
  # 最新 run の 500 iter ごと + 最後
  pixi run -e mjlab python -m tasks.mjlab_eval_squat --every 500

結果は <run_dir>/eval/ に保存する (summary.csv, per_env_*.csv, traces_*.npz, *.png)。
既存ファイルは同名なら上書きする。学習ファイル (.pt) には触らない。
"""

from __future__ import annotations

import csv
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

STAND_H = 0.78  # main() で env 設定の standing_height に置き換える


@dataclass(frozen=True)
class EvalConfig:
  task: str = "Unitree-G1-23Dof-Squat-Upright"
  """評価するタスク (env 設定とログフォルダが決まる)。v1 は Unitree-G1-23Dof-Squat。"""
  checkpoint_files: tuple[str, ...] = ()
  """評価する .pt。省略時は run_dir の最新 (または --every で複数)。"""
  run_dir: str | None = None
  """学習ログのフォルダ。省略時は logs/rsl_rl/<タスクの experiment_name> の最新。"""
  every: int | None = None
  """run_dir 内の model_N.pt を N % every == 0 で間引いて評価 (最後のものは必ず含む)。"""
  heights: tuple[float, ...] = ()
  """目標の骨盤高さ [m]。省略時はタスクの学習範囲を 6 等分 (v1: 0.55〜0.78, Upright: 0.58〜0.78)。"""
  envs_per_height: int = 32
  mode: Literal["step", "ramp", "both"] = "both"
  rate: float = 0.3
  """ramp モードの指令変化速度 [m/s] (deploy.yaml の max_rate と揃える)。"""
  stand_s: float = 2.0
  hold_s: float = 4.0
  return_s: float = 3.0
  tol: float = 0.02
  """整定判定の許容誤差 [m]。"""
  ss_window_s: float = 1.0
  """定常誤差を測る区間 (各区間の最後の何秒か)。"""
  seed: int = 0
  device: str | None = None
  out_dir: str | None = None
  """保存先。省略時は <run_dir>/eval。"""
  plot: bool = True
  """matplotlib があれば高さの時系列グラフを保存する。"""
  push_speed: float = 0.0
  """>0 で押しテスト: 保持区間の中央で骨盤に水平速度 [m/s] を加える (方向は個体ごとに 8 方位で均等)。"""
  agent: Literal["trained", "zero"] = "trained"
  """zero: 行動 0 (= default 姿勢を PD で保持) の比較用ベースライン。スクリプトの動作確認にも使える。"""
  lean_deg: float | None = None
  """前傾タスク (…-Lean-V1 など) 用: 保持区間で指令する上体の前傾 [deg]。立位区間・戻り区間は 0。
  高さの指令は standing - height_drop_per_rad * 前傾 で頭打ちにする (学習時と同じ)。"""
  lean_rate_deg: float = 20.0
  """前傾指令の変化速度 [deg/s] (step モードでも前傾は常にこの速さで変える)。"""
  backpack_kg: float | None = None
  """背中の重りつきタスク (…-Lean-V3 / V4 系) 用: 重りの質量 [kg] を全個体で固定する (0 = PC なし)。
  省略時は学習と同じ分布で個体ごとにばらつく。重心の位置は常にばらつく。"""


# --------------------------------------------------------------------------- utils


def _model_iter(p: Path) -> int:
  m = re.search(r"model_(\d+)\.pt$", p.name)
  return int(m.group(1)) if m else -1


def _resolve_checkpoints(cfg: EvalConfig, experiment_name: str) -> tuple[list[Path], Path]:
  if cfg.checkpoint_files:
    ckpts = [Path(c).resolve() for c in cfg.checkpoint_files]
    for c in ckpts:
      if not c.exists():
        raise FileNotFoundError(c)
    return ckpts, ckpts[-1].parent

  if cfg.run_dir is not None:
    run_dir = Path(cfg.run_dir).resolve()
  else:
    root = (Path("logs") / "rsl_rl" / experiment_name).resolve()
    runs = sorted([d for d in root.iterdir() if d.is_dir()]) if root.exists() else []
    if not runs:
      raise FileNotFoundError(f"学習ログが見つかりません: {root}")
    run_dir = runs[-1]
  models = sorted(run_dir.glob("model_*.pt"), key=_model_iter)
  if not models:
    raise FileNotFoundError(f".pt がありません: {run_dir}")
  if cfg.every:
    picked = [m for m in models if _model_iter(m) % cfg.every == 0]
    if models[-1] not in picked:
      picked.append(models[-1])
    return picked, run_dir
  return [models[-1]], run_dir


def _z_axis(quat_wxyz: torch.Tensor) -> torch.Tensor:
  """Body z-axis in world frame from (w, x, y, z) quaternions. (..., 4) -> (..., 3)."""
  w, x, y, z = quat_wxyz.unbind(-1)
  return torch.stack(
    (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1
  )


def _x_axis(quat_wxyz: torch.Tensor) -> torch.Tensor:
  """Body x-axis (forward) in world frame. (..., 4) -> (..., 3)."""
  w, x, y, z = quat_wxyz.unbind(-1)
  return torch.stack(
    (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1
  )


def _tilt_deg(quat_wxyz: torch.Tensor) -> torch.Tensor:
  """Angle between the body z-axis and world up [deg]."""
  return torch.rad2deg(torch.acos(_z_axis(quat_wxyz)[..., 2].clamp(-1, 1)))


def _profile(
  mode: str, t: float, target: torch.Tensor, cfg: EvalConfig
) -> torch.Tensor:
  """Command height for every env at time t (s)."""
  t1 = cfg.stand_s
  t2 = cfg.stand_s + cfg.hold_s
  stand = torch.full_like(target, STAND_H)
  if t < t1:
    return stand
  if mode == "step":
    return target if t < t2 else stand
  # ramp
  if t < t2:
    return torch.maximum(target, stand - cfg.rate * (t - t1))
  # 保持時間が短く目標に届かなかった場合も、そのときの指令値から戻す
  down_end = torch.maximum(target, stand - cfg.rate * cfg.hold_s)
  return torch.minimum(stand, down_end + cfg.rate * (t - t2))


def _settle_time(err: torch.Tensor, tol: float, dt: float) -> torch.Tensor:
  """err: (T, N) |z - final target| within one phase. First time after which err stays < tol."""
  ok = (err < tol).float()
  # stays_ok[t] = 1 if ok for all t' >= t
  stays_ok = torch.flip(torch.cumprod(torch.flip(ok, [0]), 0), [0])
  T = err.shape[0]
  idx = torch.argmax(stays_ok, dim=0)  # first 1 (0 if none -> check)
  never = stays_ok[-1] < 0.5
  st = idx.float() * dt
  st[never] = float("nan")
  del T
  return st


def _nanmean(x: np.ndarray) -> float:
  x = x[~np.isnan(x)]
  return float(x.mean()) if x.size else float("nan")


def _nanmax(x: np.ndarray) -> float:
  x = x[~np.isnan(x)]
  return float(x.max()) if x.size else float("nan")


# --------------------------------------------------------------------------- core


def run_episode(env, policy, cfg: EvalConfig, mode: str, targets: torch.Tensor, info: dict,
                group_targets: torch.Tensor | None = None):
  """Run one evaluation episode for all envs. Returns per-env metrics + traces.

  targets: 実際に指令する高さ。group_targets: 集計用の名目の高さ (前傾で頭打ちにした場合)。
  """
  base = env.unwrapped
  robot = base.scene["robot"]
  contact = base.scene["feet_ground_contact"]
  cmd_term = base.command_manager.get_term("squat")
  dt = base.step_dt
  n = targets.shape[0]
  dev = targets.device

  t1 = int(round(cfg.stand_s / dt))
  t2 = t1 + int(round(cfg.hold_s / dt))
  T = t2 + int(round(cfg.return_s / dt))
  w = int(round(cfg.ss_window_s / dt))

  has_target = hasattr(cmd_term, "target")  # Upright: 指令は target に向かって動くので両方を上書き
  use_lean = cfg.lean_deg is not None
  lean_goal = math.radians(cfg.lean_deg) if use_lean else 0.0
  lean_step = math.radians(cfg.lean_rate_deg) * dt
  lean_now = 0.0

  def set_lean(v: float):
    if use_lean:
      cmd_term.lean_command[:, 0] = v
      cmd_term.lean_target[:, 0] = v

  def set_cmd(c: torch.Tensor):
    cmd_term.height_command[:, 0] = c
    if has_target:
      cmd_term.target[:, 0] = c

  torch.manual_seed(cfg.seed)
  env.reset()
  set_cmd(torch.full_like(targets, STAND_H))
  set_lean(0.0)
  base.observation_manager.compute(update_history=True)  # refresh cached obs with the new command
  obs = env.get_observations()

  z_tr = torch.zeros(T, n, device=dev)
  c_tr = torch.zeros(T, n, device=dev)
  fallen = torch.zeros(n, dtype=torch.bool, device=dev)
  both_contact = torch.zeros(n, device=dev)
  peak = {k: torch.zeros(n, device=dev) for k in info["groups"]}
  knee_hold = torch.zeros(n, device=dev)
  foot_tilt_max = torch.zeros(n, device=dev)
  foot_tilt_hold = torch.zeros(n, device=dev)
  torso_tilt_max = torch.zeros(n, device=dev)
  torso_tilt_hold = torch.zeros(n, device=dev)
  torso_pitch_hold = torch.zeros(n, device=dev)
  lean_err_hold = torch.zeros(n, device=dev)
  ankle_margin = torch.full((n,), float("inf"), device=dev)
  foot_drift_max = torch.zeros(n, device=dev)
  foot_ref = None
  pelvis_ref = None

  t_push = t1 + (t2 - t1) // 2
  push_dir = torch.arange(n, device=dev) % 8 * (2 * math.pi / 8)

  # NOTE: inference_mode だと env 内部バッファが inference tensor になり reset で落ちるので no_grad
  with torch.no_grad():
    for k in range(T):
      t = k * dt
      cmd = _profile(mode, t, targets, cfg)
      set_cmd(cmd)
      goal = lean_goal if t1 <= k < t2 else 0.0
      lean_now += max(-lean_step, min(lean_step, goal - lean_now))
      set_lean(lean_now)
      if cfg.push_speed > 0.0 and k == t_push:
        vel = robot.data.root_link_vel_w.clone()
        vel[:, 0] += cfg.push_speed * torch.cos(push_dir)
        vel[:, 1] += cfg.push_speed * torch.sin(push_dir)
        robot.write_root_link_velocity_to_sim(vel)
      actions = policy(obs)
      obs, _, dones, _ = env.step(actions)
      # A fall resets that env: mask it from here on.
      fallen |= dones.bool()

      z = robot.data.root_link_pos_w[:, 2]
      z_tr[k] = z
      c_tr[k] = cmd

      feet_pos = robot.data.site_pos_w[:, info["foot_site_ids"], :2]  # (n, 2, 2)
      quat = robot.data.body_link_quat_w
      feet_tilt = _tilt_deg(quat[:, info["ankle_body_ids"], :]).max(dim=1).values  # 水平からの足裏の傾き
      torso_q = quat[:, info["torso_body_id"], :]
      torso_tilt = _tilt_deg(torso_q)
      torso_pitch = torch.rad2deg(torch.asin((-_x_axis(torso_q)[:, 2]).clamp(-1, 1)))  # + = 前傾
      if k == t1 - 1:  # end of standing phase -> references
        foot_ref = feet_pos.clone()
        pelvis_ref = robot.data.root_link_pos_w[:, :2].clone()
      if k >= t1:
        found = contact.data.found  # (n, 2)
        both_contact += ((found > 0).all(dim=1)).float()
        f = robot.data.actuator_force.abs()
        for g, ids in info["groups"].items():
          peak[g] = torch.maximum(peak[g], f[:, ids].max(dim=1).values)
        if t2 - w <= k < t2:
          knee_hold += f[:, info["groups"]["knee"]].mean(dim=1)
          foot_tilt_hold += feet_tilt
          torso_tilt_hold += torso_tilt
          torso_pitch_hold += torso_pitch
          lean_err_hold += (torso_pitch - math.degrees(lean_now)).abs()
          q_ank = robot.data.joint_pos[:, info["ankle_joint_ids"]]
          margin = torch.rad2deg(q_ank - info["ankle_soft_lower"]).min(dim=1).values
          ankle_margin = torch.minimum(ankle_margin, margin)
        foot_tilt_max = torch.maximum(foot_tilt_max, feet_tilt)
        torso_tilt_max = torch.maximum(torso_tilt_max, torso_tilt)
        drift = torch.linalg.norm(feet_pos - foot_ref, dim=-1).max(dim=1).values
        foot_drift_max = torch.maximum(foot_drift_max, drift)

    pelvis_drift = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - pelvis_ref, dim=-1)

  down = z_tr[t1:t2]
  up = z_tr[t2:T]
  err_down = (down - targets).abs()
  err_up = (up - STAND_H).abs()

  m = {
    "down_err_mean_cm": err_down[-w:].mean(0) * 100,
    "down_err_max_cm": err_down[-w:].max(0).values * 100,
    "down_bias_cm": (down[-w:] - targets).mean(0) * 100,  # + = 浅い (目標より高い)
    "down_settle_s": _settle_time(err_down, cfg.tol, dt),
    "down_overshoot_cm": torch.clamp(targets - down.min(0).values, min=0) * 100,
    "up_err_mean_cm": err_up[-w:].mean(0) * 100,
    "up_settle_s": _settle_time(err_up, cfg.tol, dt),
    "up_overshoot_cm": torch.clamp(up.max(0).values - STAND_H, min=0) * 100,
    "both_feet_contact_pct": both_contact / (T - t1) * 100,
    "foot_drift_cm": foot_drift_max * 100,
    "pelvis_drift_cm": pelvis_drift * 100,
    "foot_tilt_hold_deg": foot_tilt_hold / w,
    "foot_tilt_max_deg": foot_tilt_max,
    "torso_tilt_hold_deg": torso_tilt_hold / w,
    "torso_tilt_peak_deg": torso_tilt_max,
    "torso_pitch_hold_deg": torso_pitch_hold / w,
    "lean_err_deg": lean_err_hold / w,
    "ankle_margin_deg": ankle_margin,
    "knee_hold_Nm": knee_hold / w,
  }
  for g in info["groups"]:
    m[f"{g}_peak_Nm"] = peak[g]
    m[f"{g}_peak_pct"] = peak[g] / info["limits"][g] * 100

  out = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in m.items()}
  fallen_np = fallen.cpu().numpy()
  for k in out:
    out[k][fallen_np] = np.nan
  out["fallen"] = fallen_np.astype(np.float64)
  out["target"] = (targets if group_targets is None else group_targets).cpu().numpy()
  traces = {"z": z_tr.cpu().numpy(), "cmd": c_tr.cpu().numpy(), "dt": dt}
  return out, traces


SUMMARY_COLS = [
  ("down_err_mean_cm", "誤差cm"),
  ("down_err_max_cm", "最大cm"),
  ("down_settle_s", "整定s"),
  ("torso_tilt_hold_deg", "胴傾deg"),
  ("torso_pitch_hold_deg", "前傾deg"),
  ("lean_err_deg", "前傾誤差"),
  ("torso_tilt_peak_deg", "胴peak"),
  ("foot_tilt_hold_deg", "足傾deg"),
  ("foot_tilt_max_deg", "足peak"),
  ("foot_drift_cm", "足ずれcm"),
  ("ankle_margin_deg", "足首余裕"),
  ("knee_peak_pct", "膝peak%"),
  ("knee_hold_Nm", "膝保持Nm"),
  ("both_feet_contact_pct", "両足接地%"),
]
# 高さ別・ALL の集計方法 (それ以外は個体の平均)
_AGG_MAX = ("down_err_max_cm", "foot_tilt_max_deg")
_AGG_MIN = ("ankle_margin_deg",)


def _agg(key: str, vals: np.ndarray) -> float:
  if key in _AGG_MAX or key.endswith("_peak_pct") or key.endswith("_peak_Nm"):
    return _nanmax(vals)
  if key in _AGG_MIN:
    v = vals[~np.isnan(vals)]
    return float(v.min()) if v.size else float("nan")
  return _nanmean(vals)


def summarize(res: dict, heights: tuple[float, ...]) -> list[dict]:
  rows = []
  tgt = res["target"]
  groups = [(f"{h:.2f}", np.isclose(tgt, h)) for h in heights] + [("ALL", np.ones_like(tgt, bool))]
  for name, mask in groups:
    row = {"height": name, "n": int(mask.sum()), "fall_pct": float(res["fallen"][mask].mean() * 100)}
    moving = mask & (tgt < STAND_H - 1e-6)  # 整定・行き過ぎは「しゃがむ」個体だけで集計
    for key in res:
      if key in ("fallen", "target"):
        continue
      vals = res[key][moving if (name == "ALL" and key in ("down_settle_s", "down_overshoot_cm")) else mask]
      row[key] = _agg(key, vals)
    # 整定しなかった割合
    m2 = moving if name == "ALL" else mask
    st = res["down_settle_s"][m2]
    alive = ~np.isnan(res["down_err_mean_cm"][m2])
    row["down_unsettled_pct"] = float((np.isnan(st) & alive).sum() / max(alive.sum(), 1) * 100)
    rows.append(row)
  return rows


def print_table(title: str, rows: list[dict]):
  print("\n" + "=" * 100)
  print(title)
  print("=" * 100)
  hdr = f"{'高さm':>6} {'転倒%':>6} " + " ".join(f"{lab:>8}" for _, lab in SUMMARY_COLS) + f" {'未整定%':>7}"
  print(hdr)
  for r in rows:
    vals = " ".join(f"{r[k]:8.2f}" if not math.isnan(r[k]) else f"{'-':>8}" for k, _ in SUMMARY_COLS)
    print(f"{r['height']:>6} {r['fall_pct']:6.1f} {vals} {r['down_unsettled_pct']:7.1f}")
  print(
    "  誤差/最大: 保持区間の最後の窓での |z-目標| の平均・最大 (偏り・行き過ぎ・戻り誤差は CSV)\n"
    "  整定: 誤差が tol 以内に入って出なくなるまでの時間 (ramp は指令の移動時間を含む。ALL は立位以外で集計)\n"
    "  胴傾/前傾: 保持中の胴体 (torso_link) の鉛直からの傾き / 前後成分 (+ = 前傾)。胴peak: 試行中の最大 (個体平均)\n"
    "  前傾誤差: 保持中の |前傾 - 前傾の指令| [deg] (--lean-deg なしなら |前傾|)\n"
    "  足傾/足peak: 足裏 (ankle_roll_link) の水平からの傾き。保持中の平均 / 試行中の最大。大きいと かかと/つま先 が浮いている\n"
    "  足首余裕: 足首ピッチの背屈側ソフト限界までの残り [deg] (最小値。0 以下 = 限界超え)。深さの上限の目安\n"
    "  peak%: 試行中の最大トルク / アクチュエータ上限 (最大値)"
  )


def save_plot(path: Path, traces: dict, targets: np.ndarray, fallen: np.ndarray, heights, title: str):
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except ImportError:
    print("[INFO] matplotlib が無いのでグラフは省略")
    return
  t = np.arange(traces["z"].shape[0]) * traces["dt"]
  fig, ax = plt.subplots(figsize=(10, 5))
  for i, h in enumerate(heights):
    col = plt.cm.viridis(i / max(len(heights) - 1, 1))
    c = traces["cmd"][:, np.isclose(targets, h)][:, 0]
    ax.plot(t, c, color=col, ls="--", lw=0.8)
    mask = np.isclose(targets, h) & (fallen < 0.5)  # 転倒した個体は除外
    if not mask.any():
      continue
    z = traces["z"][:, mask]
    ax.plot(t, z.mean(1), color=col, label=f"{h:.2f} m")
    ax.fill_between(t, z.min(1), z.max(1), color=col, alpha=0.15)
  ax.set_xlabel("time [s]")
  ax.set_ylabel("pelvis height [m]")
  ax.text(0.01, 0.02, "solid: mean / band: min-max (fallen envs excluded) / dashed: command",
          transform=ax.transAxes, fontsize=8)
  ax.set_title(title)
  ax.grid(alpha=0.3)
  ax.legend(ncol=3, fontsize=8)
  fig.tight_layout()
  fig.savefig(path, dpi=120)
  plt.close(fig)


def main():
  import mjlab.tasks  # noqa: F401
  import gym_modules.mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends

  # 複数の値はスペース区切りで渡せるように (mjlab 既定の Python 構文指定は使わない)
  cfg = tyro.cli(EvalConfig, config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff))
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  global STAND_H
  agent_cfg = load_rl_cfg(cfg.task)
  ckpts, run_dir = _resolve_checkpoints(cfg, agent_cfg.experiment_name)
  out_dir = Path(cfg.out_dir).resolve() if cfg.out_dir else run_dir / "eval"
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] checkpoints: {[c.name for c in ckpts]}")
  print(f"[INFO] output     : {out_dir}")

  env_cfg = load_env_cfg(cfg.task, play=True)  # play: 観測ノイズ無し / 押し無し / 無限エピソード
  if cfg.backpack_kg is not None:
    ev = env_cfg.events.get("backpack_mass")
    if ev is None:
      raise SystemExit(f"--backpack-kg: タスク {cfg.task} に背中の重りがありません (…-Lean-V3 系を指定)")
    if "zero_prob" in ev.params:  # Lean-V4 (backpack_mass_mix): 0 kg = PC なし
      ev.params["mass_range"] = (cfg.backpack_kg, cfg.backpack_kg)
      ev.params["zero_prob"] = 1.0 if cfg.backpack_kg <= 0 else 0.0
    else:  # Lean-V3 (dr.body_mass, abs)
      ev.params["ranges"] = (cfg.backpack_kg, cfg.backpack_kg)
    print(f"[INFO] backpack {cfg.backpack_kg} kg (all envs)")
  bp_tag = f"_bp{cfg.backpack_kg:g}" if cfg.backpack_kg is not None else ""
  sq = env_cfg.commands["squat"]
  STAND_H = float(sq.standing_height)
  heights = cfg.heights or tuple(
    float(round(h, 2)) for h in np.linspace(sq.ranges.height[0], sq.ranges.height[1], 6)
  )
  print(f"[INFO] task: {cfg.task}  heights: {heights}  standing: {STAND_H}")
  env_cfg.scene.num_envs = len(heights) * cfg.envs_per_height
  env_cfg.seed = cfg.seed
  env_cfg.commands["squat"].resampling_time_range = (1e9, 1e9)  # 指令はこのスクリプトが与える
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  robot = env.unwrapped.scene["robot"]
  act_names = [a.split("/")[-1] for a in robot.actuator_names]
  mj_model = env.unwrapped.sim.mj_model
  import mujoco

  def act_limit(name: str) -> float:
    aid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{name}")
    return float(mj_model.actuator_forcerange[aid][1]) if aid >= 0 else float("nan")

  groups = {}
  limits = {}
  for g, pat in {
    "hip_pitch": "_hip_pitch_joint",
    "hip_roll": "_hip_roll_joint",
    "knee": "_knee_joint",
    "ankle_pitch": "_ankle_pitch_joint",
  }.items():
    names = [a for a in act_names if a.endswith(pat)]
    groups[g] = torch.tensor([act_names.index(a) for a in names], device=device)
    limits[g] = act_limit(names[0])
  info = {
    "groups": groups,
    "limits": limits,
    "foot_site_ids": robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0],
    "ankle_body_ids": robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)[0],
    "torso_body_id": robot.find_bodies(("torso_link",))[0][0],
  }
  ank_ids = robot.find_joints((".*_ankle_pitch_joint",))[0]
  info["ankle_joint_ids"] = ank_ids
  info["ankle_soft_lower"] = robot.data.soft_joint_pos_limits[:, ank_ids, 0]

  targets = torch.tensor(
    [h for h in heights for _ in range(cfg.envs_per_height)], device=device, dtype=torch.float32
  )
  group_targets = None
  if cfg.lean_deg is not None:
    term = env.unwrapped.command_manager.get_term("squat")
    if not hasattr(term, "lean_command"):
      raise SystemExit(f"--lean-deg: タスク {cfg.task} の squat 指令に前傾がありません (…-Lean-V1 系を指定)")
    cap = STAND_H - term.cfg.height_drop_per_rad * math.radians(cfg.lean_deg)
    group_targets = targets
    targets = torch.clamp(targets, max=cap)
    print(f"[INFO] lean {cfg.lean_deg} deg (rate {cfg.lean_rate_deg} deg/s), height cap {cap:.3f} m")
  modes = ["step", "ramp"] if cfg.mode == "both" else [cfg.mode]

  runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  act_dim = env.unwrapped.action_manager.total_action_dim
  if cfg.agent == "zero":
    ckpts = [Path("zero_action")]

  all_rows = []
  for ckpt in ckpts:
    if cfg.agent == "zero":
      def policy(obs, _n=env.num_envs):
        return torch.zeros(_n, act_dim, device=device)
    else:
      runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
    for mode in modes:
      res, traces = run_episode(env, policy, cfg, mode, targets, info, group_targets)
      tag = (f"{ckpt.stem}_{mode}" + (f"_push{cfg.push_speed:g}" if cfg.push_speed > 0 else "")
             + (f"_lean{cfg.lean_deg:g}" if cfg.lean_deg is not None else "") + bp_tag)
      rows = summarize(res, heights)
      print_table(
        f"{ckpt.name}  mode={mode}" + (f" (rate {cfg.rate} m/s)" if mode == "ramp" else "")
        + (f"  push {cfg.push_speed} m/s @ hold mid" if cfg.push_speed > 0 else "")
        + (f"  lean {cfg.lean_deg} deg" if cfg.lean_deg is not None else "")
        + (f"  backpack {cfg.backpack_kg} kg" if cfg.backpack_kg is not None else ""),
        rows,
      )
      for r in rows:
        all_rows.append(
          {"checkpoint": ckpt.name, "iteration": _model_iter(ckpt), "mode": mode, "push_speed": cfg.push_speed,
           "lean_deg": cfg.lean_deg if cfg.lean_deg is not None else 0.0,
           "backpack_kg": cfg.backpack_kg if cfg.backpack_kg is not None else -1.0, **r}
        )
      # per-env CSV
      keys = ["target", "fallen"] + [k for k in res if k not in ("target", "fallen")]
      with open(out_dir / f"per_env_{tag}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        for i in range(len(res["target"])):
          wr.writerow([f"{res[k][i]:.5g}" for k in keys])
      np.savez_compressed(out_dir / f"traces_{tag}.npz", target=res["target"], **traces)
      if cfg.plot:
        save_plot(out_dir / f"height_{tag}.png", traces, res["target"], res["fallen"], heights, f"{ckpt.name}  mode={mode}")

  # summary over all checkpoints / modes
  keys = list(all_rows[0].keys())
  summary_name = ("summary" + (f"_push{cfg.push_speed:g}" if cfg.push_speed > 0 else "")
                  + (f"_lean{cfg.lean_deg:g}" if cfg.lean_deg is not None else "") + bp_tag + ".csv")
  with open(out_dir / summary_name, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=keys)
    wr.writeheader()
    for r in all_rows:
      wr.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

  if len(ckpts) > 1:
    print("\n" + "=" * 100)
    print("チェックポイント比較 (ALL 行)")
    print("=" * 100)
    print(f"{'checkpoint':>16} {'mode':>5} {'転倒%':>6} {'誤差cm':>7} {'最大cm':>7} {'整定s':>6} {'胴傾deg':>8} {'足傾deg':>8} {'膝peak%':>8}")
    for r in all_rows:
      if r["height"] != "ALL":
        continue
      print(
        f"{r['checkpoint']:>16} {r['mode']:>5} {r['fall_pct']:6.1f} {r['down_err_mean_cm']:7.2f} "
        f"{r['down_err_max_cm']:7.2f} {r['down_settle_s']:6.2f} {r['torso_tilt_hold_deg']:8.2f} "
        f"{r['foot_tilt_hold_deg']:8.2f} {r['knee_peak_pct']:8.1f}"
      )
  print(f"\n[INFO] 保存先: {out_dir}")
  env.close()


if __name__ == "__main__":
  sys.exit(main())
