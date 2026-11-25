"""Unitree SDK2 Python（CycloneDDS）と MuJoCo を双方向接続するシミュレーションブリッジ．"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__LowState_ as GoLowStateDefault,
    unitree_go_msg_dds__SportModeState_ as SportModeStateDefault,
    unitree_go_msg_dds__WirelessController_ as WirelessControllerDefault,
    unitree_hg_msg_dds__LowState_ as HGLowStateDefault,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowCmd_ as GoLowCmd_,
    LowState_ as GoLowState_,
    SportModeState_,
    WirelessController_,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
    LowCmd_ as HGLowCmd_,
    LowState_ as HGLowState_,
)
from unitree_sdk2py.utils.thread import RecurrentThread

from gym_modules.sim2sim_policy import ElasticBand, resolve_band_body_id

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_HIGHSTATE = "rt/sportmodestate"
TOPIC_WIRELESS_CONTROLLER = "rt/wirelesscontroller"

USE_HG_ROBOTS = frozenset({"r1", "g1", "h1_2", "h2"})
NUM_MOTOR_IDL_GO = 20


class UnitreeMujocoBridge:
    """Unitree SDK2 Python（DDS）と MuJoCo 物理エンジンを接続するブリッジ．

    Parameters
    ----------
    robot : str, optional
        ロボット名（``third_party/unitree_mujoco/unitree_robots/<robot>``）．既定値は ``"g1"``．
    scene : str, optional
        読み込む MJCF シーンファイル名．既定値は ``"scene_23dof.xml"``．
    domain_id : int, optional
        CycloneDDS ドメイン ID．既定値は ``1``．
    interface : str, optional
        CycloneDDS ネットワークインタフェース名．既定値は ``"lo"``．
    sim_dt : float, optional
        MuJoCo 物理シミュレーション刻み幅 [s]．既定値は ``0.002``．
    use_joystick : bool, optional
        ゲームパッド入力転送を有効化するか．未接続時は警告してスキップする．
    """

    def __init__(
        self,
        robot: str = "g1",
        scene: str = "scene_23dof.xml",
        domain_id: int = 1,
        interface: str = "lo",
        sim_dt: float = 0.002,
        use_joystick: bool = False,
    ) -> None:
        self.robot = robot
        self.project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
        scene_path = (
            self.project_root / "third_party" / "unitree_mujoco" / "unitree_robots" / robot / scene
        ).resolve()
        if not scene_path.exists():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {scene_path}")

        self.scene_path = scene_path
        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.mj_model.opt.timestep = float(sim_dt)
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.dt = float(self.mj_model.opt.timestep)
        self.num_motor = int(self.mj_model.nu)
        self.dim_motor_sensor = 3 * self.num_motor
        self.use_hg_idl = (robot in USE_HG_ROBOTS) or (self.num_motor > NUM_MOTOR_IDL_GO)

        self._lock = threading.Lock()
        self._closed = False
        self._has_cmd = False
        self._cmd_q = np.zeros(self.num_motor, dtype=np.float64)
        self._cmd_dq = np.zeros(self.num_motor, dtype=np.float64)
        self._cmd_tau = np.zeros(self.num_motor, dtype=np.float64)
        self._cmd_kp = np.zeros(self.num_motor, dtype=np.float64)
        self._cmd_kd = np.zeros(self.num_motor, dtype=np.float64)

        self._sensor_adr = self._resolve_sensor_addresses()
        self._joystick: Any | None = None
        self._axis_id: dict[str, int] = {}
        self._button_id: dict[str, int] = {}

        ChannelFactoryInitialize(int(domain_id), str(interface))

        if self.use_hg_idl:
            self._low_cmd_cls = HGLowCmd_
            self._low_state_cls = HGLowState_
            self.low_state = HGLowStateDefault()
        else:
            self._low_cmd_cls = GoLowCmd_
            self._low_state_cls = GoLowState_
            self.low_state = GoLowStateDefault()

        self.high_state = SportModeStateDefault()
        self.wireless_controller = WirelessControllerDefault()

        self.low_state_puber = ChannelPublisher(TOPIC_LOWSTATE, self._low_state_cls)
        self.low_state_puber.Init()

        self.high_state_puber = ChannelPublisher(TOPIC_HIGHSTATE, SportModeState_)
        self.high_state_puber.Init()

        self.wireless_controller_puber: ChannelPublisher | None = None
        if use_joystick:
            self._setup_joystick()

        self.low_cmd_suber = ChannelSubscriber(TOPIC_LOWCMD, self._low_cmd_cls)
        self.low_cmd_suber.Init(self._low_cmd_handler, 10)

        self._threads: list[RecurrentThread] = []
        self._low_state_thread = RecurrentThread(
            interval=self.dt, target=self.publish_low_state, name="mj_lowstate"
        )
        self._high_state_thread = RecurrentThread(
            interval=self.dt, target=self.publish_high_state, name="mj_highstate"
        )
        self._threads.extend([self._low_state_thread, self._high_state_thread])

        self._wireless_thread: RecurrentThread | None = None
        if self._joystick is not None:
            self.wireless_controller_puber = ChannelPublisher(TOPIC_WIRELESS_CONTROLLER, WirelessController_)
            self.wireless_controller_puber.Init()
            self._wireless_thread = RecurrentThread(
                interval=0.01, target=self.publish_wireless_controller, name="mj_wireless"
            )
            self._threads.append(self._wireless_thread)

        for th in self._threads:
            th.Start()

    def _resolve_sensor_addresses(self) -> dict[str, int]:
        """MJCF 内の IMU・位置・速度センサの先頭インデックスを名前解決する．"""
        addrs: dict[str, int] = {}
        for sname in ("imu_quat", "imu_gyro", "imu_acc", "frame_pos", "frame_vel"):
            sid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid >= 0:
                addrs[sname] = int(self.mj_model.sensor_adr[sid])
        return addrs

    def _setup_joystick(self, device_id: int = 0, js_type: str = "xbox") -> None:
        """利用可能時のみ Pygame 経由でゲームパッドを初期化する．"""
        try:
            import pygame

            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() <= device_id:
                print("CAUTION: No gamepad detected; continuing without joystick.", file=sys.stderr)
                return
            self._joystick = pygame.joystick.Joystick(device_id)
            self._joystick.init()
            if js_type == "xbox":
                self._axis_id = {"LX": 0, "LY": 1, "RX": 3, "RY": 4, "LT": 2, "RT": 5, "DX": 6, "DY": 7}
                self._button_id = {"X": 2, "Y": 3, "B": 1, "A": 0, "LB": 4, "RB": 5, "SELECT": 6, "START": 7}
            else:
                self._axis_id = {"LX": 0, "LY": 1, "RX": 2, "RY": 3, "LT": 5, "RT": 4, "DX": 6, "DY": 7}
                self._button_id = {"X": 3, "Y": 4, "B": 1, "A": 0, "LB": 6, "RB": 7, "SELECT": 10, "START": 11}
        except Exception as exc:
            print(f"CAUTION: Joystick initialization skipped ({exc}).", file=sys.stderr)
            self._joystick = None

    def _low_cmd_handler(self, msg: Any) -> None:
        """DDS ``rt/lowcmd`` コールバックで最新モータ指令値を取り込む．"""
        with self._lock:
            n = min(self.num_motor, len(msg.motor_cmd))
            for i in range(n):
                mc = msg.motor_cmd[i]
                self._cmd_q[i] = float(mc.q)
                self._cmd_dq[i] = float(mc.dq)
                self._cmd_tau[i] = float(mc.tau)
                self._cmd_kp[i] = float(mc.kp)
                self._cmd_kd[i] = float(mc.kd)
            self._has_cmd = True

    def _apply_motor_cmd_locked(self) -> None:
        """保持している最新 PD＋FF トルク指令を ``mj_data.ctrl`` へ反映する（要ロック保持）．"""
        if not self._has_cmd:
            return
        sdata = self.mj_data.sensordata
        n = self.num_motor
        q_meas = sdata[0:n]
        dq_meas = sdata[n : 2 * n]
        ctrl = self._cmd_tau + self._cmd_kp * (self._cmd_q - q_meas) + self._cmd_kd * (self._cmd_dq - dq_meas)
        if self.mj_model.actuator_ctrlrange.shape[0] == n:
            ctrl = np.clip(ctrl, self.mj_model.actuator_ctrlrange[:, 0], self.mj_model.actuator_ctrlrange[:, 1])
        self.mj_data.ctrl[:n] = ctrl

    def publish_low_state(self) -> None:
        """MuJoCo センサ状態から ``rt/lowstate`` を配信する．"""
        if self._closed:
            return
        with self._lock:
            sdata = self.mj_data.sensordata
            n = self.num_motor
            if len(sdata) >= 3 * n:
                for i in range(n):
                    ms = self.low_state.motor_state[i]
                    ms.q = float(sdata[i])
                    ms.dq = float(sdata[i + n])
                    ms.tau_est = float(sdata[i + 2 * n])

            if "imu_quat" in self._sensor_adr:
                idx = self._sensor_adr["imu_quat"]
                for k in range(4):
                    self.low_state.imu_state.quaternion[k] = float(sdata[idx + k])
            if "imu_gyro" in self._sensor_adr:
                idx = self._sensor_adr["imu_gyro"]
                for k in range(3):
                    self.low_state.imu_state.gyroscope[k] = float(sdata[idx + k])
            if "imu_acc" in self._sensor_adr:
                idx = self._sensor_adr["imu_acc"]
                for k in range(3):
                    self.low_state.imu_state.accelerometer[k] = float(sdata[idx + k])

        self.low_state_puber.Write(self.low_state)

    def publish_high_state(self) -> None:
        """MuJoCo ベース位置・並進速度から ``rt/sportmodestate`` を配信する．"""
        if self._closed:
            return
        with self._lock:
            sdata = self.mj_data.sensordata
            if "frame_pos" in self._sensor_adr:
                idx = self._sensor_adr["frame_pos"]
                for k in range(3):
                    self.high_state.position[k] = float(sdata[idx + k])
            else:
                for k in range(3):
                    self.high_state.position[k] = float(self.mj_data.qpos[k])

            if "frame_vel" in self._sensor_adr:
                idx = self._sensor_adr["frame_vel"]
                for k in range(3):
                    self.high_state.velocity[k] = float(sdata[idx + k])
            else:
                for k in range(3):
                    self.high_state.velocity[k] = float(self.mj_data.qvel[k])

        self.high_state_puber.Write(self.high_state)

    def publish_wireless_controller(self) -> None:
        """ゲームパッドが有効な場合のみ ``rt/wirelesscontroller`` を配信する．"""
        if self._closed or self._joystick is None or self.wireless_controller_puber is None:
            return
        import pygame

        pygame.event.get()
        self.wireless_controller.lx = float(self._joystick.get_axis(self._axis_id["LX"]))
        self.wireless_controller.ly = float(-self._joystick.get_axis(self._axis_id["LY"]))
        self.wireless_controller.rx = float(self._joystick.get_axis(self._axis_id["RX"]))
        self.wireless_controller.ry = float(-self._joystick.get_axis(self._axis_id["RY"]))
        self.wireless_controller_puber.Write(self.wireless_controller)

    def print_scene_information(self) -> None:
        """ロード済み MJCF のボディ・関節・アクチュエータ・センサ情報を表示する．"""
        print(f"Scene: {self.scene_path} | IDL: {'unitree_hg' if self.use_hg_idl else 'unitree_go'}")
        print(f"Bodies={self.mj_model.nbody}, Joints={self.mj_model.njnt}, Actuators={self.num_motor}, Sensors={self.mj_model.nsensor}")
        for i in range(self.num_motor):
            aname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            print(f"  actuator[{i:2d}]: {aname}")

    def run(
        self,
        duration: float = 0.0,
        show_viewer: bool = False,
        record_path: str | Path | None = None,
        elastic_band: bool = False,
        fps: int = 50,
    ) -> None:
        """MuJoCo 物理ステップおよび任意でビューア表示・MP4 動画録画を実行する．"""
        if not show_viewer and record_path:
            os.environ.setdefault("MUJOCO_GL", "egl")

        band = ElasticBand(enable=True) if elastic_band else None
        band_body_id = resolve_band_body_id(self.mj_model) if band is not None else -1

        viewer = None
        if show_viewer:
            import mujoco.viewer as mj_viewer

            key_cb = band.key_callback if band is not None else None
            viewer = mj_viewer.launch_passive(self.mj_model, self.mj_data, key_callback=key_cb)

        renderer = None
        writer = None
        out_path: Path | None = None
        render_stride = max(1, round((1.0 / max(1, fps)) / self.dt))
        if record_path:
            import imageio.v2 as imageio

            raw = Path(record_path)
            out_path = raw if raw.is_absolute() else self.project_root / raw
            out_path.parent.mkdir(parents=True, exist_ok=True)
            req_w, req_h = 1280, 720
            self.mj_model.vis.global_.offwidth = max(int(self.mj_model.vis.global_.offwidth), req_w)
            self.mj_model.vis.global_.offheight = max(int(self.mj_model.vis.global_.offheight), req_h)
            render_w = min(req_w, int(self.mj_model.vis.global_.offwidth))
            render_h = min(req_h, int(self.mj_model.vis.global_.offheight))
            renderer = mujoco.Renderer(self.mj_model, height=render_h, width=render_w)
            writer = imageio.get_writer(str(out_path), fps=fps)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 2.6
        cam.azimuth = 135.0
        cam.elevation = -18.0
        cam.lookat[:] = np.array([0.0, 0.0, 0.72])

        start_wall = time.perf_counter()
        viewer_stride = max(1, round(0.02 / self.dt))
        step_idx = 0

        try:
            while not self._closed:
                if duration > 0.0 and (step_idx * self.dt) >= duration:
                    break
                if viewer is not None and not viewer.is_running():
                    break

                step_start = time.perf_counter()
                with self._lock:
                    self._apply_motor_cmd_locked()
                    if band is not None:
                        band.apply_to_data(self.mj_data, band_body_id)
                    mujoco.mj_step(self.mj_model, self.mj_data)

                    if viewer is not None and step_idx % viewer_stride == 0:
                        viewer.sync()

                    if renderer is not None and writer is not None and step_idx % render_stride == 0:
                        cam.lookat[:] = np.array(
                            [float(self.mj_data.qpos[0]), float(self.mj_data.qpos[1]), 0.72],
                            dtype=np.float64,
                        )
                        renderer.update_scene(self.mj_data, camera=cam)
                        writer.append_data(renderer.render())

                step_idx += 1
                remain = self.dt - (time.perf_counter() - step_start)
                if remain > 0.0:
                    time.sleep(remain)
        finally:
            if writer is not None:
                writer.close()
            if renderer is not None:
                renderer.close()
            if viewer is not None:
                viewer.close()
            if out_path is not None and out_path.exists():
                print(f"Recorded MuJoCo video saved to: {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")
            elapsed = time.perf_counter() - start_wall
            print(f"MuJoCo Bridge finished: steps={step_idx}, wall={elapsed:.2f}s, sim={step_idx * self.dt:.2f}s")

    def close(self) -> None:
        """DDS スレッドおよび Pub/Sub チャネルを安全に停止・解放する．"""
        if self._closed:
            return
        self._closed = True
        for th in self._threads:
            try:
                th.Wait(timeout=1.0)
            except Exception:
                pass
        for ch in (
            self.low_cmd_suber,
            self.low_state_puber,
            self.high_state_puber,
            self.wireless_controller_puber,
        ):
            if ch is not None:
                try:
                    ch.Close()
                except Exception:
                    pass
