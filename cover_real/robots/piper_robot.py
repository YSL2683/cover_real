from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from cover_real.robots.base_robot import BaseRobot


def cubic_coeffs(s0, sf, v0, vf, T):
    s0, sf, v0, vf = (np.asarray(x, dtype=np.float64) for x in (s0, sf, v0, vf))
    ds = sf - s0 - v0 * T
    dv = vf - v0
    c2 = (3.0 * ds - dv * T) / (T * T)
    c3 = (-2.0 * ds + dv * T) / (T * T * T)
    return np.stack([s0, v0, c2, c3], axis=-1)


def cubic_eval(coeffs, t):
    return coeffs[..., 0] + coeffs[..., 1] * t + coeffs[..., 2] * t**2 + coeffs[..., 3] * t**3


def cubic_vel(coeffs, t):
    return coeffs[..., 1] + 2.0 * coeffs[..., 2] * t + 3.0 * coeffs[..., 3] * t**2


def smooth_period(
    prev: float | None,
    measured: float,
    alpha: float,
    lo: float = 1.0 / 60.0,
    hi: float = 0.5,
) -> float:
    measured = min(max(measured, lo), hi)
    if prev is None:
        return measured
    return (1.0 - alpha) * prev + alpha * measured


class TrajectoryStitcher:
    """Wall-clock C0/C1 cubic trajectory stitcher for smooth 180 Hz CAN streaming."""

    def __init__(
        self,
        dim: int,
        vf_damping: float = 1.0,
        vf_mode: str = "central",
        deadline_scale: float = 1.2,
    ):
        if vf_mode not in ("central", "forward"):
            raise ValueError(f"vf_mode must be 'central' or 'forward', got {vf_mode!r}")
        self.dim = dim
        self.vf_damping = vf_damping
        self.vf_mode = vf_mode
        self.deadline_scale = deadline_scale
        self.reset()

    def reset(self) -> None:
        self.cmd_pos: np.ndarray | None = None
        self.cmd_vel = np.zeros(self.dim)
        self._coeffs: np.ndarray | None = None
        self._t0: float | None = None
        self._span: float | None = None
        self._last_t: float | None = None
        self._holding = False

    def set_target(self, prev, target, next_target, period: float, target_time: float, now: float) -> None:
        target = np.asarray(target, dtype=np.float64)
        if self.cmd_pos is None:
            self.cmd_pos = target.copy()
            self.cmd_vel = np.zeros(self.dim)
            self._coeffs = None
            self._last_t = now
            return

        anchor = target_time if self._last_t is None else max(target_time, self._last_t)
        self.sample(anchor)

        deadline = target_time + period * self.deadline_scale
        span = max(deadline - anchor, 0.5 * period)

        if next_target is None:
            vf = np.zeros(self.dim)
        elif self.vf_mode == "central" and prev is not None:
            vf = self.vf_damping * (np.asarray(next_target) - np.asarray(prev)) / (2.0 * period)
        else:
            vf = self.vf_damping * (np.asarray(next_target) - target) / period

        self._coeffs = cubic_coeffs(self.cmd_pos, target, self.cmd_vel, vf, span)
        self._t0 = anchor
        self._span = span
        self._holding = False

    def sample(self, now: float) -> np.ndarray | None:
        if self.cmd_pos is None:
            return None
        if self._coeffs is None:
            self._last_t = now
            return self.cmd_pos
        elapsed = now - self._t0
        if elapsed < self._span:
            self.cmd_pos = cubic_eval(self._coeffs, elapsed)
            self.cmd_vel = cubic_vel(self._coeffs, elapsed)
            self._holding = False
        else:
            self.cmd_pos = cubic_eval(self._coeffs, self._span)
            self.cmd_vel = np.zeros(self.dim) if self._holding else cubic_vel(self._coeffs, self._span)
            self._holding = True
        self._last_t = now
        return self.cmd_pos


class PiperRobot(BaseRobot):
    """AgileX PiPER single-arm controller via piper_sdk CAN bus.

    State/Action: 7D [joint1..joint6, gripper] in degrees.
    """

    ACTION_DIM = 7
    IDLE_GRIPPER_DEG = 70.0
    DEFAULT_JOINTS_INIT = [-0.51, 0.49, 1.60, 3.96, 4.83, -8.33]
    EVAL_INIT_JOINT_DEG = [-3.98, 13.53, -20.23, 4.90, 38.22, -6.48]

    def __init__(
        self,
        can_name: str = "can_slave",
        init_move_speed_pct: int = 50,
        joints_init: list[float] | None = DEFAULT_JOINTS_INIT,
        eval_init: list[float] | None = EVAL_INIT_JOINT_DEG,
        enable_timeout: float = 5.0,
        return_to_init_on_disconnect: bool = True,
        disable_on_disconnect: bool = True,
        use_interpolation: bool = True,
        interpolation_freq: float = 180.0,
        gripper_mode: str = "direct",
        idle_gripper_deg: float | None = None,
        vf_damping: float = 1.0,
        deadline_scale: float = 1.2,
        period_ema_alpha: float = 0.2,
    ):
        if gripper_mode not in ("scaled", "direct"):
            raise ValueError(f"gripper_mode must be 'scaled' or 'direct', got {gripper_mode!r}")
        self.can_name = can_name
        self.init_move_speed_pct = init_move_speed_pct
        self.joints_init = list(joints_init) if joints_init is not None else None
        self.eval_init = list(eval_init) if eval_init is not None else None
        self.enable_timeout = enable_timeout
        self.return_to_init_on_disconnect = return_to_init_on_disconnect
        self.disable_on_disconnect = disable_on_disconnect
        self.use_interpolation = use_interpolation
        self.interpolation_freq = interpolation_freq
        self.gripper_mode = gripper_mode
        self.idle_gripper_deg = (
            float(idle_gripper_deg)
            if idle_gripper_deg is not None
            else (101.4 if gripper_mode == "direct" else self.IDLE_GRIPPER_DEG)
        )
        self.period_ema_alpha = period_ema_alpha

        self._piper = None
        self._connected = False
        self._interp_thread: threading.Thread | None = None
        self._interp_stop = threading.Event()
        self._target_lock = threading.Lock()
        self._target_action: np.ndarray | None = None
        self._prev_target: np.ndarray | None = None
        self._next_target: np.ndarray | None = None
        self._target_time: float | None = None
        self._action_period: float | None = None
        self._period_seeded = False
        self._target_seq = 0
        self._reset_seq = 0
        self._stitcher = TrajectoryStitcher(7, vf_damping=vf_damping, deadline_scale=deadline_scale)

    def connect(self) -> None:
        from piper_sdk import C_PiperInterface_V2

        self._piper = C_PiperInterface_V2(self.can_name)
        self._piper.ConnectPort()
        self._piper.EnableArm(7)
        self._wait_for_enable()

        self._piper.SetSDKJointLimitParam("j4", -1.7977, 1.7977)
        self._piper.SetSDKJointLimitParam("j5", -1.4265, 1.4265)
        self._piper.SetSDKJointLimitParam("j6", -2.0071, 2.2166)

        if self.joints_init is not None:
            self._move_to_init()
            time.sleep(4.0)

        if self.use_interpolation:
            self._interp_stop.clear()
            self._interp_thread = threading.Thread(target=self._interpolation_loop, daemon=True)
            self._interp_thread.start()

        self._connected = True

    def _wait_for_enable(self) -> None:
        start = time.time()
        while time.time() - start < self.enable_timeout:
            msgs = self._piper.GetArmLowSpdInfoMsgs()
            if all(getattr(msgs, f"motor_{i}").foc_status.driver_enable_status for i in range(1, 7)):
                return
            self._piper.EnableArm(7)
            self._piper.GripperCtrl(0, 5000, 0x01, 0)
            time.sleep(0.5)
        raise TimeoutError(f"Failed to enable PiPER arm on {self.can_name} within {self.enable_timeout}s")

    def _move_to_init(self) -> None:
        if self.joints_init is None:
            return
        self._piper.MotionCtrl_2(0x01, 0x01, self.init_move_speed_pct, 0x00)
        self._piper.JointCtrl(*[int(j * 1000) for j in self.joints_init[:6]])
        self._piper.GripperCtrl(0, 1000, 0x01, 0)

    def _gripper_command(self, gripper_val: float) -> float:
        if self.gripper_mode == "direct":
            return gripper_val
        return -2.4 + (101.4 / 72.75) * (gripper_val + 1.75)

    def _interpolation_loop(self) -> None:
        dt = 1.0 / self.interpolation_freq
        stitcher = self._stitcher
        seg_seq = None
        seen_reset = 0
        self._piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)

        while not self._interp_stop.is_set():
            t_start = time.perf_counter()
            with self._target_lock:
                target = self._target_action
                prev = self._prev_target
                next_tgt = self._next_target
                target_time = self._target_time
                T = self._action_period
                seq = self._target_seq
                reset_seq = self._reset_seq

            if reset_seq != seen_reset:
                stitcher.reset()
                seg_seq = None
                seen_reset = reset_seq

            if target is not None and target_time is not None:
                if seq != seg_seq:
                    stitcher.set_target(
                        prev, target, next_tgt, T if T is not None else 0.1, target_time, t_start
                    )
                    seg_seq = seq
                cmd = stitcher.sample(t_start)
                if cmd is not None:
                    self._piper.JointCtrl(*[int(cmd[i] * 1000) for i in range(6)])
                    grip = self._gripper_command(float(cmd[6]))
                    self._piper.GripperCtrl(int(grip * 1000), 1000, 0x01, 0)

            sleep_time = dt - (time.perf_counter() - t_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def reset_filter(self) -> None:
        with self._target_lock:
            self._target_action = None
            self._prev_target = None
            self._next_target = None
            self._target_time = None
            self._action_period = None
            self._period_seeded = False
            self._reset_seq += 1

    def move_to_eval_pose(self, duration: float = 4.0) -> None:
        joints = self.eval_init if self.eval_init else self.joints_init
        if joints is None or self._piper is None:
            return
        self.reset_filter()
        time.sleep(0.05)
        self._piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
        self._piper.JointCtrl(*[int(j * 1000) for j in joints[:6]])
        self._piper.GripperCtrl(int(self.idle_gripper_deg * 1000), 1000, 0x01, 0)
        time.sleep(duration)
        self._piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)

    def safe_reset_pose(self, open_gripper_first: bool = True, duration: float = 4.0) -> None:
        """Open gripper before returning arm joints to eval_init so held objects are released cleanly."""
        if self._piper is None:
            return
        self.reset_filter()
        time.sleep(0.05)
        self._piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
        if open_gripper_first:
            self._piper.GripperCtrl(int(self.idle_gripper_deg * 1000), 1000, 0x01, 0)
            time.sleep(0.35)
        joints = self.eval_init if self.eval_init else self.joints_init
        if joints is not None:
            self._piper.JointCtrl(*[int(j * 1000) for j in joints[:6]])
            self._piper.GripperCtrl(int(self.idle_gripper_deg * 1000), 1000, 0x01, 0)
            time.sleep(duration)
        self._piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)

    def get_state(self) -> np.ndarray:
        jm = self._piper.GetArmJointMsgs().joint_state
        gm = self._piper.GetArmGripperMsgs().gripper_state
        return np.array(
            [
                jm.joint_1 * 0.001,
                jm.joint_2 * 0.001,
                jm.joint_3 * 0.001,
                jm.joint_4 * 0.001,
                jm.joint_5 * 0.001,
                jm.joint_6 * 0.001,
                gm.grippers_angle * 0.001,
            ],
            dtype=np.float32,
        )

    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        action = np.asarray(action, dtype=np.float32)
        if self.use_interpolation and self._interp_thread is not None:
            with self._target_lock:
                now = time.perf_counter()
                if self._target_action is None:
                    self._prev_target = action.copy()
                else:
                    self._prev_target = self._target_action.copy()
                    if self._target_time is not None:
                        self._action_period = smooth_period(
                            self._action_period if self._period_seeded else None,
                            now - self._target_time,
                            self.period_ema_alpha,
                        )
                        self._period_seeded = True
                self._target_action = action.copy()
                self._next_target = next_action.copy() if next_action is not None else None
                self._target_time = now
                self._target_seq += 1
        else:
            self._piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)
            self._piper.JointCtrl(*[int(action[i] * 1000) for i in range(6)])
            grip = self._gripper_command(float(action[6]))
            self._piper.GripperCtrl(int(grip * 1000), 1000, 0x01, 0)

    def disconnect(self) -> None:
        if self._piper is None:
            return
        self._interp_stop.set()
        if self._interp_thread is not None:
            self._interp_thread.join(timeout=1.0)
            self._interp_thread = None
        try:
            if self.return_to_init_on_disconnect and self.joints_init is not None:
                self._piper.MotionCtrl_2(0x01, 0x01, self.init_move_speed_pct, 0x00)
                self._piper.JointCtrl(*[int(j * 1000) for j in self.joints_init[:6]])
                self._piper.GripperCtrl(0, 1000, 0x01, 0)
                time.sleep(4.0)
            if self.disable_on_disconnect:
                self._piper.DisableArm(7)
            self._piper.DisconnectPort()
        except Exception as e:
            print(f"Error disconnecting PiperRobot: {e}")
        self._piper = None
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "type": "piper",
            "can_name": self.can_name,
            "action_dim": self.ACTION_DIM,
            "gripper_mode": self.gripper_mode,
            "use_interpolation": self.use_interpolation,
        }
