from __future__ import annotations

import collections
import threading
import time

import numpy as np

from cover_real.robots.base_robot import BaseRobot

GRIPPER_OPEN_DEG = 112.0
NERO_MIRROR_SIGNS = (-1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0)


def mirror_nero_pose(pose_deg: list[float]) -> list[float]:
    """Mirror a left-arm 7-joint Nero pose (can_left) for a right-arm setup (can_right)."""
    return [float(v * s) for v, s in zip(pose_deg, NERO_MIRROR_SIGNS, strict=True)]


class NeroRobot(BaseRobot):
    """AgileX Nero single-arm controller via pyAgxArm CAN bus.

    State/Action: 8D [joint1..joint7, gripper] in degrees.
    """

    ACTION_DIM = 8
    IDLE_GRIPPER_DEG = GRIPPER_OPEN_DEG

    DEFAULT_JOINTS_INIT = [0.0, 65.0, -90.0, 90.0, 0.0, 0.0, 0.0]
    EVAL_INIT_JOINT_DEG = [0.0, 65.0, -90.0, 90.0, 0.0, 0.0, 0.0]
    DEFAULT_NEAR_INIT_REFERENCE = [0.0, 90.0, -90.0, 90.0, 0.0, 0.0, 0.0]
    DEFAULT_RECOVERY_WAYPOINTS = [
        [0.0, 90.0, -90.0, 0.0, -90.0, 0.0, 0.0],
        [75.0, 65.0, -155.0, 120.0, -75.0, 0.0, 0.0],
    ]

    def __init__(
        self,
        can_channel: str = "can_left",
        firmware_version: str = "v112",
        init_move_speed_pct: int = 20,
        joints_init: list[float] | None = None,
        eval_init: list[float] | None = None,
        enable_timeout: float = 15.0,
        return_to_init_on_disconnect: bool = True,
        disable_on_disconnect: bool = True,
        use_interpolation: bool = True,
        interpolation_freq: float = 180.0,
        pass_delay: float = 1.2,
        period_ema_alpha: float = 0.2,
        max_init_move_delta_deg: float = 10.0,
        near_init_reference_deg: list[float] | None = None,
        recovery_waypoints: list[list[float]] | None = None,
        recovery_waypoint_pause_s: float = 1.5,
        recovery_waypoint_tolerance_deg: float = 3.0,
        recovery_waypoint_timeout_s: float = 10.0,
    ):
        is_right = "right" in can_channel.lower()
        if joints_init is None:
            joints_init = (
                mirror_nero_pose(self.DEFAULT_JOINTS_INIT) if is_right else list(self.DEFAULT_JOINTS_INIT)
            )
        if eval_init is None:
            eval_init = (
                mirror_nero_pose(self.EVAL_INIT_JOINT_DEG) if is_right else list(self.EVAL_INIT_JOINT_DEG)
            )
        if near_init_reference_deg is None:
            near_init_reference_deg = (
                mirror_nero_pose(self.DEFAULT_NEAR_INIT_REFERENCE)
                if is_right
                else list(self.DEFAULT_NEAR_INIT_REFERENCE)
            )
        if recovery_waypoints is None:
            recovery_waypoints = (
                [mirror_nero_pose(w) for w in self.DEFAULT_RECOVERY_WAYPOINTS]
                if is_right
                else [list(w) for w in self.DEFAULT_RECOVERY_WAYPOINTS]
            )

        self.can_channel = can_channel
        self.firmware_version = firmware_version
        self.init_move_speed_pct = init_move_speed_pct
        self.joints_init = joints_init
        self.eval_init = eval_init
        self.enable_timeout = enable_timeout
        self.return_to_init_on_disconnect = return_to_init_on_disconnect
        self.disable_on_disconnect = disable_on_disconnect
        self.use_interpolation = use_interpolation
        self.interpolation_freq = interpolation_freq
        self.pass_delay = pass_delay
        self.period_ema_alpha = period_ema_alpha
        self.max_init_move_delta_deg = max_init_move_delta_deg
        self.near_init_reference_deg = near_init_reference_deg
        self.recovery_waypoints = recovery_waypoints
        self.recovery_waypoint_pause_s = recovery_waypoint_pause_s
        self.recovery_waypoint_tolerance_deg = recovery_waypoint_tolerance_deg
        self.recovery_waypoint_timeout_s = recovery_waypoint_timeout_s

        self._arm = None
        self._gripper = None
        self._connected = False
        self._interp_thread: threading.Thread | None = None
        self._interp_stop = threading.Event()
        self._waypoints: collections.deque = collections.deque(maxlen=8)
        self._next_target: np.ndarray | None = None
        self._action_period: float | None = None
        self._target_seq = 0
        self._reset_seq = 0
        self._target_lock = threading.Lock()

    def connect(self) -> None:
        from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

        cfg = create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=self.firmware_version,
            interface="socketcan",
            channel=self.can_channel,
        )
        self._arm = AgxArmFactory.create_arm(cfg)
        self._arm.connect()
        self._gripper = self._arm.init_effector(self._arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self._wait_for_enable()

        if self.joints_init is not None:
            self._guarded_move_j(self.joints_init, self.init_move_speed_pct)
            self._gripper.move_gripper_deg(0.0)
            time.sleep(4.0)

        if self.use_interpolation:
            self._interp_stop.clear()
            self._interp_thread = threading.Thread(target=self._interpolation_loop, daemon=True)
            self._interp_thread.start()
        self._connected = True

    def _wait_for_enable(self) -> None:
        start = time.time()
        while time.time() - start < self.enable_timeout:
            if self._arm.enable(255):
                return
            time.sleep(0.01)
        raise TimeoutError(f"Failed to enable Nero arm on {self.can_channel} within {self.enable_timeout}s")

    def _raw_move_j(self, target_deg: list[float], speed_pct: int) -> None:
        self._arm.set_speed_percent(speed_pct)
        self._arm.move_j(list(np.radians(target_deg)))

    def _wait_until_reached(self, target_deg: list[float]) -> bool:
        deadline = time.time() + self.recovery_waypoint_timeout_s
        while time.time() < deadline:
            ja = self._arm.get_joint_angles()
            if ja is not None:
                cur = np.degrees(ja.msg)
                if float(np.max(np.abs(np.array(target_deg) - cur))) <= self.recovery_waypoint_tolerance_deg:
                    return True
            time.sleep(0.05)
        return False

    def _guarded_move_j(self, target_deg: list[float], speed_pct: int) -> None:
        ja = self._arm.get_joint_angles()
        if ja is not None:
            cur = np.degrees(ja.msg)
            ref = self.near_init_reference_deg or target_deg
            delta = np.abs(np.array(ref) - cur)
            if float(np.max(delta)) > self.max_init_move_delta_deg:
                if not self.recovery_waypoints:
                    raise RuntimeError(f"NeroRobot({self.can_channel}): too far from reference pose and no waypoints.")
                for wp in self.recovery_waypoints:
                    self._raw_move_j(wp, speed_pct)
                    self._wait_until_reached(wp)
                    time.sleep(self.recovery_waypoint_pause_s)
        self._raw_move_j(target_deg, speed_pct)

    def _return_via_waypoints(self) -> None:
        speed = self.init_move_speed_pct
        if not self.recovery_waypoints:
            if self.joints_init is not None:
                self._guarded_move_j(self.joints_init, speed)
            return
        ja = self._arm.get_joint_angles()
        if ja is not None and self.joints_init is not None:
            cur = np.degrees(ja.msg)
            if float(np.max(np.abs(np.array(self.joints_init) - cur))) > self.max_init_move_delta_deg:
                self._raw_move_j(self.joints_init, speed)
                if not self._wait_until_reached(self.joints_init):
                    raise RuntimeError(f"NeroRobot({self.can_channel}): joints_init not reached on return.")
        for wp in reversed(self.recovery_waypoints):
            self._raw_move_j(wp, speed)
            self._wait_until_reached(wp)
            time.sleep(self.recovery_waypoint_pause_s)

    @staticmethod
    def _quintic_coeffs(s0, sf, v0, vf, a0, af, T):
        c0 = s0
        c1 = v0
        c2 = a0 / 2.0
        T2 = T * T
        T3 = T2 * T
        T4 = T3 * T
        T5 = T4 * T
        ds = sf - s0 - v0 * T - (a0 / 2.0) * T2
        dv = vf - v0 - a0 * T
        da = af - a0
        c3 = (20 * ds - (8 * dv - da * T) * T) / (2 * T3)
        c4 = (-30 * ds + (14 * dv - 2 * da * T) * T) / (2 * T4)
        c5 = (12 * ds - (6 * dv - da * T) * T) / (2 * T5)
        return np.array([c0, c1, c2, c3, c4, c5])

    @staticmethod
    def _quintic_eval(coeffs, t):
        return coeffs[0] + coeffs[1] * t + coeffs[2] * t**2 + coeffs[3] * t**3 + coeffs[4] * t**4 + coeffs[5] * t**5

    @staticmethod
    def _quintic_vel(coeffs, t):
        return coeffs[1] + 2 * coeffs[2] * t + 3 * coeffs[3] * t**2 + 4 * coeffs[4] * t**3 + 5 * coeffs[5] * t**4

    @staticmethod
    def _quintic_acc(coeffs, t):
        return 2 * coeffs[2] + 6 * coeffs[3] * t + 12 * coeffs[4] * t**2 + 20 * coeffs[5] * t**3

    def _boundary(self, prev_p, p, next_p, T):
        zeros = np.zeros(self.ACTION_DIM)
        if prev_p is not None and next_p is not None:
            return (next_p - prev_p) / (2.0 * T), (next_p - 2.0 * p + prev_p) / (T * T)
        if prev_p is not None:
            return (p - prev_p) / T, zeros
        if next_p is not None:
            return (next_p - p) / T, zeros
        return zeros, zeros

    def _pick_waypoint(self, wps, nxt, T, t_from, passed_k, dt):
        delay = T * self.pass_delay
        for i, (k, t_arr, p) in enumerate(wps):
            if k <= passed_k:
                continue
            tau = t_arr + delay
            if tau - t_from < 0.5 * dt:
                continue
            prev_p = wps[i - 1][2] if i > 0 else None
            next_p = wps[i + 1][2] if i + 1 < len(wps) else nxt
            return (k, False, p, tau, *self._boundary(prev_p, p, next_p, T))
        if nxt is not None and wps:
            k, t_arr, p = wps[-1]
            tau = t_arr + delay + T
            if tau - t_from >= 0.5 * dt:
                return (k + 1, True, nxt, tau, *self._boundary(p, nxt, None, T))
        return None

    def _interpolation_loop(self) -> None:
        dt = 1.0 / self.interpolation_freq
        zeros = np.zeros(self.ACTION_DIM)
        s = v = a = None
        coeffs = None
        seg_t0 = seg_T = 0.0
        seg_k, seg_prov = -1, False
        passed_k = -1
        seen_seq = seen_reset = 0
        self._arm.set_speed_percent(100)

        while not self._interp_stop.is_set():
            t_start = time.perf_counter()
            with self._target_lock:
                wps = list(self._waypoints)
                nxt = self._next_target
                T = self._action_period
                seq = self._target_seq
                reset_seq = self._reset_seq

            if reset_seq != seen_reset:
                s = coeffs = None
                seen_reset = reset_seq

            if s is None and wps:
                passed_k, s = wps[0][0], wps[0][2].copy()
                v, a = zeros.copy(), zeros.copy()

            if s is not None and T is not None:
                t_from = t_start
                if coeffs is not None and t_start - seg_t0 >= seg_T:
                    s, v, a = (
                        self._quintic_eval(coeffs, seg_T),
                        self._quintic_vel(coeffs, seg_T),
                        self._quintic_acc(coeffs, seg_T),
                    )
                    if not seg_prov:
                        passed_k = seg_k
                    t_from = seg_t0 + seg_T
                    coeffs = None
                elif coeffs is not None and seg_prov and seq != seen_seq:
                    el = t_start - seg_t0
                    s, v, a = (
                        self._quintic_eval(coeffs, el),
                        self._quintic_vel(coeffs, el),
                        self._quintic_acc(coeffs, el),
                    )
                    coeffs = None

                if coeffs is None:
                    plan = self._pick_waypoint(wps, nxt, T, t_from, passed_k, dt)
                    if plan is not None:
                        seg_k, seg_prov, p, tau, vf, af = plan
                        seg_t0, seg_T = t_from, tau - t_from
                        coeffs = self._quintic_coeffs(s, p, v, vf, a, af, seg_T)
                    elif np.abs(v).max() > 1e-6 or np.abs(a).max() > 1e-6:
                        seg_k, seg_prov = -1, True
                        seg_t0, seg_T = t_from, T
                        coeffs = self._quintic_coeffs(s, s + 0.5 * v * T, v, zeros, a, zeros, T)
                    seen_seq = seq

                if coeffs is not None:
                    el = min(t_start - seg_t0, seg_T)
                    s, v, a = (
                        self._quintic_eval(coeffs, el),
                        self._quintic_vel(coeffs, el),
                        self._quintic_acc(coeffs, el),
                    )

            if s is not None:
                self._arm.move_j(list(np.radians(s[:7])))
                self._gripper.move_gripper_deg(float(s[7]))

            sleep_time = dt - (time.perf_counter() - t_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def reset_filter(self) -> None:
        with self._target_lock:
            self._waypoints.clear()
            self._next_target = None
            self._action_period = None
            self._reset_seq += 1

    def move_to_eval_pose(self, duration: float = 4.0) -> None:
        joints = self.eval_init if self.eval_init else self.joints_init
        if joints is None or self._arm is None:
            return
        self.reset_filter()
        time.sleep(0.05)
        self._raw_move_j(joints, 30)
        self._wait_until_reached(joints)
        self._arm.set_speed_percent(100)
        self._gripper.move_gripper_deg(GRIPPER_OPEN_DEG)
        time.sleep(duration)

    def get_state(self) -> np.ndarray:
        ja = self._arm.get_joint_angles()
        joints_deg = np.degrees(ja.msg) if ja is not None else [0.0] * 7
        gs = self._gripper.get_gripper_status()
        gripper_deg = gs.msg.value if gs is not None else 0.0
        return np.array([*joints_deg, gripper_deg], dtype=np.float32)

    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        if self.use_interpolation and self._interp_thread is not None:
            with self._target_lock:
                now = time.perf_counter()
                if self._waypoints:
                    k_last, t_last, _ = self._waypoints[-1]
                    measured = min(max(now - t_last, 1.0 / 60.0), 0.5)
                    self._action_period = (
                        measured
                        if self._action_period is None
                        else (1.0 - self.period_ema_alpha) * self._action_period + self.period_ema_alpha * measured
                    )
                    k = k_last + 1
                else:
                    k = 0
                self._waypoints.append((k, now, np.asarray(action, dtype=np.float64).copy()))
                self._next_target = (
                    np.asarray(next_action, dtype=np.float64).copy() if next_action is not None else None
                )
                self._target_seq += 1
        else:
            self._arm.set_speed_percent(100)
            self._arm.move_j(list(np.radians(action[:7])))
            self._gripper.move_gripper_deg(float(action[7]))

    def disconnect(self) -> None:
        if self._arm is None:
            return
        self._interp_stop.set()
        if self._interp_thread is not None:
            self._interp_thread.join(timeout=1.0)
            self._interp_thread = None

        keep_torque = False
        try:
            if self.return_to_init_on_disconnect and self.joints_init is not None:
                self._return_via_waypoints()
                self._gripper.move_gripper_deg(0.0)
                time.sleep(3.0)
        except Exception as e:
            print(f"Nero return-to-init aborted ({e}); keeping torque enabled for safety.")
            keep_torque = True

        try:
            if self.disable_on_disconnect and not keep_torque:
                self._gripper.disable_gripper()
                self._arm.disable(255)
            self._arm.disconnect()
        except Exception as e:
            print(f"Error disconnecting NeroRobot: {e}")
        self._arm = None
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected
