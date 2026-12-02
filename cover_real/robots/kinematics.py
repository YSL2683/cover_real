from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PIPER_URDF_PATH = Path(__file__).resolve().parents[1] / "assets" / "piper_kinematics.urdf"


def _rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """Convert URDF roll-pitch-yaw (extrinsic XYZ == Rz(yaw) @ Ry(pitch) @ Rx(roll)) to 3x3 matrix."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _origin_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_to_rot(rpy)
    T[:3, 3] = xyz
    return T


def _axis_angle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if abs(angle_rad) < 1e-12:
        return T
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return T
    kx, ky, kz = (axis / norm).tolist()
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    v = 1.0 - c
    R = np.array(
        [
            [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
        ],
        dtype=np.float64,
    )
    T[:3, :3] = R
    return T


@dataclass(frozen=True)
class _JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray


class PiperKinematics:
    """Lightweight pure-NumPy forward kinematics parsed directly from `piper_kinematics.urdf`."""

    def __init__(
        self,
        urdf_path: str | Path = DEFAULT_PIPER_URDF_PATH,
        tip_offset_z: float = 0.1358,
    ):
        self.urdf_path = Path(urdf_path)
        self.tip_offset_z = float(tip_offset_z)
        self._chain: list[_JointSpec] = self._parse_chain(self.urdf_path)

    @staticmethod
    def _parse_chain(urdf_path: Path) -> list[_JointSpec]:
        root = ET.parse(urdf_path).getroot()
        by_parent: dict[str, _JointSpec] = {}
        for j_el in root.findall("joint"):
            j_type = j_el.attrib.get("type", "fixed")
            j_name = j_el.attrib["name"]
            parent_el = j_el.find("parent")
            child_el = j_el.find("child")
            if parent_el is None or child_el is None:
                continue
            parent = parent_el.attrib["link"]
            child = child_el.attrib["link"]
            orig_el = j_el.find("origin")
            xyz = np.fromstring(orig_el.attrib.get("xyz", "0 0 0"), sep=" ") if orig_el is not None else np.zeros(3)
            rpy = np.fromstring(orig_el.attrib.get("rpy", "0 0 0"), sep=" ") if orig_el is not None else np.zeros(3)
            axis_el = j_el.find("axis")
            axis = np.fromstring(axis_el.attrib.get("xyz", "0 0 1"), sep=" ") if axis_el is not None else np.array([0.0, 0.0, 1.0])
            spec = _JointSpec(
                name=j_name,
                joint_type=j_type,
                parent=parent,
                child=child,
                origin_T=_origin_matrix(xyz, rpy),
                axis=axis,
            )
            # Prefer arm chain leading to link6 / gripper_base rather than finger branches
            if parent not in by_parent or child in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_base"):
                by_parent[parent] = spec

        chain: list[_JointSpec] = []
        cur_link = "base_link"
        visited: set[str] = set()
        while cur_link in by_parent and cur_link not in visited:
            visited.add(cur_link)
            spec = by_parent[cur_link]
            chain.append(spec)
            cur_link = spec.child
            if cur_link == "gripper_base":
                break
        if len(chain) < 6:
            raise ValueError(f"Failed to extract 6-DoF PiPER chain from {urdf_path}; got {[j.name for j in chain]}")
        return chain

    def forward_kinematics(self, joints_deg: np.ndarray) -> dict[str, np.ndarray]:
        """Compute `link6` and gripper `tip` 3D positions (meters) in `base_link` frame."""
        q_rad = np.deg2rad(np.asarray(joints_deg, dtype=np.float64).reshape(-1)[:6])
        T = np.eye(4, dtype=np.float64)
        T_link6 = None
        rev_idx = 0
        for spec in self._chain:
            T = T @ spec.origin_T
            if spec.joint_type in ("revolute", "continuous"):
                T = T @ _axis_angle_matrix(spec.axis, float(q_rad[rev_idx]))
                rev_idx += 1
            if spec.child == "link6":
                T_link6 = T.copy()
        if T_link6 is None:
            T_link6 = T.copy()
        tip = (T @ np.array([0.0, 0.0, self.tip_offset_z, 1.0], dtype=np.float64))[:3]
        return {
            "link6": T_link6[:3, 3].copy(),
            "tip": tip.copy(),
            "T_link6": T_link6,
        }


@dataclass
class WorkspaceBounds:
    """3D Cartesian safety bounding box (in meters, `base_link` frame)."""

    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    z_min: float | None = None
    z_max: float | None = None
    tip_offset_z: float = 0.1358
    check_wrist_link: bool = True
    enabled: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> WorkspaceBounds | None:
        if not raw or not bool(raw.get("enabled", True)):
            return None
        def _opt_float(k: str) -> float | None:
            v = raw.get(k)
            return float(v) if v is not None else None
        return cls(
            x_min=_opt_float("x_min"),
            x_max=_opt_float("x_max"),
            y_min=_opt_float("y_min"),
            y_max=_opt_float("y_max"),
            z_min=_opt_float("z_min"),
            z_max=_opt_float("z_max"),
            tip_offset_z=float(raw.get("tip_offset_z", 0.1358)),
            check_wrist_link=bool(raw.get("check_wrist_link", True)),
            enabled=True,
        )

    def violation_distance(self, fk_out: dict[str, np.ndarray]) -> tuple[float, str | None]:
        """Return total L1 violation distance (m) and human-readable reason (0.0, None if valid)."""
        if not self.enabled:
            return 0.0, None
        points = [("tip", fk_out["tip"])]
        if self.check_wrist_link and "link6" in fk_out:
            points.append(("link6", fk_out["link6"]))

        axes = (
            ("x", 0, self.x_min, self.x_max),
            ("y", 1, self.y_min, self.y_max),
            ("z", 2, self.z_min, self.z_max),
        )
        total_v = 0.0
        first_reason: str | None = None
        for pt_name, xyz in points:
            for ax_name, idx, lo, hi in axes:
                val = float(xyz[idx])
                if lo is not None and val < lo:
                    total_v += lo - val
                    if first_reason is None:
                        first_reason = f"{pt_name} {ax_name}={val:.3f}m < {ax_name}_min={lo:.3f}m"
                if hi is not None and val > hi:
                    total_v += val - hi
                    if first_reason is None:
                        first_reason = f"{pt_name} {ax_name}={val:.3f}m > {ax_name}_max={hi:.3f}m"
        return total_v, first_reason

    def enforce(
        self,
        target_deg: np.ndarray,
        current_deg: np.ndarray,
        kinematics: PiperKinematics,
    ) -> tuple[np.ndarray, bool, str | None, dict[str, np.ndarray]]:
        """Clamp target arm joints onto workspace boundary via bisection (never blocks inward recovery)."""
        tgt = np.asarray(target_deg, dtype=np.float32).copy()
        cur = np.asarray(current_deg, dtype=np.float32).copy()
        fk_tgt = kinematics.forward_kinematics(tgt)
        v_tgt, reason_tgt = self.violation_distance(fk_tgt)
        if v_tgt <= 0.0:
            return tgt, False, None, fk_tgt

        fk_cur = kinematics.forward_kinematics(cur)
        v_cur, _ = self.violation_distance(fk_cur)
        if v_cur > 0.0:
            # Already outside: allow any step that strictly moves closer to the valid workspace.
            if v_tgt < v_cur - 1e-6:
                return tgt, False, None, fk_tgt
            held = tgt.copy()
            held[:6] = cur[:6]
            return held, True, reason_tgt, fk_cur

        # Currently inside valid workspace, target exits: bisect arm joints [0..5].
        lo = 0.0
        hi = 1.0
        best_q6 = cur[:6].copy()
        best_fk = fk_cur
        delta6 = tgt[:6] - cur[:6]
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            cand = cur.copy()
            cand[:6] = cur[:6] + mid * delta6
            fk_mid = kinematics.forward_kinematics(cand)
            v_mid, _ = self.violation_distance(fk_mid)
            if v_mid <= 0.0:
                lo = mid
                best_q6 = cand[:6]
                best_fk = fk_mid
            else:
                hi = mid

        safe = tgt.copy()
        safe[:6] = best_q6
        return safe, True, reason_tgt, best_fk
