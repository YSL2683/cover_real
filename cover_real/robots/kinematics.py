from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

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


def _rot_error_axis_angle(R_tgt: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Compute world-frame so(3) orientation error vector (radians) from `R_cur` to `R_tgt`."""
    R_err = R_tgt @ R_cur.T
    v = 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    sin_t = float(np.linalg.norm(v))
    cos_t = 0.5 * (float(np.trace(R_err)) - 1.0)
    theta = math.atan2(sin_t, cos_t)
    if sin_t < 1e-6:
        if cos_t >= 0.0:
            return v * (1.0 + (theta * theta) / 6.0)
        # Near antipodal pi rotation: extract axis from symmetric (R_err + I) / 2
        S = 0.5 * (R_err + np.eye(3, dtype=np.float64))
        col_norms = np.linalg.norm(S, axis=0)
        k = int(np.argmax(col_norms))
        axis = S[:, k]
        norm_k = float(col_norms[k])
        if norm_k > 1e-8:
            return (axis / norm_k) * theta
        return np.array([theta, 0.0, 0.0], dtype=np.float64)
    return v * (theta / sin_t)


def _axis_angle_matrices_torch(axes: torch.Tensor, q_rad: torch.Tensor) -> torch.Tensor:
    """Build batched `[B, N, 4, 4]` local axis-angle homogeneous transforms (pure rotation)."""
    B, N = q_rad.shape
    c = torch.cos(q_rad)
    s = torch.sin(q_rad)
    v = 1.0 - c
    kx = axes[:, 0].unsqueeze(0)
    ky = axes[:, 1].unsqueeze(0)
    kz = axes[:, 2].unsqueeze(0)

    T = torch.zeros((B, N, 4, 4), dtype=q_rad.dtype, device=q_rad.device)
    T[..., 0, 0] = kx * kx * v + c
    T[..., 0, 1] = kx * ky * v - kz * s
    T[..., 0, 2] = kx * kz * v + ky * s
    T[..., 1, 0] = ky * kx * v + kz * s
    T[..., 1, 1] = ky * ky * v + c
    T[..., 1, 2] = ky * kz * v - kx * s
    T[..., 2, 0] = kz * kx * v - ky * s
    T[..., 2, 1] = kz * ky * v + kx * s
    T[..., 2, 2] = kz * kz * v + c
    T[..., 3, 3] = 1.0
    return T


def _axis_angle_to_rot_torch(omega: torch.Tensor) -> torch.Tensor:
    """Convert batched `[B, 3]` axis-angle vectors (radians) to `[B, 3, 3]` rotation matrices."""
    B = omega.shape[0]
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp(min=1e-16))
    small = theta2 < 1e-8

    a_reg = torch.sin(theta) / theta
    a_small = 1.0 - theta2 / 6.0
    a = torch.where(small, a_small, a_reg).unsqueeze(-1)

    b_reg = (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-16)
    b_small = 0.5 - theta2 / 24.0
    b = torch.where(small, b_small, b_reg).unsqueeze(-1)

    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    z = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    eye3 = torch.eye(3, dtype=omega.dtype, device=omega.device).unsqueeze(0).expand(B, 3, 3)
    return eye3 + a * K + b * torch.bmm(K, K)


def _rot_error_torch(R_tgt: torch.Tensor, R_cur: torch.Tensor) -> torch.Tensor:
    """Compute batched `[B, 3]` world-frame so(3) error vectors from `R_cur` to `R_tgt`."""
    R_err = torch.bmm(R_tgt, R_cur.transpose(-1, -2))
    v = 0.5 * torch.stack(
        [
            R_err[:, 2, 1] - R_err[:, 1, 2],
            R_err[:, 0, 2] - R_err[:, 2, 0],
            R_err[:, 1, 0] - R_err[:, 0, 1],
        ],
        dim=-1,
    )
    sin_t = torch.linalg.norm(v, dim=-1, keepdim=True)
    cos_t = 0.5 * (R_err[:, 0, 0] + R_err[:, 1, 1] + R_err[:, 2, 2] - 1.0).unsqueeze(-1)
    theta = torch.atan2(sin_t, cos_t)
    scale_small = 1.0 + (theta * theta) / 6.0
    scale_reg = theta / sin_t.clamp(min=1e-8)
    scale = torch.where(sin_t < 1e-4, scale_small, scale_reg)
    return v * scale


@dataclass(frozen=True)
class _JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray
    lower_deg: float | None = None
    upper_deg: float | None = None


class PiperKinematics:
    """Pure-NumPy & batched PyTorch FK, geometric Jacobian, and DLS IK from `piper_kinematics.urdf`."""

    def __init__(
        self,
        urdf_path: str | Path = DEFAULT_PIPER_URDF_PATH,
        tip_offset_z: float = 0.1358,
    ):
        self.urdf_path = Path(urdf_path)
        self.tip_offset_z = float(tip_offset_z)
        self._chain: list[_JointSpec] = self._parse_chain(self.urdf_path)

        rev_origins: list[np.ndarray] = []
        rev_axes: list[np.ndarray] = []
        lo_deg: list[float] = []
        hi_deg: list[float] = []
        acc_T = np.eye(4, dtype=np.float64)
        for spec in self._chain:
            acc_T = acc_T @ spec.origin_T
            if spec.joint_type in ("revolute", "continuous"):
                rev_origins.append(acc_T.copy())
                n = float(np.linalg.norm(spec.axis))
                rev_axes.append(
                    (spec.axis / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])).astype(np.float64)
                )
                lo_deg.append(spec.lower_deg if spec.lower_deg is not None else -180.0)
                hi_deg.append(spec.upper_deg if spec.upper_deg is not None else 180.0)
                acc_T = np.eye(4, dtype=np.float64)
        tip_T = np.eye(4, dtype=np.float64)
        tip_T[2, 3] = self.tip_offset_z
        self._rev_origin_T = np.stack(rev_origins, axis=0)  # (6, 4, 4)
        self._rev_axes = np.stack(rev_axes, axis=0)  # (6, 3)
        self._post_T = (acc_T @ tip_T).astype(np.float64)  # (4, 4)
        self.joint_limits_deg: tuple[np.ndarray, np.ndarray] = (
            np.asarray(lo_deg, dtype=np.float32),
            np.asarray(hi_deg, dtype=np.float32),
        )
        self._torch_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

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
            limit_el = j_el.find("limit")
            lower_deg = (
                math.degrees(float(limit_el.attrib["lower"]))
                if limit_el is not None and "lower" in limit_el.attrib
                else None
            )
            upper_deg = (
                math.degrees(float(limit_el.attrib["upper"]))
                if limit_el is not None and "upper" in limit_el.attrib
                else None
            )
            spec = _JointSpec(
                name=j_name,
                joint_type=j_type,
                parent=parent,
                child=child,
                origin_T=_origin_matrix(xyz, rpy),
                axis=axis,
                lower_deg=lower_deg,
                upper_deg=upper_deg,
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

    def forward_kinematics_and_jacobian(
        self, joints_deg: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(tip_pos [3], R_tip [3,3], geometric Jacobian [6,6])` wrt radians."""
        q_rad = np.deg2rad(np.asarray(joints_deg, dtype=np.float64).reshape(-1)[:6])
        T = np.eye(4, dtype=np.float64)
        p_joints = np.empty((6, 3), dtype=np.float64)
        z_joints = np.empty((6, 3), dtype=np.float64)
        for i in range(6):
            T = T @ self._rev_origin_T[i]
            p_joints[i] = T[:3, 3]
            z_joints[i] = T[:3, :3] @ self._rev_axes[i]
            T = T @ _axis_angle_matrix(self._rev_axes[i], float(q_rad[i]))

        T_tip = T @ self._post_T
        tip_pos = T_tip[:3, 3].copy()
        R_tip = T_tip[:3, :3].copy()

        J = np.empty((6, 6), dtype=np.float64)
        for i in range(6):
            J[:3, i] = np.cross(z_joints[i], tip_pos - p_joints[i])
            J[3:, i] = z_joints[i]
        return tip_pos, R_tip, J

    def _resolve_limits_6(
        self, joint_limits_deg: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = joint_limits_deg if joint_limits_deg is not None else self.joint_limits_deg
        return (
            np.asarray(lo, dtype=np.float64).reshape(-1)[:6],
            np.asarray(hi, dtype=np.float64).reshape(-1)[:6],
        )

    def solve_ik_delta(
        self,
        joints_deg: np.ndarray,
        delta_pos_m: np.ndarray,
        delta_rot_rad: np.ndarray | None = None,
        *,
        joint_limits_deg: tuple[np.ndarray, np.ndarray] | None = None,
        max_iters: int = 8,
        damping: float = 0.05,
        max_joint_delta_deg: float = 12.0,
        pos_tol_m: float = 1e-4,
        rot_tol_rad: float = 1e-3,
    ) -> np.ndarray:
        """Solve damped least-squares differential IK around `joints_deg[:6]`, preserving extra dims."""
        in_arr = np.asarray(joints_deg, dtype=np.float32).copy()
        q0_deg = in_arr[:6].astype(np.float64)
        lo_deg, hi_deg = self._resolve_limits_6(joint_limits_deg)
        box_lo = np.maximum(lo_deg, q0_deg - float(max_joint_delta_deg))
        box_hi = np.minimum(hi_deg, q0_deg + float(max_joint_delta_deg))
        if np.any(box_lo > box_hi):
            box_lo, box_hi = lo_deg, hi_deg

        p0, R0, _ = self.forward_kinematics_and_jacobian(q0_deg)
        p_tgt = p0 + np.asarray(delta_pos_m, dtype=np.float64).reshape(3)
        if delta_rot_rad is not None:
            omega = np.asarray(delta_rot_rad, dtype=np.float64).reshape(3)
            ang = float(np.linalg.norm(omega))
            R_delta = _axis_angle_matrix(omega, ang)[:3, :3] if ang > 1e-12 else np.eye(3, dtype=np.float64)
            R_tgt = R_delta @ R0
        else:
            R_tgt = R0

        q_deg = q0_deg.copy()
        lam2_eye = (float(damping) ** 2) * np.eye(6, dtype=np.float64)
        for _ in range(max(1, int(max_iters))):
            p_cur, R_cur, J = self.forward_kinematics_and_jacobian(q_deg)
            e_pos = p_tgt - p_cur
            e_rot = _rot_error_axis_angle(R_tgt, R_cur)
            if float(np.linalg.norm(e_pos)) < pos_tol_m and float(np.linalg.norm(e_rot)) < rot_tol_rad:
                break
            e = np.concatenate([e_pos, e_rot], axis=0)
            y = np.linalg.solve(J @ J.T + lam2_eye, e)
            dq_deg = np.rad2deg(J.T @ y)
            q_deg = np.clip(q_deg + dq_deg, box_lo, box_hi)

        out = in_arr
        out[:6] = q_deg.astype(np.float32)
        return out

    def _get_torch_constants(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        key = (device, dtype)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        rev_origin_T = torch.as_tensor(self._rev_origin_T, dtype=dtype, device=device)
        rev_axes = torch.as_tensor(self._rev_axes, dtype=dtype, device=device)
        post_T = torch.as_tensor(self._post_T, dtype=dtype, device=device)
        lo_t = torch.as_tensor(self.joint_limits_deg[0], dtype=dtype, device=device)
        hi_t = torch.as_tensor(self.joint_limits_deg[1], dtype=dtype, device=device)
        eye6 = torch.eye(6, dtype=dtype, device=device)
        vals = (rev_origin_T, rev_axes, post_T, lo_t, hi_t, eye6)
        self._torch_cache[key] = vals
        return vals

    def fk_and_jacobian_torch(self, q_rad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched PyTorch `[B, 6] -> (tip_pos [B, 3], R_tip [B, 3, 3], J [B, 6, 6])`."""
        rev_origin_T, rev_axes, post_T, _, _, _ = self._get_torch_constants(q_rad.device, q_rad.dtype)
        B = q_rad.shape[0]
        R_mats = _axis_angle_matrices_torch(rev_axes, q_rad)  # (B, 6, 4, 4)

        T = torch.eye(4, dtype=q_rad.dtype, device=q_rad.device).unsqueeze(0).expand(B, 4, 4).clone()
        p_list: list[torch.Tensor] = []
        z_list: list[torch.Tensor] = []
        for i in range(6):
            T = torch.matmul(T, rev_origin_T[i])
            p_list.append(T[:, :3, 3])
            z_list.append(torch.matmul(T[:, :3, :3], rev_axes[i]))
            T = torch.bmm(T, R_mats[:, i])

        T_tip = torch.matmul(T, post_T)
        tip_pos = T_tip[:, :3, 3]
        R_tip = T_tip[:, :3, :3]

        p_joints = torch.stack(p_list, dim=1)  # (B, 6, 3)
        z_joints = torch.stack(z_list, dim=1)  # (B, 6, 3)
        rel_p = tip_pos.unsqueeze(1) - p_joints
        J_lin = torch.linalg.cross(z_joints, rel_p, dim=-1)  # (B, 6, 3)
        J = torch.cat([J_lin, z_joints], dim=-1).transpose(-1, -2)  # (B, 6, 6)
        return tip_pos, R_tip, J

    def solve_ik_delta_torch(
        self,
        joints_deg: torch.Tensor,
        delta_pos_m: torch.Tensor,
        delta_rot_rad: torch.Tensor | None = None,
        *,
        joint_limits_deg: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor] | None = None,
        max_iters: int = 6,
        damping: float = 0.05,
        max_joint_delta_deg: float = 12.0,
    ) -> torch.Tensor:
        """Batched PyTorch differential DLS IK for `[D]` or `[B, D]` joints in degrees."""
        was_1d = joints_deg.dim() == 1
        in_2d = joints_deg.unsqueeze(0) if was_1d else joints_deg
        work_dtype = torch.float32 if in_2d.dtype not in (torch.float32, torch.float64) else in_2d.dtype
        q0_deg = in_2d[:, :6].to(dtype=work_dtype)
        B = q0_deg.shape[0]
        device = q0_deg.device

        dp_2d = (delta_pos_m.unsqueeze(0) if delta_pos_m.dim() == 1 else delta_pos_m).to(device=device, dtype=work_dtype)
        _, _, _, lo_def, hi_def, eye6 = self._get_torch_constants(device, work_dtype)
        if joint_limits_deg is not None:
            lo_t = torch.as_tensor(joint_limits_deg[0], dtype=work_dtype, device=device).reshape(-1)[:6]
            hi_t = torch.as_tensor(joint_limits_deg[1], dtype=work_dtype, device=device).reshape(-1)[:6]
        else:
            lo_t, hi_t = lo_def, hi_def
        box_lo = torch.maximum(lo_t.unsqueeze(0), q0_deg - float(max_joint_delta_deg))
        box_hi = torch.minimum(hi_t.unsqueeze(0), q0_deg + float(max_joint_delta_deg))
        invalid_box = (box_lo > box_hi).any(dim=-1, keepdim=True)
        box_lo = torch.where(invalid_box, lo_t.unsqueeze(0), box_lo)
        box_hi = torch.where(invalid_box, hi_t.unsqueeze(0), box_hi)

        rad_per_deg = math.pi / 180.0
        deg_per_rad = 180.0 / math.pi
        p0, R0, _ = self.fk_and_jacobian_torch(q0_deg * rad_per_deg)
        p_tgt = p0 + dp_2d
        if delta_rot_rad is not None:
            dr_2d = (delta_rot_rad.unsqueeze(0) if delta_rot_rad.dim() == 1 else delta_rot_rad).to(
                device=device, dtype=work_dtype
            )
            R_tgt = torch.bmm(_axis_angle_to_rot_torch(dr_2d), R0)
        else:
            R_tgt = R0

        q_deg = q0_deg.clone()
        lam2_I = (float(damping) ** 2) * eye6.unsqueeze(0)
        for _ in range(max(1, int(max_iters))):
            p_cur, R_cur, J = self.fk_and_jacobian_torch(q_deg * rad_per_deg)
            e = torch.cat([p_tgt - p_cur, _rot_error_torch(R_tgt, R_cur)], dim=-1)  # (B, 6)
            A = torch.bmm(J, J.transpose(-1, -2)) + lam2_I
            y = torch.linalg.solve(A, e.unsqueeze(-1))
            dq_deg = torch.bmm(J.transpose(-1, -2), y).squeeze(-1) * deg_per_rad
            q_deg = torch.clamp(q_deg + dq_deg, min=box_lo, max=box_hi)

        out = in_2d.clone()
        out[:, :6] = q_deg.to(dtype=out.dtype)
        return out.squeeze(0) if was_1d else out


def perturb_naction_ee_ik(
    *,
    base_naction: torch.Tensor,
    residual_naction: torch.Tensor,
    action_scaler: Any,
    kinematics: PiperKinematics,
    pos_noise_m: float,
    rot_noise_deg: float,
    distribution: str = "truncated_normal",
    clip_sigma: float = 3.0,
    mask_gripper: bool = True,
    joint_limits_deg: tuple[np.ndarray, np.ndarray] | None = None,
    damping: float = 0.05,
    max_joint_delta_deg: float = 12.0,
    max_iters: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturb nominal combined action in 6D EE space and map back via differential DLS IK.

    Supports both unbatched `[D]` (Actor rollout) and batched `[B, D]` (Learner TD3 smoothing) tensors.
    Returns `(noisy_combined_naction, noisy_residual_naction)` matching `base_naction` device and shape.
    """
    nom_combined = torch.clamp(base_naction + residual_naction, -1.0, 1.0)
    was_1d = nom_combined.dim() == 1
    nom_2d = nom_combined.unsqueeze(0) if was_1d else nom_combined
    B, D = nom_2d.shape
    dev, dt = nom_2d.device, nom_2d.dtype

    nom_deg_2d = action_scaler.unscale(nom_2d)

    p_std = max(0.0, float(pos_noise_m))
    r_std_rad = math.radians(max(0.0, float(rot_noise_deg)))
    if p_std <= 0.0:
        dp_m = torch.zeros((B, 3), device=dev, dtype=dt)
    elif distribution == "uniform":
        dp_m = (torch.rand((B, 3), device=dev, dtype=dt) * 2.0 - 1.0) * p_std
    else:
        lim_p = abs(float(clip_sigma)) * p_std
        dp_m = torch.clamp(torch.randn((B, 3), device=dev, dtype=dt) * p_std, -lim_p, lim_p)

    if r_std_rad <= 0.0:
        dr_rad = None
    elif distribution == "uniform":
        dr_rad = (torch.rand((B, 3), device=dev, dtype=dt) * 2.0 - 1.0) * r_std_rad
    else:
        lim_r = abs(float(clip_sigma)) * r_std_rad
        dr_rad = torch.clamp(torch.randn((B, 3), device=dev, dtype=dt) * r_std_rad, -lim_r, lim_r)

    noisy_deg_2d = kinematics.solve_ik_delta_torch(
        nom_deg_2d,
        dp_m,
        dr_rad,
        joint_limits_deg=joint_limits_deg,
        max_iters=max_iters,
        damping=damping,
        max_joint_delta_deg=max_joint_delta_deg,
    )
    noisy_combined_2d = torch.clamp(action_scaler.scale(noisy_deg_2d), -1.0, 1.0)
    if mask_gripper and D >= 7:
        noisy_combined_2d[:, -1] = nom_2d[:, -1]

    noisy_combined = noisy_combined_2d.squeeze(0) if was_1d else noisy_combined_2d
    noisy_residual = noisy_combined - base_naction
    if mask_gripper and D >= 7:
        noisy_residual[..., -1] = residual_naction[..., -1]
    return noisy_combined, noisy_residual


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
