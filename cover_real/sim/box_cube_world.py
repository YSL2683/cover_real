from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

AGX_URDF_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "agx_arm_urdf"
OFFICIAL_PIPER_URDF_PATH = AGX_URDF_ASSETS_DIR / "piper" / "urdf" / "piper_with_gripper.urdf"

SIM_EVAL_INIT_JOINTS_DEG: list[float] = [0.0, 72.0, -68.0, 0.0, 62.0, 0.0]
SIM_IDLE_GRIPPER_DEG: float = 101.4
SIM_MAX_FINGER_SLIDE_M: float = 0.035

# Wrist camera mount & ELP-USBFHD01M-L21 CAD extrinsics (nero_wrist-camera-mount.iam)
WRIST_MOUNT_FLANGE_Z_M: float = 0.046
WRIST_CAM_TILT_DEG: float = 10.0
WRIST_CAM_FOVY_DEG: float = 76.0
WRIST_CAM_OFFSET_IN_LINK6_M: tuple[float, float, float] = (-0.05408, 0.0, 0.0595)

BOX_CENTER = np.array([0.275, 0.072, 0.0], dtype=np.float64)
BOX_HALF = np.array([0.054, 0.054, 0.026], dtype=np.float64)
LID_HINGE_POS = np.array([0.329, 0.072, 0.054], dtype=np.float64)
CUBE_NOMINAL_POS = np.array([0.275, -0.078, 0.017], dtype=np.float64)
CUBE_HALF = 0.017


def build_piper_box_cube_xml() -> str:
    """MJCF model using official AgileX PiPER + AGX Gripper URDF kinematics & STL meshes."""
    return f"""<mujoco model="piper_box_cube_sim">
  <compiler angle="radian" eulerseq="XYZ" meshdir="{AGX_URDF_ASSETS_DIR}"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <quality shadowsize="0"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
  </visual>

  <default>
    <geom contype="1" conaffinity="1" margin="0" solref="0.02 1.2" solimp="0.90 0.95 0.001"/>
    <joint armature="0.05" damping="2.5"/>
  </default>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.32 0.35 0.39" rgb2="0.26 0.29 0.33" width="256" height="256"/>
    <material name="table_mat" texture="grid_tex" texrepeat="8 8" reflectance="0.03"/>
    <material name="workspace_white" rgba="0.93 0.94 0.95 1" specular="0.06" shininess="0.1" reflectance="0.02"/>
    <material name="piper_body" rgba="0.16 0.17 0.19 1" specular="0.35" shininess="0.4"/>
    <material name="piper_metal" rgba="0.68 0.70 0.74 1" specular="0.5" shininess="0.6"/>
    <material name="piper_finger" rgba="0.22 0.24 0.28 1" specular="0.25" shininess="0.25"/>
    <material name="box_wood" rgba="0.78 0.62 0.40 1"/>
    <material name="lid_blue" rgba="0.24 0.48 0.78 1"/>
    <material name="handle_cyan" rgba="0.10 0.78 0.78 1"/>
    <material name="cube_red" rgba="0.88 0.20 0.18 1"/>
    <material name="mount_white" rgba="0.86 0.87 0.89 1"/>
    <material name="mount_bolt" rgba="0.35 0.38 0.42 1"/>
    <material name="pcb_blue" rgba="0.16 0.24 0.82 1"/>
    <material name="lens_black" rgba="0.12 0.13 0.15 1"/>
    <material name="usb_white" rgba="0.94 0.94 0.96 1"/>

    <mesh name="m_base_link" file="piper/meshes/base_link.stl"/>
    <mesh name="m_link1" file="piper/meshes/link1.stl"/>
    <mesh name="m_link2" file="piper/meshes/link2.stl"/>
    <mesh name="m_link3" file="piper/meshes/link3.stl"/>
    <mesh name="m_link4" file="piper/meshes/link4.stl"/>
    <mesh name="m_link5" file="piper/meshes/link5.stl"/>
    <mesh name="m_link6" file="piper/meshes/link6.stl"/>
    <mesh name="m_flange" file="piper/meshes/flange.stl"/>
    <mesh name="m_gripper_base" file="agx_gripper/meshes/gripper_base.stl"/>
    <mesh name="m_gripper_link1" file="agx_gripper/meshes/gripper_link1.stl"/>
    <mesh name="m_gripper_link2" file="agx_gripper/meshes/gripper_link2.stl"/>
  </asset>

  <worldbody>
    <light pos="0.55 0.0 1.35" dir="-0.2 0.0 -1.0" directional="true" castshadow="false" diffuse="0.58 0.58 0.58" specular="0.08 0.08 0.08"/>
    <light pos="0.2 0.6 1.0" dir="0.0 -0.4 -0.9" directional="true" castshadow="false" diffuse="0.24 0.24 0.24" specular="0.04 0.04 0.04"/>

    <!-- Recessed Lab Bench Tabletop & Flush Matte-White Robot Workspace Plate (top at Z=0.0) -->
    <geom name="table_plane" type="plane" pos="0 0 -0.008" size="1.5 1.5 0.05" material="table_mat" friction="1.0 0.02 0.005"/>
    <geom name="workspace_plate" type="box" pos="0.18 0.0 -0.004" size="0.30 0.28 0.004" material="workspace_white" friction="1.0 0.02 0.005"/>

    <!-- Fixed Main Front-Facing Camera (robomimic agentview framing centered at Y=0) -->
    <camera name="main" pos="0.82 0.0 0.50" xyaxes="0.0 1.0 0.0 -0.52037 0.0 0.853941" fovy="45"/>

    <!-- Official AgileX PiPER 6-DoF Arm + AGX Gripper (agx_arm_urdf/piper) -->
    <body name="base_link" pos="0 0 0">
      <inertial pos="-0.004736 2.57e-5 0.04145" mass="1.02" fullinertia="0.00267433 0.00282612 0.00089624 -7.3e-7 -0.00017389 4e-7"/>
      <geom name="g_base_link" type="mesh" mesh="m_base_link" material="piper_body" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.123">
        <inertial pos="0.00032 -0.00041 -0.00348" mass="0.71" fullinertia="0.00050027 0.00040879 0.00045802 7.8e-7 6.26e-6 4.62e-6"/>
        <joint name="joint1" type="hinge" axis="0 0 1" range="-2.6179938 2.6179938"/>
        <geom name="g_link1" type="mesh" mesh="m_link1" material="piper_body" contype="0" conaffinity="0"/>

        <body name="link2" pos="0 0 0" euler="1.5707963 -0.1357866 -3.1415926">
          <inertial pos="0.21852 -0.00861 0.00126" mass="1.16" fullinertia="0.00111915 0.06763251 0.067559 0.00182916 0.00019233 7.67e-6"/>
          <joint name="joint2" type="hinge" axis="0 0 1" range="0 3.1415926"/>
          <geom name="g_link2" type="mesh" mesh="m_link2" material="piper_body" contype="0" conaffinity="0"/>

          <body name="link3" pos="0.28503 0 0" euler="0 0 -1.7938494">
            <inertial pos="-0.01999 -0.14808 -0.00053" mass="0.50" fullinertia="0.01347608 0.00046377 0.01363321 0.00161034 6.6e-7 1.62e-6"/>
            <joint name="joint3" type="hinge" axis="0 0 1" range="-2.9670597 0"/>
            <geom name="g_link3" type="mesh" mesh="m_link3" material="piper_body" contype="0" conaffinity="0"/>

            <body name="link4" pos="-0.02198 -0.25075 0" euler="1.5707963 0 0">
              <inertial pos="0.00013 -0.00076 -0.00394" mass="0.38" fullinertia="0.00017844 0.00018914 0.00014613 6.2e-7 6.7e-7 4.08e-6"/>
              <joint name="joint4" type="hinge" axis="0 0 1" range="-1.7453292 1.7453292"/>
              <geom name="g_link4" type="mesh" mesh="m_link4" material="piper_body" contype="0" conaffinity="0"/>

              <body name="link5" pos="0 0 0" euler="-1.5707963 0 0">
                <inertial pos="0.00018 -0.06104 -0.00227" mass="0.383" fullinertia="0.00172318 0.00017936 0.00171172 2.59e-6 1.0e-7 9.90e-6"/>
                <joint name="joint5" type="hinge" axis="0 0 1" range="-1.2217304 1.2217304"/>
                <geom name="g_link5" type="mesh" mesh="m_link5" material="piper_body" contype="0" conaffinity="0"/>

                <body name="link6" pos="0.000088259 -0.091 0" euler="1.5707963 0 0">
                  <inertial pos="0.00135 0 -0.00345" mass="0.01655" diaginertia="2e-6 2e-6 3e-6"/>
                  <joint name="joint6" type="hinge" axis="0 0 1" range="-2.9670597 2.9670597"/>
                  <geom name="g_link6" type="mesh" mesh="m_link6" material="piper_metal" contype="0" conaffinity="0"/>

                  <body name="flange_link" pos="0 0 0">
                    <inertial pos="0.00115 0.00078 0.00480" mass="0.04" diaginertia="1e-5 1.1e-5 2e-5"/>
                    <geom name="g_flange" type="mesh" mesh="m_flange" material="piper_metal" contype="0" conaffinity="0"/>

                    <body name="gripper_base" pos="0 0 0.0045">
                      <inertial pos="-0.00018 8e-5 0.03214" mass="0.45" diaginertia="0.000467 0.000209 0.000444"/>
                      <geom name="g_gripper_base" type="mesh" mesh="m_gripper_base" material="piper_body" contype="0" conaffinity="0"/>
                      <site name="tcp_site" pos="0 0 0.130" size="0.005" rgba="0.1 0.9 0.2 0.0"/>

                      <!-- Wrist Camera Mount bolted directly to gripper_base -X M3 tab (X=-38mm, Y=+/-6mm, Z_gb=46mm) -->
                      <body name="wrist_camera_mount" pos="0 0 0.046">
                        <inertial pos="-0.05 0 -0.01" mass="0.045" diaginertia="0.00003 0.00003 0.00003"/>
                        <geom name="g_wcam_clamp" type="box" pos="-0.033 0 -0.011" size="0.009 0.01725 0.011" material="mount_white" contype="0" conaffinity="0"/>
                        <geom name="g_wcam_bolt_l" type="cylinder" pos="-0.038 0.006 -0.008" size="0.0028 0.0145" material="mount_bolt" contype="0" conaffinity="0"/>
                        <geom name="g_wcam_bolt_r" type="cylinder" pos="-0.038 -0.006 -0.008" size="0.0028 0.0145" material="mount_bolt" contype="0" conaffinity="0"/>
                        <body name="wrist_camera_housing" pos="-0.05787 0 -0.01247" euler="0 0.174533 0">
                          <inertial pos="0 0 0" mass="0.030" diaginertia="0.00001 0.00001 0.00001"/>
                          <geom name="g_wcam_backplate" type="box" pos="0 0 -0.0045" size="0.0182 0.01725 0.0025" material="mount_white" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_wall_l" type="box" pos="0 0.0160 0.0025" size="0.0182 0.00125 0.0055" material="mount_white" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_wall_r" type="box" pos="0 -0.0160 0.0025" size="0.0182 0.00125 0.0055" material="mount_white" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_wall_outer" type="box" pos="-0.0170 0 0.0025" size="0.0014 0.01725 0.0055" material="mount_white" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_pcb" type="box" pos="0 0 0" size="0.0155 0.0146 0.00075" material="pcb_blue" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_usb_jst" type="box" pos="0.009 0 -0.0055" size="0.0035 0.006 0.0025" material="usb_white" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_lens_base" type="box" pos="0 0 0.0045" size="0.007 0.007 0.004" material="lens_black" contype="0" conaffinity="0"/>
                          <geom name="g_wcam_lens_barrel" type="cylinder" pos="0 0 0.0145" size="0.0075 0.006" material="lens_black" contype="0" conaffinity="0"/>
                          <camera name="wrist" pos="0 0 0.0218" xyaxes="0 -1 0 -1 0 0" fovy="76"/>
                        </body>
                      </body>

                      <!-- Official AGX Gripper Parallel Fingers (visual STL + aligned inner-pad collision box) -->
                      <body name="gripper_link1" pos="0 0 0.138" euler="1.5707963 0 0">
                        <inertial pos="0.00065 -0.04919 0.00972" mass="0.025" diaginertia="1.0831e-5 5.439e-6 1.4183e-5"/>
                        <joint name="gripper_joint1" type="slide" axis="0 0 1" range="0 0.05" armature="0.01" damping="1.5"/>
                        <geom name="g_finger_1_vis" type="mesh" mesh="m_gripper_link1" material="piper_finger" contype="0" conaffinity="0"/>
                        <geom name="g_finger_1_col" type="box" pos="0 -0.020 0.006" size="0.010 0.023 0.006" rgba="0 0 0 0" condim="3" friction="2.2 0.02 0.005"/>
                      </body>

                      <body name="gripper_link2" pos="0 0 0.138" euler="1.5707963 0 -3.1415926">
                        <inertial pos="0.00065 -0.04919 0.00972" mass="0.025" diaginertia="1.0831e-5 5.439e-6 1.4183e-5"/>
                        <joint name="gripper_joint2" type="slide" axis="0 0 -1" range="-0.05 0" armature="0.01" damping="1.5"/>
                        <geom name="g_finger_2_vis" type="mesh" mesh="m_gripper_link2" material="piper_finger" contype="0" conaffinity="0"/>
                        <geom name="g_finger_2_col" type="box" pos="0 -0.020 0.006" size="0.010 0.023 0.006" rgba="0 0 0 0" condim="3" friction="2.2 0.02 0.005"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Storage Box (fixed on table at x=0.275, y=0.072; inner cavity 0.096 x 0.096 x 0.046m) -->
    <body name="storage_box" pos="0.275 0.072 0.0">
      <geom name="box_bottom" type="box" pos="0 0 0.003" size="0.054 0.054 0.003" material="box_wood"/>
      <geom name="box_wall_front" type="box" pos="-0.051 0 0.026" size="0.003 0.054 0.026" material="box_wood"/>
      <geom name="box_wall_back" type="box" pos="0.051 0 0.026" size="0.003 0.054 0.026" material="box_wood"/>
      <geom name="box_wall_left" type="box" pos="0 0.051 0.026" size="0.048 0.003 0.026" material="box_wood"/>
      <geom name="box_wall_right" type="box" pos="0 -0.051 0.026" size="0.048 0.003 0.026" material="box_wood"/>
    </body>

    <!-- Hinged Box Lid pivoted along +Y at back edge (x=0.329, y=0.072, z=0.054) -->
    <body name="box_lid" pos="0.329 0.072 0.054">
      <inertial pos="-0.054 0 0.006" mass="0.035" diaginertia="0.00010 0.00010 0.00015"/>
      <joint name="lid_hinge" type="hinge" axis="0 1 0" range="0.0 1.92" damping="0.06" frictionloss="0.006" armature="0.002"/>
      <geom name="lid_panel" type="box" pos="-0.054 0 0.004" size="0.054 0.054 0.004" material="lid_blue" friction="0.8 0.02 0.005"/>
      <!-- Raised cylindrical-style grasp handle on lid front-center (pivotable inside condim=3 fingers) -->
      <geom name="lid_handle" type="cylinder" pos="-0.090 0 0.022" euler="1.5708 0 0" size="0.0085 0.009" material="handle_cyan" condim="3" friction="2.2 0.02 0.005"/>
      <geom name="lid_handle_stem" type="box" pos="-0.090 0 0.012" size="0.006 0.005 0.006" material="handle_cyan"/>
    </body>

    <!-- Free-Body Red Cube next to Box -->
    <body name="cube_body" pos="0.275 -0.078 0.017">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.00001 0.00001 0.00001"/>
      <geom name="cube_geom" type="box" pos="0 0 0" size="0.017 0.017 0.017" material="cube_red" condim="4" friction="2.2 0.02 0.005"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_j1" joint="joint1" kp="240" kv="20" forcerange="-80 80"/>
    <position name="act_j2" joint="joint2" kp="280" kv="24" forcerange="-80 80"/>
    <position name="act_j3" joint="joint3" kp="260" kv="22" forcerange="-80 80"/>
    <position name="act_j4" joint="joint4" kp="180" kv="15" forcerange="-50 50"/>
    <position name="act_j5" joint="joint5" kp="200" kv="18" forcerange="-50 50"/>
    <position name="act_j6" joint="joint6" kp="160" kv="14" forcerange="-40 40"/>
    <position name="act_g1" joint="gripper_joint1" kp="500" kv="25" forcerange="-35 35"/>
    <position name="act_g2" joint="gripper_joint2" kp="500" kv="25" forcerange="-35 35"/>
  </actuator>
</mujoco>"""


class MuJoCoBoxCubeWorld:
    """Thread-safe MuJoCo simulation world for PiPER Box-Lid + Cube manipulation."""

    def __init__(
        self,
        *,
        cube_noise_xy: float = 0.015,
        seed: int | None = None,
    ):
        self.cube_noise_xy = float(cube_noise_xy)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()

        self.model = mujoco.MjModel.from_xml_string(build_piper_box_cube_xml())
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)

        self._tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self._workspace_plate_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "workspace_plate")
        self._lid_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "lid_hinge")
        self._cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self._arm_qpos_ids = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")])
            for i in range(1, 7)
        ]
        self._fl_qpos_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_joint1")]
        )
        self._fr_qpos_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_joint2")]
        )
        self._lid_qpos_adr = int(self.model.jnt_qposadr[self._lid_jnt_id])
        self._cube_qpos_adr = int(self.model.jnt_qposadr[self._cube_jnt_id])

        self._mesh_bboxes: list[tuple[np.ndarray, np.ndarray]] = []
        for mid in range(self.model.nmesh):
            v_adr = int(self.model.mesh_vertadr[mid])
            v_num = int(self.model.mesh_vertnum[mid])
            verts = self.model.mesh_vert[v_adr : v_adr + v_num]
            self._mesh_bboxes.append((verts.min(axis=0).astype(np.float64), verts.max(axis=0).astype(np.float64)))

        self._lid_was_opened = False
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._gl_backend_mode: str = "uninitialized"
        self.reset()

    @staticmethod
    def gripper_deg_to_slide(gripper_deg: float) -> float:
        frac = float(np.clip(gripper_deg / SIM_IDLE_GRIPPER_DEG, 0.0, 1.0))
        return frac * SIM_MAX_FINGER_SLIDE_M

    @staticmethod
    def slide_to_gripper_deg(slide_m: float) -> float:
        frac = float(np.clip(slide_m / SIM_MAX_FINGER_SLIDE_M, 0.0, 1.0))
        return frac * SIM_IDLE_GRIPPER_DEG

    def reset(
        self,
        *,
        cube_noise_xy: float | None = None,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        noise = self.cube_noise_xy if cube_noise_xy is None else float(cube_noise_xy)

        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            q_init_rad = np.radians(SIM_EVAL_INIT_JOINTS_DEG)
            for idx, adr in enumerate(self._arm_qpos_ids):
                self.data.qpos[adr] = float(q_init_rad[idx])
                self.data.ctrl[idx] = float(q_init_rad[idx])

            slide = self.gripper_deg_to_slide(SIM_IDLE_GRIPPER_DEG)
            self.data.qpos[self._fl_qpos_adr] = slide
            self.data.qpos[self._fr_qpos_adr] = -slide
            self.data.ctrl[6] = slide
            self.data.ctrl[7] = -slide

            self.data.qpos[self._lid_qpos_adr] = 0.0

            dx = float(self._rng.uniform(-noise, noise)) if noise > 0 else 0.0
            dy = float(self._rng.uniform(-noise, noise)) if noise > 0 else 0.0
            self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = [
                CUBE_NOMINAL_POS[0] + dx,
                CUBE_NOMINAL_POS[1] + dy,
                CUBE_NOMINAL_POS[2],
            ]
            self.data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]

            self._lid_was_opened = False
            mujoco.mj_forward(self.model, self.data)

    def get_joint_state_deg(self) -> np.ndarray:
        with self._lock:
            joints_deg = [math.degrees(float(self.data.qpos[adr])) for adr in self._arm_qpos_ids]
            avg_slide = 0.5 * (float(self.data.qpos[self._fl_qpos_adr]) - float(self.data.qpos[self._fr_qpos_adr]))
            grip_deg = self.slide_to_gripper_deg(avg_slide)
            return np.array([*joints_deg, grip_deg], dtype=np.float32)

    def step_action_deg(self, action_deg: np.ndarray, control_freq: float = 20.0) -> None:
        act = np.asarray(action_deg, dtype=np.float64).reshape(7)
        q_rad = np.radians(act[:6])
        slide = self.gripper_deg_to_slide(float(act[6]))
        n_substeps = max(1, int(round(1.0 / (max(float(control_freq), 1.0) * self.model.opt.timestep))))

        with self._lock:
            for i in range(6):
                lo, hi = self.model.jnt_range[i]
                self.data.ctrl[i] = float(np.clip(q_rad[i], lo, hi))
            self.data.ctrl[6] = slide
            self.data.ctrl[7] = -slide

            for _ in range(n_substeps):
                mujoco.mj_step(self.model, self.data)
                if math.degrees(float(self.data.qpos[self._lid_qpos_adr])) >= 72.0:
                    self._lid_was_opened = True

    def get_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return (
                self.data.site_xpos[self._tcp_site_id].copy(),
                self.data.site_xmat[self._tcp_site_id].reshape(3, 3).copy(),
            )

    def get_lid_handle_world_pos(self) -> np.ndarray:
        with self._lock:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lid_handle")
            return self.data.geom_xpos[gid].copy()

    def get_cube_world_pos(self) -> np.ndarray:
        with self._lock:
            return self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3].copy()

    def get_task_metrics(self) -> dict[str, Any]:
        with self._lock:
            lid_deg = math.degrees(float(self.data.qpos[self._lid_qpos_adr]))
            cube_pos = self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3].copy()

            in_x = abs(cube_pos[0] - BOX_CENTER[0]) <= 0.042
            in_y = abs(cube_pos[1] - BOX_CENTER[1]) <= 0.042
            in_z = 0.005 <= cube_pos[2] <= 0.052
            cube_in_box = bool(in_x and in_y and in_z)
            lid_closed = bool(lid_deg <= 12.0)
            lid_open_now = bool(lid_deg >= 72.0)
            task_success = bool(self._lid_was_opened and cube_in_box and lid_closed)

            if task_success:
                stage = "COMPLETED"
            elif self._lid_was_opened and cube_in_box:
                stage = "CLOSE_LID"
            elif self._lid_was_opened:
                stage = "PICK_AND_PLACE_CUBE"
            elif lid_deg >= 15.0:
                stage = "OPENING_LID"
            else:
                stage = "READY"

            return {
                "lid_angle_deg": round(lid_deg, 1),
                "lid_was_opened": bool(self._lid_was_opened),
                "lid_open_now": lid_open_now,
                "lid_closed": lid_closed,
                "cube_pos": [round(float(v), 4) for v in cube_pos],
                "cube_in_box": cube_in_box,
                "task_success": task_success,
                "stage": stage,
            }

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_z_axis: np.ndarray | None = None,
        *,
        rot_weight: float = 0.35,
        damping: float = 1e-3,
        max_iters: int = 45,
    ) -> np.ndarray:
        """Damped least-squares Jacobian IK on `tcp_site`, returning (6,) target degrees."""
        tgt_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tgt_z = (
            np.asarray(target_z_axis, dtype=np.float64).reshape(3)
            if target_z_axis is not None
            else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        )
        tgt_z = tgt_z / max(np.linalg.norm(tgt_z), 1e-8)

        with self._lock:
            self._ik_data.qpos[:] = self.data.qpos[:]
            q_idx = self._arm_qpos_ids
            nv = self.model.nv
            jacp = np.zeros((3, nv), dtype=np.float64)
            jacr = np.zeros((3, nv), dtype=np.float64)

            for _ in range(max_iters):
                mujoco.mj_forward(self.model, self._ik_data)
                pos_cur = self._ik_data.site_xpos[self._tcp_site_id]
                mat_cur = self._ik_data.site_xmat[self._tcp_site_id].reshape(3, 3)
                z_cur = mat_cur[:, 2]

                pos_err = tgt_pos - pos_cur
                rot_err = np.cross(z_cur, tgt_z)
                if np.linalg.norm(pos_err) < 4e-4 and np.linalg.norm(rot_err) < 1.5e-2:
                    break

                mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._tcp_site_id)
                J = np.vstack([jacp[:, :6], rot_weight * jacr[:, :6]])
                err = np.concatenate([pos_err, rot_weight * rot_err])
                dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)

                for i, adr in enumerate(q_idx):
                    lo, hi = self.model.jnt_range[i]
                    self._ik_data.qpos[adr] = float(np.clip(self._ik_data.qpos[adr] + 0.55 * dq[i], lo, hi))

            return np.array([math.degrees(float(self._ik_data.qpos[adr])) for adr in q_idx], dtype=np.float32)

    def _try_gl_render(self, camera_name: str, width: int, height: int) -> np.ndarray | None:
        global _GLOBAL_GL_FAILED
        if self._gl_backend_mode == "software" or _GLOBAL_GL_FAILED:
            self._gl_backend_mode = "software"
            return None
        key = (int(height), int(width))
        if key not in self._renderers:
            if (
                threading.current_thread() is not threading.main_thread()
                and os.environ.get("MUJOCO_GL", "").lower() not in ("egl", "osmesa")
            ):
                self._gl_backend_mode = "software"
                return None
            try:
                renderer = mujoco.Renderer(self.model, height=int(height), width=int(width))
                self._renderers[key] = renderer
                self._gl_backend_mode = f"mujoco_gl({os.environ.get('MUJOCO_GL', 'default')})"
            except Exception:
                _GLOBAL_GL_FAILED = True
                self._gl_backend_mode = "software"
                return None

        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera_name)
        return renderer.render().copy()

    def _software_render(self, camera_name: str, width: int, height: int) -> np.ndarray:
        """Fast 3D projective OpenCV renderer using exact MuJoCo camera & geom poses (headless fallback)."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy_deg = float(self.model.cam_fovy[cam_id])
        fy = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
        fx = fy
        cx, cy = width * 0.5, height * 0.5

        if camera_name == "wrist":
            img = np.full((height, width, 3), (238, 241, 245), dtype=np.uint8)
        else:
            img = np.full((height, width, 3), (115, 122, 132), dtype=np.uint8)
            if camera_name == "main":
                img[: int(height * 0.28), :] = (165, 174, 188)

        def project_world(pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rel = (pts_w - cam_pos) @ cam_mat
            depth = -rel[:, 2]
            u = fx * (rel[:, 0] / np.maximum(depth, 1e-4)) + cx
            v = cy - fy * (rel[:, 1] / np.maximum(depth, 1e-4))
            return np.stack([u, v], axis=-1), depth

        if camera_name != "wrist":
            for gx in np.linspace(-0.2, 0.7, 10):
                pts_uv, dep = project_world(np.array([[gx, -0.45, -0.008], [gx, 0.45, -0.008]]))
                if np.all(dep > 0.03):
                    cv2.line(img, tuple(np.int32(pts_uv[0])), tuple(np.int32(pts_uv[1])), (95, 102, 112), 1)
            for gy in np.linspace(-0.45, 0.45, 10):
                pts_uv, dep = project_world(np.array([[-0.2, gy, -0.008], [0.7, gy, -0.008]]))
                if np.all(dep > 0.03):
                    cv2.line(img, tuple(np.int32(pts_uv[0])), tuple(np.int32(pts_uv[1])), (95, 102, 112), 1)

        draw_items: list[tuple[float, Any]] = []
        box_corners_unit = np.array(
            [
                [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
            ],
            dtype=np.float64,
        )
        box_faces = [
            (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]

        def append_obb_faces(
            obb_center_w: np.ndarray,
            obb_half: np.ndarray,
            mat_w: np.ndarray,
            base_color: tuple[int, int, int],
            *,
            depth_bias: float = 0.0,
        ) -> None:
            corners_w = obb_center_w + (box_corners_unit * obb_half) @ mat_w.T
            pts_uv, dep = project_world(corners_w)
            if np.min(dep) <= 0.02:
                return
            for f in box_faces:
                f_depth = float(np.mean(dep[list(f)])) + depth_bias
                poly = np.int32(pts_uv[list(f)])
                e1 = corners_w[f[1]] - corners_w[f[0]]
                e2 = corners_w[f[2]] - corners_w[f[0]]
                nrm = np.cross(e1, e2)
                nrm_len = np.linalg.norm(nrm)
                shade = 0.85 if nrm_len < 1e-8 else (0.72 + 0.28 * abs(float(nrm[2]) / nrm_len))
                shaded = tuple(int(min(255, c * shade)) for c in base_color)
                draw_items.append((f_depth, ("poly", poly, shaded)))

        for gid in range(self.model.ngeom):
            gtype = int(self.model.geom_type[gid])
            if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            pos = self.data.geom_xpos[gid]
            mat = self.data.geom_xmat[gid].reshape(3, 3)
            size = self.model.geom_size[gid]
            mat_id = int(self.model.geom_matid[gid])
            rgba = self.model.mat_rgba[mat_id] if mat_id >= 0 else self.model.geom_rgba[gid]
            if float(rgba[3]) <= 0.01:
                continue
            color = tuple(int(np.clip(c * 255.0, 0, 255)) for c in rgba[:3])

            rel_center = (pos - cam_pos) @ cam_mat
            center_depth = float(-rel_center[2])
            if center_depth <= 0.03:
                continue

            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                append_obb_faces(pos, size[:3], mat, color, depth_bias=1e6 if gid == self._workspace_plate_gid else 0.0)
            elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(self.model.geom_dataid[gid])
                if 0 <= mid < len(self._mesh_bboxes):
                    mn, mx = self._mesh_bboxes[mid]
                    ctr_w = pos + mat @ (0.5 * (mn + mx))
                    append_obb_faces(ctr_w, 0.5 * (mx - mn), mat, color)
            elif gtype in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                half_len = float(size[1])
                rad = float(size[0])
                p0 = pos - mat[:, 2] * half_len
                p1 = pos + mat[:, 2] * half_len
                pts_uv, dep = project_world(np.stack([p0, p1], axis=0))
                if np.min(dep) <= 0.02:
                    continue
                px_rad = max(2, int(round(fx * rad / max(center_depth, 0.05))))
                draw_items.append((center_depth, ("seg", pts_uv[0], pts_uv[1], px_rad, color)))
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts_uv, _ = project_world(pos[None, :])
                px_rad = max(2, int(round(fx * float(size[0]) / max(center_depth, 0.05))))
                draw_items.append((center_depth, ("circle", pts_uv[0], px_rad, color)))

        draw_items.sort(key=lambda item: item[0], reverse=True)
        for _, cmd in draw_items:
            kind = cmd[0]
            if kind == "poly":
                _, poly, col = cmd
                cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)
                cv2.polylines(img, [poly], True, (30, 35, 42), 1, lineType=cv2.LINE_AA)
            elif kind == "seg":
                _, a, b, rad_px, col = cmd
                pt_a = (int(round(a[0])), int(round(a[1])))
                pt_b = (int(round(b[0])), int(round(b[1])))
                cv2.line(img, pt_a, pt_b, col, max(2, rad_px * 2), lineType=cv2.LINE_AA)
            elif kind == "circle":
                _, c_uv, rad_px, col = cmd
                cv2.circle(img, (int(round(c_uv[0])), int(round(c_uv[1]))), rad_px, col, -1, lineType=cv2.LINE_AA)

        return img

    def render_camera(self, camera_name: str, width: int = 640, height: int = 480) -> np.ndarray:
        with self._lock:
            gl_img = self._try_gl_render(camera_name, width, height)
            if gl_img is not None:
                return gl_img
            return self._software_render(camera_name, width, height)

    def close(self) -> None:
        with self._lock:
            for r in self._renderers.values():
                try:
                    r.close()
                except Exception:
                    pass
            self._renderers.clear()


_GLOBAL_GL_FAILED: bool = False
_SIM_WORLDS_LOCK = threading.Lock()
_SIM_WORLDS: dict[str, MuJoCoBoxCubeWorld] = {}


def get_or_create_sim_world(
    world_id: str = "default",
    *,
    cube_noise_xy: float = 0.015,
    seed: int | None = None,
) -> MuJoCoBoxCubeWorld:
    with _SIM_WORLDS_LOCK:
        w = _SIM_WORLDS.get(world_id)
        if w is None:
            w = MuJoCoBoxCubeWorld(cube_noise_xy=cube_noise_xy, seed=seed)
            _SIM_WORLDS[world_id] = w
        return w


def reset_sim_world(world_id: str = "default") -> None:
    with _SIM_WORLDS_LOCK:
        w = _SIM_WORLDS.pop(world_id, None)
        if w is not None:
            w.close()
