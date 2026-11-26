#!/usr/bin/env python3
"""Vive-tracker teleoperation driving FZI cartesian_motion_controller (/target_frame).

Drop-in replacement for `teleop_ur.py` (MoveIt Servo) that uses the EXACT same
low-level arm controller as `control_ur_tesollo_cartesian.py` during policy
deployment (`ur_tesollo_cartesian.launch.py`):

  - Same Vive frame mapping (`LHB-12898A07` -> `LHR-9F6576C3`, `T_offset` Z+150mm, Y+15°)
  - Same `/teleop_enable` gating from `record.py` / `record_dagger.py`
  - Publishes the commanded `tool0` pose in `base_link` to BOTH:
      * `/target_frame`        (consumed by `cartesian_motion_controller`)
      * `/teleop/target_pose`  (recorded by `record.py` as `arm_action.npy`)
  - When disabled, pins `/target_frame` to the live `tool0` pose so re-enabling
    can never snap back to a stale setpoint.
  - Guards against Vive tracking glitches via workspace bounds and a per-tick
    position jump limit.

Usage:
    ros2 launch il_main ur_tesollo_cartesian.launch.py
    ros2 run il_main teleop_ur_cartesian
"""

import math
import os
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Bool
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
try:
    from ur_dashboard_msgs.msg import SafetyMode
except ImportError:
    SafetyMode = None

TARGET_TOPIC = os.environ.get("TARGET_TOPIC", "/target_frame")
ARM_ACTION_TOPIC = os.environ.get("ARM_ACTION_TOPIC", "/teleop/target_pose")
ROBOT_BASE_FRAME = os.environ.get("ROBOT_BASE_LINK", "base_link")
ROBOT_TIP_FRAME = os.environ.get("ROBOT_TIP_FRAME", "tool0")
ROBOT_PROGRAM_RUNNING_TOPIC = "/io_and_status_controller/robot_program_running"
ROBOT_SAFETY_MODE_TOPIC = "/io_and_status_controller/safety_mode"
SAFE_SAFETY_MODES = (1, 2)  # NORMAL, REDUCED

CONTROL_HZ = 100.0
# Per-tick Vive glitch guard at 100 Hz (0.05 m/tick = 5 m/s; human teleop is <1 m/s).
MAX_TRACKER_JUMP_M = 0.08
MAX_STEP_M = 0.05
# Secondary safety net: auto-disable teleop if live arm diverges far from target
TRACKING_ERROR_ABORT_M = 0.25
TRACKING_ERROR_ABORT_RAD = math.radians(45.0)

# Same workspace envelope as control_ur_tesollo_cartesian.py
WORKSPACE_MARGIN_M = 0.25
WORKSPACE = {
    "x": (-0.523 - WORKSPACE_MARGIN_M, 0.123 + WORKSPACE_MARGIN_M),
    "y": (-1.230 - WORKSPACE_MARGIN_M, -0.535 + WORKSPACE_MARGIN_M),
    "z": (-0.080 - WORKSPACE_MARGIN_M, 0.587 + WORKSPACE_MARGIN_M),
}


class ViveCartesianTeleopNode(Node):
    def __init__(self, hand: str = "normal"):
        super().__init__("vive_cartesian_teleop")

        # --- Vive tracker config (identical to teleop_ur.py) ---
        self.target_frame = os.environ.get("VIVE_BASE_FRAME", "LHB-12898A07")
        self.source_frame = os.environ.get("VIVE_TRACKER_FRAME", "LHR-9F6576C3")
        self.robot_base_frame = ROBOT_BASE_FRAME
        self.robot_tip_frame = ROBOT_TIP_FRAME
        self.scale_pos = float(os.environ.get("TELEOP_SCALE_POS", "1.0"))
        self.deadband = 0.00001

        # Teleop TCP offset: Z +150 mm, Y rotation +15 deg (matches teleop_ur.py)
        self.T_offset = np.eye(4)
        self.T_offset[:3, :3] = R.from_euler("y", 15, degrees=True).as_matrix()
        self.T_offset[2, 3] = 0.15

        self.hand = hand
        if self.hand in ("normal", "reverse"):
            self.R_fix = np.array([
                [0, 1, 0, 0],   # tool X = +tracker Y
                [0, 0, -1, 0],  # tool Y = -tracker Z
                [-1, 0, 0, 0],  # tool Z = -tracker X
                [0, 0, 0, 1],
            ], dtype=np.float64)
        else:
            raise ValueError(f"Invalid hand mode: {self.hand!r}")
        self.R_fix_inv = np.linalg.inv(self.R_fix)

        # --- State ---
        self.robot_enabled = False
        self.robot_program_running = True
        self.safety_ok = True
        self.T_tracker_ref = None
        self.T_robot_ref = None
        self.last_valid_pos = None
        self.last_valid_rot = None
        self.last_cmd_pos = None
        self.last_cmd_quat = None

        # --- TF ---
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)

        # --- Publishers ---
        # Primary arm setpoint -> FZI cartesian_motion_controller (same topic as deploy)
        self.pub_target = self.create_publisher(PoseStamped, TARGET_TOPIC, 10)
        # Recorded arm action -> record.py / record_dagger.py
        self.pub_cmd_pose = self.create_publisher(PoseStamped, ARM_ACTION_TOPIC, 10)

        # Debug topics (parity with teleop_ur.py)
        self.pub_dbg_raw = self.create_publisher(PoseStamped, "/debug/raw_tracker_delta", 10)
        self.pub_dbg_mapped = self.create_publisher(PoseStamped, "/debug/mapped_robot_delta", 10)
        self.pub_dbg_moved = self.create_publisher(PoseStamped, "/debug/mapped_robot_delta_moved", 10)
        self.pub_dbg_ref = self.create_publisher(PoseStamped, "/debug/robot_ref", 10)
        self.pub_dbg_noise = self.create_publisher(PointStamped, "/debug/noise_magnitude", 10)

        # --- Enable gate & UR safety interlock ---
        self.sub_enable = self.create_subscription(Bool, "/teleop_enable", self.enable_cb, 10)
        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.sub_program_running = self.create_subscription(
            Bool, ROBOT_PROGRAM_RUNNING_TOPIC, self._program_running_cb, latched_qos
        )
        if SafetyMode is not None:
            self.sub_safety_mode = self.create_subscription(
                SafetyMode, ROBOT_SAFETY_MODE_TOPIC, self._safety_mode_cb, latched_qos
            )

        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.control_loop)

        self.get_logger().info(
            "\n" + "=" * 54 + "\n"
            " CARTESIAN TELEOP (FZI cartesian_motion_controller)\n"
            f" Arm target -> {TARGET_TOPIC} ({self.robot_tip_frame} in {self.robot_base_frame})\n"
            f" Recorded   -> {ARM_ACTION_TOPIC}\n"
            " TCP Offset : Z+150mm, Y+15° | Rate: 100 Hz\n"
            " Waiting for /teleop_enable = True...\n"
            + "=" * 54
        )

    def get_matrix(self, target: str, source: str):
        try:
            t = self.tf_buffer.lookup_transform(
                target, source, Time(), timeout=Duration(seconds=0)
            )
            pos = np.array([
                t.transform.translation.x,
                t.transform.translation.y,
                t.transform.translation.z,
            ], dtype=np.float64)
            quat = np.array([
                t.transform.rotation.x,
                t.transform.rotation.y,
                t.transform.rotation.z,
                t.transform.rotation.w,
            ], dtype=np.float64)
            rot = R.from_quat(quat)
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = pos
            T[:3, :3] = rot.as_matrix()
            return T, pos, rot
        except TransformException:
            return None, None, None

    def _is_robot_runnable(self) -> bool:
        return self.robot_program_running and self.safety_ok

    def _program_running_cb(self, msg: Bool):
        was_running = self.robot_program_running
        self.robot_program_running = bool(msg.data)
        if not self.robot_program_running:
            if self.robot_enabled:
                self.robot_enabled = False
                self.pin_current_pose()
                self.get_logger().warn(
                    "[STOP] UR External Control stopped (E-stop / pause) - teleop disabled."
                )
            elif was_running:
                self.pin_current_pose()
        elif not was_running:
            self.get_logger().info(
                "[INFO] UR External Control resumed (teleop stays disabled until re-enabled)."
            )

    def _safety_mode_cb(self, msg):
        was_ok = self.safety_ok
        self.safety_ok = int(msg.mode) in SAFE_SAFETY_MODES
        if not self.safety_ok:
            if self.robot_enabled:
                self.robot_enabled = False
                self.pin_current_pose()
                self.get_logger().warn(
                    f"[STOP] UR safety stop (mode={msg.mode}) - teleop disabled."
                )
            elif was_ok:
                self.pin_current_pose()
        elif not was_ok:
            self.get_logger().info(f"[INFO] UR safety mode restored (mode={msg.mode}).")

    def enable_cb(self, msg: Bool):
        if msg.data and not self.robot_enabled:
            if not self._is_robot_runnable():
                self.get_logger().warn(
                    "[WARNING] Ignoring /teleop_enable=True: UR program stopped or safety stop active."
                )
                return
            T_t, pos_t, rot_t = self.get_matrix(self.target_frame, self.source_frame)
            T_r, pos_r, rot_r = self.get_matrix(self.robot_base_frame, self.robot_tip_frame)
            if T_t is not None and T_r is not None:
                self.T_tracker_ref = T_t @ self.T_offset
                self.T_robot_ref = T_r
                self.last_valid_pos = pos_t.copy()
                self.last_valid_rot = rot_t
                self.last_cmd_pos = pos_r.copy()
                self.last_cmd_quat = rot_r.as_quat()
                self.robot_enabled = True
                self.get_logger().info(
                    f"[GO] Cartesian teleop synced at tool0={np.round(pos_r, 3).tolist()}"
                )
            else:
                self.get_logger().warn("[WARNING] Could not sync frames! TF missing.")
        elif not msg.data and self.robot_enabled:
            self.robot_enabled = False
            self.pin_current_pose()
            self.get_logger().info("[STOP] Cartesian teleop disabled (holding live pose).")

    def _build_pose_msg(self, pos: np.ndarray, quat: np.ndarray, frame_id: str) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(pos[0])
        msg.pose.position.y = float(pos[1])
        msg.pose.position.z = float(pos[2])
        msg.pose.orientation.x = float(quat[0])
        msg.pose.orientation.y = float(quat[1])
        msg.pose.orientation.z = float(quat[2])
        msg.pose.orientation.w = float(quat[3])
        return msg

    def _publish_T(self, publisher, T: np.ndarray, frame_id: str):
        quat = R.from_matrix(T[:3, :3]).as_quat()
        publisher.publish(self._build_pose_msg(T[:3, 3], quat, frame_id))

    def pin_current_pose(self):
        """Pin /target_frame to live tool0 while idle so controller never snaps."""
        T_curr, pos_r, rot_r = self.get_matrix(self.robot_base_frame, self.robot_tip_frame)
        if T_curr is not None:
            quat = rot_r.as_quat()
            self.pub_target.publish(self._build_pose_msg(pos_r, quat, self.robot_base_frame))
            self.last_cmd_pos = pos_r.copy()
            self.last_cmd_quat = quat.copy()

    def _clamp_workspace(self, pos: np.ndarray) -> np.ndarray:
        clamped = pos.copy()
        clamped[0] = float(np.clip(clamped[0], WORKSPACE["x"][0], WORKSPACE["x"][1]))
        clamped[1] = float(np.clip(clamped[1], WORKSPACE["y"][0], WORKSPACE["y"][1]))
        clamped[2] = float(np.clip(clamped[2], WORKSPACE["z"][0], WORKSPACE["z"][1]))
        return clamped

    def control_loop(self):
        if not self._is_robot_runnable():
            if self.robot_enabled:
                self.robot_enabled = False
                self.get_logger().warn("[STOP] UR not runnable - teleop disabled.")
            self.pin_current_pose()
            return

        if not self.robot_enabled:
            self.pin_current_pose()
            return

        # Secondary safety net: auto-disable if live arm diverges far from target
        if self.last_cmd_pos is not None and self.last_cmd_quat is not None:
            T_live, pos_live, rot_live = self.get_matrix(self.robot_base_frame, self.robot_tip_frame)
            if T_live is not None:
                err_m = float(np.linalg.norm(self.last_cmd_pos - pos_live))
                q_live = rot_live.as_quat()
                dot = min(1.0, max(0.0, abs(float(np.dot(self.last_cmd_quat, q_live)))))
                err_rad = 2.0 * math.acos(dot)
                if err_m > TRACKING_ERROR_ABORT_M or err_rad > TRACKING_ERROR_ABORT_RAD:
                    self.robot_enabled = False
                    self.pin_current_pose()
                    self.get_logger().warn(
                        f"[STOP] Tracking divergence ({err_m * 1000:.0f} mm, "
                        f"{math.degrees(err_rad):.1f} deg) - teleop disabled & holding live pose."
                    )
                    return

        T_tracker_curr, curr_pos, curr_rot = self.get_matrix(self.target_frame, self.source_frame)
        if T_tracker_curr is None:
            return

        step_tracker = float(np.linalg.norm(curr_pos - self.last_valid_pos))
        rot_mag = float((curr_rot * self.last_valid_rot.inv()).magnitude())

        noise_msg = PointStamped()
        noise_msg.header.stamp = self.get_clock().now().to_msg()
        noise_msg.header.frame_id = self.target_frame
        noise_msg.point.x = step_tracker
        noise_msg.point.y = rot_mag
        self.pub_dbg_noise.publish(noise_msg)

        # Reject sudden Vive optical tracking glitches (>8 cm in 10 ms)
        if step_tracker > MAX_TRACKER_JUMP_M:
            self.get_logger().warn(
                f"Rejected Vive jump of {step_tracker * 1000:.1f} mm in one tick.",
                throttle_duration_sec=1.0,
            )
            return

        if step_tracker < self.deadband and rot_mag < 0.0005:
            # Keep streaming the held target at 100 Hz so recorder and controller stay live
            if self.last_cmd_pos is not None and self.last_cmd_quat is not None:
                msg = self._build_pose_msg(self.last_cmd_pos, self.last_cmd_quat, self.robot_base_frame)
                self.pub_cmd_pose.publish(msg)
                self.pub_target.publish(msg)
            return

        self.last_valid_pos = curr_pos.copy()
        self.last_valid_rot = curr_rot

        T_tracker_curr_offset = T_tracker_curr @ self.T_offset
        T_tracker_ref_inv = np.linalg.inv(self.T_tracker_ref)
        T_delta_raw = T_tracker_ref_inv @ T_tracker_curr_offset
        self._publish_T(self.pub_dbg_raw, T_delta_raw, self.target_frame)

        T_delta_raw[:3, 3] *= self.scale_pos

        T_delta_ros = self.R_fix @ T_delta_raw @ self.R_fix_inv
        self._publish_T(self.pub_dbg_mapped, T_delta_ros, self.robot_base_frame)

        T_target = self.T_robot_ref @ T_delta_ros
        self._publish_T(self.pub_dbg_ref, self.T_robot_ref, self.robot_base_frame)
        self._publish_T(self.pub_dbg_moved, T_target, self.robot_base_frame)

        pos = self._clamp_workspace(T_target[:3, 3])
        quat = R.from_matrix(T_target[:3, :3]).as_quat()

        # Per-tick step clamp + quaternion hemisphere continuity
        if self.last_cmd_pos is not None:
            delta = pos - self.last_cmd_pos
            d = float(np.linalg.norm(delta))
            if d > MAX_STEP_M:
                pos = self.last_cmd_pos + delta * (MAX_STEP_M / d)
        if self.last_cmd_quat is not None and float(np.dot(quat, self.last_cmd_quat)) < 0.0:
            quat = -quat
        quat = quat / max(1e-9, float(np.linalg.norm(quat)))

        self.last_cmd_pos = pos.copy()
        self.last_cmd_quat = quat.copy()

        msg = self._build_pose_msg(pos, quat, self.robot_base_frame)
        # Same pose goes to BOTH /teleop/target_pose (recorder) and /target_frame (controller)
        self.pub_cmd_pose.publish(msg)
        self.pub_target.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ViveCartesianTeleopNode(hand="normal")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.pin_current_pose()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
