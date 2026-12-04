#!/usr/bin/env python3
"""
DRTC-style Action Executor for Cartesian impedance control.

Adapted from the Interlatent DRTC architecture:
  - Receives overlapping action chunks from the policy inference node
  - Buffers them in an LWW (Last-Write-Wins) action schedule
  - Pops exactly ONE action per control tick at a fixed rate (30 Hz)
  - Applies 2nd-order Butterworth low-pass smoothing (chunk-boundary jitter)
  - Validates workspace bounds + quaternion sanity
  - Publishes smoothed PoseStamped to the C++ impedance controller

Architecture:
  [Policy Node] --/predicted_action_chunk--> [ActionSchedule]
                                                    |
                                              pop_next() @ 30 Hz
                                                    |
                                              [ButterworthLowPass]
                                                    |
                                              [workspace validate]
                                                    |
                                              /target_frame (PoseStamped)
                                                    |
                                         /action_buffer_status --> [Policy Node]
                                              (demand-driven trigger)

Key properties vs. the old design:
  - Every action in a chunk is executed exactly once (no discarding)
  - Fixed-rate control regardless of inference speed
  - Smooth chunk boundaries via low-pass filter
  - Buffer depth feedback enables demand-driven inference
"""
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
try:
    from control_msgs.msg import DynamicJointState
except ImportError:
    DynamicJointState = None
try:
    from ur_dashboard_msgs.msg import SafetyMode
except ImportError:
    SafetyMode = None

# ---------------------------------------------------------------------------
# Workspace bounds
# ---------------------------------------------------------------------------
# Measured from the training set rather than taken from camera_info.workspace,
# which is stale for this task: it allows no negative z, while the
# demonstrations reach z = -0.080 (the foil sits below the frame origin), so
# every grasp would be rejected as out of bounds.
#
# Observed over all 51719 frames of foil_lifting_wrist_tesollo.zarr:
#     x  -0.523 .. +0.123
#     y  -1.230 .. -0.535
#     z  -0.080 .. +0.587
#
# Each axis is padded by a deliberately generous 0.25 m. This is a last-resort
# guard against a diverged prediction, NOT a cage: clamping near the
# demonstrated range would fight the policy at the edges of its own training
# distribution. The per-tick delta clamp below is what limits normal motion.
WORKSPACE_MARGIN_M = 0.25
WORKSPACE = {
    "x": (-0.523 - WORKSPACE_MARGIN_M, 0.123 + WORKSPACE_MARGIN_M),
    "y": (-1.20, -0.535 + WORKSPACE_MARGIN_M),
    "z": (-0.080 - WORKSPACE_MARGIN_M, 0.587 + WORKSPACE_MARGIN_M),
}
# Radial reach guard from UR10e shoulder (0, 0, 0.1807 m):
# - Deep inside the box ('unten', z < 0.0) legitimate grasps reach r ~ 1.25-1.27 m,
#   so allow up to 1.285 m (still below UR10e 1.300 m full-extension singularity).
# - High above the box (z > 0.25 m, near cell wall / r14 incident at r=1.298 m),
#   enforce a tighter 1.24 m / y >= -1.14 m guard.
UR10E_SHOULDER_Z_M = 0.1807
MAX_REACH_RADIUS_M = 1.285
HIGH_Z_THRESHOLD_M = 0.25
HIGH_Z_MAX_REACH_M = 1.24
HIGH_Z_MIN_Y_M = -1.14

# Reuse the DRTC machinery from the Inspire executor: the LWW schedule and the
# Butterworth filter are interface-agnostic, and forking them would mean two
# copies of the "execute every step exactly once" contract.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from control_ur_inspire_cartesian import ActionSchedule, ButterworthLowPass
try:
    from rollout_positions import get_start_pose, POSITIONEN, START_POSITIONS
except ImportError:
    from il_main.rollout_positions import get_start_pose, POSITIONEN, START_POSITIONS

# ---------------------------------------------------------------------------
# Action layout
# ---------------------------------------------------------------------------
# The wire format is fixed: 7 pose + one value per hand joint, in the order of
# HAND_JOINT_NAMES below. It does NOT depend on how many DoF the policy was
# trained on - deploy.py scatters a reduced prediction (e.g. the 8 pinch DoF)
# into the full vector before publishing and fills the rest with their hold
# pose. Swapping in a full-hand checkpoint is therefore a change in deploy.py
# alone; this node needs no mode flag and no knowledge of which subset was
# trained.
POSE_DIM = 7                      # xyz + quat xyzw, tool0 in base_link

# Finger-major hand joint order, identical to record_utils/record.py's
# HAND_JOINT_NAMES and to dg5f_right_controller.yaml's `joints:` list, so the
# n-th hand value in a chunk belongs to the n-th name here.
HAND_JOINT_NAMES = [f"rj_dg_{finger}_{joint}"
                    for finger in range(1, 6)
                    for joint in range(1, 5)]

HAND_DIM = len(HAND_JOINT_NAMES)   # 20
ACTION_DIM = POSE_DIM + HAND_DIM   # 27

# ---------------------------------------------------------------------------
# Topics and rates
# ---------------------------------------------------------------------------
ROBOT_BASE_LINK = os.environ.get("ROBOT_BASE_LINK", "base_link")
ROBOT_TIP_LINK = os.environ.get("ROBOT_TIP_LINK", "tool0")
TARGET_TOPIC = "/target_frame"
# The DG-5F stack lives in its own namespace: dg5f_right_driver.launch.py puts
# the controller_manager at /dg5f_right/controller_manager, so the trajectory
# topic is /dg5f_right/dg5f_right_controller/joint_trajectory.
#
# Publishing to /dg5f_right_controller/joint_trajectory (no namespace) does NOT
# fail: it creates a second, brand-new topic with no subscriber. The commands
# then look perfect in the log, the buffer never starves, and the hand never
# moves. Keep HAND_NS in sync with record_utils/record.py and deploy.py.
HAND_NS = os.environ.get("HAND_NS", "dg5f_right")
HAND_CONTROLLER = os.environ.get("HAND_CONTROLLER", "dg5f_right_controller")
HAND_TRAJECTORY_TOPIC = f"/{HAND_NS}/{HAND_CONTROLLER}/joint_trajectory"

# Must match the policy's fps and the dataset's 20 Hz resampling: the actions
# are next_state at 20 Hz, so executing them at any other rate rescales every
# commanded velocity.
CONTROL_HZ = 20.0
BUFFER_MAXLEN = 200
WATCHDOG_TIMEOUT_S = 3.0

SMOOTHER_CUTOFF_HZ = 8.0
MAX_POSITION_STEP = 0.1      # metres per tick
MAX_ROTATION_STEP = 0.15     # quaternion chord distance per tick

# --- Hand anti-jitter, in DEGREES ---
# The Inspire executor's 0.015 / 0.08 were normalised 0-1 gripper units. Reused
# verbatim on a degree-valued signal they would be a 0.015 deg deadband, i.e.
# no deadband at all, and a 0.08 deg/tick clamp, i.e. a hand frozen at
# 1.6 deg/s. These are the degree-domain equivalents.
HAND_SMOOTHER_CUTOFF_HZ = 3.0
HAND_DEADBAND_DEG = 0.3      # recorded hand states are quantised to ~0.1 deg
HAND_MAX_STEP_DEG = 3.0      # 60 deg/s at 20 Hz (reduced from 6.0 for softer pinch)
# Per-joint upper angle caps (deg) to prevent recorded-action teleop overshoot
# (e.g. rj_dg_2_2 commanding ~88 deg against thumb contact at ~60 deg).
HAND_JOINT_MAX_DEG = {
    "rj_dg_2_2": 64.0,
    "rj_dg_2_3": 62.0,
}
# Temporary pinch-release override (deg) triggered via UI "Release" button:
# opens ONLY index finger + thumb tip while keeping thumb base in opposition
# (not flat 0 deg), so the foil drops cleanly mid-lift for Retry testing.
PINCH_RELEASE_DEFAULT_S = 1.2
PINCH_RELEASE_OVERRIDE_DEG = {
    "rj_dg_1_3": 8.0,
    "rj_dg_1_4": 8.0,
    "rj_dg_2_2": 5.0,
    "rj_dg_2_3": 5.0,
    "rj_dg_2_4": 5.0,
}
PINCH_RELEASE_IDLE_THUMB_DEG = {
    "rj_dg_1_1": 35.0,
    "rj_dg_1_2": -45.0,
}

# Time given to the controller to reach each commanded point. One control
# period is the natural choice: the next action arrives exactly then.
HAND_POINT_DURATION_S = 1.0 / CONTROL_HZ
# Smooth initial ramp (0.5 s) so tick #0 moves gently from open (0 deg) to
# the first predicted hand pose without snapping at ~1000 deg/s.
HAND_INIT_DURATION_S = 0.5
# Time budget when opening all hand joints to 0.0 rad on rollout_gate approach
# (matches the README test-trajectory duration).
HAND_OPEN_DURATION_S = 2.5

# --- Arm approach ramp ---
# The arm has the same problem the hand solves with HAND_INIT_DURATION_S, but
# had no equivalent: measured over rollouts 029/033/034, the first commanded
# pose sits 523-586 mm from wherever the arm was parked, almost all of it in
# y. MAX_POSITION_STEP is no defence - 0.1 m per tick at 20 Hz permits 2 m/s,
# so a half-metre gap is closed in five ticks. The cartesian controller sees
# half a metre of "tracking error" and leans on it with full gain, which is
# the opening lunge: 439 mm/s and 13336 mm/s^2 in r034.
#
# This is not a tuning problem. It is a 0.5 m approach move disguised as a
# control error, and it survived every pd_gains/iterations change precisely
# because gain only sets how hard the lunge is, not whether it happens.
#
# So: slew-rate limit the TARGET for the first APPROACH_DISTANCE_M, giving
# the controller a reachable setpoint instead of a distant one. The arm
# tracks the ramp rather than chasing a step.
# 0.15 m/s, up from 0.08. At 0.08 a 665 mm gap (r035) took 8.3 s, during
# which the hand kept receiving its commands at full rate - the arm was still
# approaching while the policy had moved on. 0.15 halves that to ~4.4 s and
# is still 3x below the 439 mm/s lunge this replaced; measured acceleration
# during the r035 ramp was ~2000 mm/s^2 against 13336 unramped, so there is
# ample headroom.
APPROACH_SPEED_MPS = 0.15
APPROACH_ROT_RAD_S = 0.4       # rad/s on the quaternion geodesic
APPROACH_DONE_M = 0.015        # within 15 mm of target -> ramp/settle is over
APPROACH_DONE_RAD = math.radians(3.0)  # within 3 deg of target orientation
APPROACH_SETTLE_TIMEOUT_S = 10.0       # max seconds to wait for real TF settling

# Safety interlock: UR driver status topics + live tracking-error abort guard.
ROBOT_PROGRAM_RUNNING_TOPIC = "/io_and_status_controller/robot_program_running"
ROBOT_SAFETY_MODE_TOPIC = "/io_and_status_controller/safety_mode"
# SafetyMode.NORMAL (1) and SafetyMode.REDUCED (2) are the only runnable modes.
SAFE_SAFETY_MODES = (1, 2)
# Secondary guard if io_and_status_controller is absent: abort active control
# when live TF diverges far from the commanded pose (e.g. manual move / stall).
TRACKING_ERROR_ABORT_M = 0.25
TRACKING_ERROR_ABORT_RAD = math.radians(45.0)

HAND_DYNAMIC_STATES_TOPIC = f"/{HAND_NS}/dynamic_joint_states"
HAND_STATE_STALE_TIMEOUT_S = 2.0
# Defense-in-depth frozen-hand catch (works even without delto_hardware
# restart or if firmware freezes without setting error_code):
# Backtested across all 137 rollouts -> 0 false positives (max streak 0.90 s).
HAND_FREEZE_GRACE_S = 0.8
HAND_FREEZE_ERR_THUMB_DEG = 20.0
HAND_FREEZE_MOVE_EPS_DEG = 0.8
HAND_FREEZE_DURATION_S = 1.2


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angular difference in radians between two xyzw quaternions."""
    n1 = float(np.linalg.norm(q1))
    n2 = float(np.linalg.norm(q2))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    dot = abs(float(np.dot(q1 / n1, q2 / n2)))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot)


def check_hand_freeze_step(
    now: float,
    activated_t: float,
    cmd_hand_deg: np.ndarray,
    actual_hand_deg: np.ndarray,
    freeze_since: Optional[float],
    freeze_ref_deg: Optional[np.ndarray],
    grace_s: float = HAND_FREEZE_GRACE_S,
    err_thumb_deg: float = HAND_FREEZE_ERR_THUMB_DEG,
    move_eps_deg: float = HAND_FREEZE_MOVE_EPS_DEG,
    duration_s: float = HAND_FREEZE_DURATION_S,
) -> tuple[bool, Optional[float], Optional[np.ndarray], float]:
    """Return (triggered, new_freeze_since, new_freeze_ref_deg, err_thumb)."""
    if activated_t <= 0.0 or (now - activated_t) < grace_s:
        return False, None, None, 0.0
    err_thumb = float(max(
        abs(float(cmd_hand_deg[0]) - float(actual_hand_deg[0])),
        abs(float(cmd_hand_deg[1]) - float(actual_hand_deg[1])),
    ))
    if err_thumb <= err_thumb_deg:
        return False, None, None, err_thumb
    act8 = np.asarray(actual_hand_deg[:8], dtype=np.float64)
    if freeze_since is None or freeze_ref_deg is None:
        return False, now, act8.copy(), err_thumb
    moved = float(np.max(np.abs(act8 - freeze_ref_deg)))
    if moved >= move_eps_deg:
        return False, now, act8.copy(), err_thumb
    if (now - freeze_since) >= duration_s:
        return True, freeze_since, freeze_ref_deg, err_thumb
    return False, freeze_since, freeze_ref_deg, err_thumb


class TesolloCartesianExecutor(Node):
    def __init__(self):
        super().__init__("tesollo_cartesian_executor")

        self.policy_active = False
        self._hand_initialised = False

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.schedule = ActionSchedule(maxlen=BUFFER_MAXLEN)

        self.pose_smoother = ButterworthLowPass(
            cutoff_hz=SMOOTHER_CUTOFF_HZ, sample_hz=CONTROL_HZ)
        self.hand_smoother = ButterworthLowPass(
            cutoff_hz=HAND_SMOOTHER_CUTOFF_HZ, sample_hz=CONTROL_HZ)

        self._last_pose: Optional[np.ndarray] = None
        # Default ON, not OFF: the ramp is only disarmed by reaching the start
        # pose. If it defaulted to False, any path that bypasses
        # _policy_gate_cb - node restarted while the policy is already
        # running, gate message missed - would publish the first target
        # unramped, which is the 0.5 m lunge this exists to prevent.
        self._approaching = True
        self._last_hand_deg: Optional[np.ndarray] = None

        # --- Publishers ---
        self.target_pub = self.create_publisher(PoseStamped, TARGET_TOPIC, 10)
        self.hand_pub = self.create_publisher(
            JointTrajectory, HAND_TRAJECTORY_TOPIC, 10)
        self.buffer_status_pub = self.create_publisher(
            Float64MultiArray, "/action_buffer_status", 10)
        self.rollout_status_pub = self.create_publisher(
            String, "/rollout_gate_status", 10)

        # --- Rollout Start Position Approaching ---
        self._approaching_start_pos = False
        self._rollout_auto_activate = True
        self._start_target_pose: Optional[np.ndarray] = None
        self._current_pos_name: Optional[str] = None
        self._current_pos_height: str = "mitte"
        self._hand_open_deadline: float = 0.0
        self._approach_settle_start: float = 0.0
        self._pinch_release_until: float = 0.0

        # --- UR Safety / Program-Running Interlock ---
        # Defaults to True so setups without io_and_status_controller still work.
        self._robot_program_running: bool = True
        self._safety_ok: bool = True

        # --- Tesollo Hand Fault / Freeze Monitor ---
        self._hand_error_code: int = 0
        self._hand_connected: bool = True
        self._hand_dyn_seen: bool = False
        self._hand_dyn_last_t: float = 0.0
        self._hand_fault_latched: Optional[str] = None
        self._live_hand_deg: Optional[np.ndarray] = None
        self._live_hand_t: float = 0.0
        self._hand_name_to_idx = {n: i for i, n in enumerate(HAND_JOINT_NAMES)}
        self._policy_activated_t: float = 0.0
        self._hand_freeze_since: Optional[float] = None
        self._hand_freeze_ref_deg: Optional[np.ndarray] = None

        # --- Subscribers ---
        self.create_subscription(
            Float64MultiArray, "/predicted_action_chunk",
            self._chunk_callback, 10)
        self.create_subscription(
            Bool, "/policy_gate", self._policy_gate_cb, 10)
        self.create_subscription(
            Bool, "/policy_done", self._policy_done_cb, 10)
        self.create_subscription(
            String, "/rollout_gate_cmd", self._rollout_gate_cmd_cb, 10)

        joint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(
            JointState, "/joint_states", self._joint_state_cb, joint_qos)
        if DynamicJointState is not None:
            dyn_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.create_subscription(
                DynamicJointState, HAND_DYNAMIC_STATES_TOPIC,
                self._hand_dynamic_state_cb, dyn_qos)

        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Bool, ROBOT_PROGRAM_RUNNING_TOPIC,
            self._robot_program_running_cb, latched_qos)
        if SafetyMode is not None:
            self.create_subscription(
                SafetyMode, ROBOT_SAFETY_MODE_TOPIC,
                self._safety_mode_cb, latched_qos)

        self._exec_timer = self.create_timer(
            1.0 / CONTROL_HZ, self._execute_step)
        self._status_timer = self.create_timer(
            1.0 / CONTROL_HZ, self._publish_buffer_status)
        self._telemetry_timer = self.create_timer(5.0, self._log_telemetry)

        self._last_chunk_wall = 0.0
        self._steps_executed = 0
        self._steps_starved = 0

        self.get_logger().info(
            f"Tesollo DRTC executor up. action_dim={ACTION_DIM} "
            f"(pose {POSE_DIM} + hand {HAND_DIM}) | {CONTROL_HZ} Hz | "
            f"arm -> {TARGET_TOPIC} ({ROBOT_TIP_LINK}) | "
            f"hand -> {HAND_TRAJECTORY_TOPIC}")

    # ------------------------------------------------------------------
    # Hand command construction
    # ------------------------------------------------------------------

    def _publish_hand_pose(self, hand_deg: np.ndarray, duration_s: float):
        """Send a single-point JointTrajectory for all hand joints.

        All joints are re-stated on every tick rather than left unspecified.
        allow_partial_joints_goal is true on this controller, so a partial goal
        would be accepted and the omitted joints would keep whatever the
        previous trajectory left them at - which drifts under an effort-based
        PID with no position hold.

        Degrees -> radians happens HERE, once. The dataset is in degrees
        because record_utils/record.py converts the driver's radians on the way
        in (HAND_JOINTS_IN_DEGREES=1), so the policy's outputs are degrees too,
        while ros2_control expects radians. Skipping this conversion is a
        silent factor-57 error: the command stays well-formed and the hand just
        slams into its limits.
        """
        full_deg = np.asarray(hand_deg, dtype=np.float64).ravel()

        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = list(HAND_JOINT_NAMES)

        point = JointTrajectoryPoint()
        point.positions = [math.radians(v) for v in full_deg]
        # allow_nonzero_velocity_at_trajectory_end is false on this controller,
        # so the endpoint velocity must be zero or the goal is rejected.
        point.velocities = [0.0] * len(HAND_JOINT_NAMES)
        sec = int(duration_s)
        point.time_from_start = DurationMsg(
            sec=sec, nanosec=int((duration_s - sec) * 1e9))
        msg.points = [point]

        self.hand_pub.publish(msg)

    # ------------------------------------------------------------------
    # UR safety / program-running interlock
    # ------------------------------------------------------------------

    def _is_robot_runnable(self) -> bool:
        return self._robot_program_running and self._safety_ok

    def _robot_program_running_cb(self, msg: Bool):
        was_running = self._robot_program_running
        self._robot_program_running = bool(msg.data)
        if not self._robot_program_running:
            if self.policy_active or self._approaching_start_pos:
                self._deactivate(
                    "Robot program stopped (E-stop / pause) - policy deactivated.")
            elif was_running:
                self.get_logger().warn(
                    "UR External Control stopped; holding live pose until resumed.")
                current = self._read_current_pose(timeout_s=0.0)
                if current is not None:
                    self._publish_target_pose(current)
        elif not was_running:
            self.get_logger().info(
                "UR External Control resumed (policy remains INACTIVE until explicitly started).")

    def _safety_mode_cb(self, msg):
        was_ok = self._safety_ok
        self._safety_ok = int(msg.mode) in SAFE_SAFETY_MODES
        if not self._safety_ok:
            if self.policy_active or self._approaching_start_pos:
                self._deactivate(
                    f"UR safety stop (mode={msg.mode}) - policy deactivated.")
            elif was_ok:
                self.get_logger().warn(
                    f"UR safety mode={msg.mode}; blocking activation until NORMAL.")
                current = self._read_current_pose(timeout_s=0.0)
                if current is not None:
                    self._publish_target_pose(current)
        elif not was_ok:
            self.get_logger().info(
                f"UR safety mode restored (mode={msg.mode}).")

    # ------------------------------------------------------------------
    # Tesollo hand fault / freeze monitor
    # ------------------------------------------------------------------

    def _joint_state_cb(self, msg: JointState):
        updated = False
        for name, pos in zip(msg.name, msg.position):
            idx = self._hand_name_to_idx.get(name)
            if idx is not None:
                pos_f = float(pos)
                if math.isfinite(pos_f):
                    if self._live_hand_deg is None:
                        self._live_hand_deg = np.zeros(HAND_DIM, dtype=np.float64)
                    self._live_hand_deg[idx] = math.degrees(pos_f)
                    updated = True
        if updated:
            self._live_hand_t = time.monotonic()

    def _hand_dynamic_state_cb(self, msg):
        now = time.monotonic()
        self._hand_dyn_seen = True
        self._hand_dyn_last_t = now
        hand_updated = False
        for name, iv in zip(msg.joint_names, msg.interface_values):
            if name == "system":
                if "error_code" in iv.interface_names:
                    idx = iv.interface_names.index("error_code")
                    if idx < len(iv.values):
                        val = float(iv.values[idx])
                        if math.isfinite(val):
                            self._hand_error_code = int(round(val))
                if "connection_status" in iv.interface_names:
                    idx = iv.interface_names.index("connection_status")
                    if idx < len(iv.values):
                        val = float(iv.values[idx])
                        if math.isfinite(val):
                            self._hand_connected = (val >= 0.5)
                continue
            jidx = self._hand_name_to_idx.get(name)
            if jidx is not None and "position" in iv.interface_names:
                pidx = iv.interface_names.index("position")
                if pidx < len(iv.values):
                    pos_f = float(iv.values[pidx])
                    if math.isfinite(pos_f):
                        if self._live_hand_deg is None:
                            self._live_hand_deg = np.zeros(HAND_DIM, dtype=np.float64)
                        self._live_hand_deg[jidx] = math.degrees(pos_f)
                        hand_updated = True
        if hand_updated:
            self._live_hand_t = now

        fault = self._hand_fault_reason()
        if fault:
            if self.policy_active or self._approaching_start_pos:
                self._abort_hand_fault(fault)
            elif fault != self._hand_fault_latched:
                self.get_logger().error(f"[HAND FAULT] {fault}")
                self._publish_rollout_status("error", fault)
            self._hand_fault_latched = fault
        elif self._hand_fault_latched is not None:
            self.get_logger().info("[HAND OK] Tesollo hand fault cleared.")
            self._hand_fault_latched = None
            if not self.policy_active and not self._approaching_start_pos:
                self._publish_rollout_status("inactive", "Tesollo Hand OK")

    def _hand_fault_reason(self) -> Optional[str]:
        if self._hand_error_code != 0:
            return (
                f"Tesollo Hand Error {self._hand_error_code} — "
                f"Hand neu starten / power-cyclen!"
            )
        if not self._hand_connected:
            return (
                "Tesollo Hand disconnected (connection_status=0) — "
                "Verbindung prüfen!"
            )
        if (
            self._hand_dyn_seen
            and (time.monotonic() - self._hand_dyn_last_t) > HAND_STATE_STALE_TIMEOUT_S
        ):
            return (
                "Tesollo Hand /dynamic_joint_states Timeout (>2s) — "
                "Hand-Treiber prüfen!"
            )
        return None

    def _abort_hand_fault(self, reason: str):
        self.get_logger().error(f"[HAND FAULT] {reason}")
        self._deactivate(reason, status="error")

    # ------------------------------------------------------------------
    # Gate callbacks
    # ------------------------------------------------------------------

    def _policy_gate_cb(self, msg: Bool):
        if msg.data and not self.policy_active:
            if not self._is_robot_runnable():
                self.get_logger().warn(
                    "Ignoring /policy_gate=True: UR program is stopped or safety stop active.")
                self._publish_rollout_status(
                    "error", "UR program stopped or safety stop active")
                return
            hand_fault = self._hand_fault_reason()
            if hand_fault:
                self.get_logger().error(
                    f"Ignoring /policy_gate=True: {hand_fault}")
                self._publish_rollout_status("error", hand_fault)
                return
            self._approaching_start_pos = False
            self._start_target_pose = None
            self._hand_open_deadline = 0.0
            self._approach_settle_start = 0.0
            self.policy_active = True
            self._policy_activated_t = time.monotonic()
            self._hand_freeze_since = None
            self._hand_freeze_ref_deg = None
            self.pose_smoother.reset()
            self.hand_smoother.reset()
            self._last_hand_deg = None
            self._hand_initialised = False
            self._last_pose = self._read_current_pose()
            # Re-armed on every activation: the arm can be parked anywhere
            # between runs, so a completed approach says nothing about the
            # next one.
            self._approaching = True

            # No hand pre-positioning here: the first action of the chunk
            # already carries every joint's target, so the opening move IS the
            # first executed step. It only needs a longer time_from_start than
            # a mid-rollout step, because the hand may be anywhere at this
            # point - see _execute_step.
            self.get_logger().info("Policy ACTIVE.")
            if self._last_pose is not None:
                self.get_logger().info(
                    f"Seeded arm from TF: "
                    f"{np.round(self._last_pose[:3], 4).tolist()}")
            else:
                self.get_logger().warn(
                    "TF unavailable; first arm action is unclamped.")
            self._publish_rollout_status("active", "Direct policy_gate True")

        elif not msg.data and (self.policy_active or self._approaching_start_pos):
            self._deactivate("Policy INACTIVE - holding last pose.")

    def _policy_done_cb(self, msg: Bool):
        if msg.data and self.policy_active:
            self._deactivate("Policy DONE - task complete.")

    def _rollout_gate_cmd_cb(self, msg: String):
        """Handle rollout gate commands: 'start P1 --height mitte', 'goto P1 --height mitte', 'stop'."""
        text = msg.data.strip()
        self.get_logger().info(f"[RolloutGate] Received command: '{text}'")

        if text.lower() in ("stop", "halt", "pause", "false", "0"):
            self._approaching_start_pos = False
            self._start_target_pose = None
            self._pinch_release_until = 0.0
            self._deactivate("Policy INACTIVE via rollout_gate stop.")
            return

        if text.lower().startswith("release"):
            dur_s = PINCH_RELEASE_DEFAULT_S
            parts_rel = text.replace(":", " ").split()
            if len(parts_rel) >= 2:
                try:
                    dur_s = max(0.3, min(5.0, float(parts_rel[1])))
                except ValueError:
                    pass
            self._trigger_pinch_release(dur_s)
            return

        pos_str = "P1"
        height_str = "mitte"
        auto_activate = True

        if text.startswith("{"):
            try:
                import json
                payload = json.loads(text)
                cmd_name = str(payload.get("cmd", "")).strip().lower()
                if cmd_name in ("stop", "halt"):
                    self._approaching_start_pos = False
                    self._start_target_pose = None
                    self._deactivate("Policy INACTIVE via rollout_gate stop.")
                    return
                if cmd_name == "goto":
                    auto_activate = False
                pos_str = payload.get("position", "P1")
                height_str = payload.get("height", "mitte")
            except Exception as e:
                self.get_logger().error(f"Failed to parse JSON rollout command: {e}")
                self._publish_rollout_status("error", str(e))
                return
        else:
            parts = text.split()
            if parts and parts[0].lower() in ("start", "goto"):
                auto_activate = parts[0].lower() == "start"
                parts = parts[1:]
            if parts:
                pos_str = parts[0]
            if len(parts) >= 3 and parts[1].lower() in ("--height", "-h"):
                height_str = parts[2]
            elif ":" in pos_str:
                pos_str, height_str = pos_str.split(":", 1)

        if not self._is_robot_runnable():
            self.get_logger().warn(
                f"[RolloutGate] Ignoring '{text}': UR program is stopped or safety stop active.")
            self._publish_rollout_status(
                "error", "UR program stopped or safety stop active")
            return

        hand_fault = self._hand_fault_reason()
        if hand_fault:
            self.get_logger().error(
                f"[RolloutGate] Ignoring '{text}': {hand_fault}")
            self._publish_rollout_status("error", hand_fault)
            return

        try:
            target_pose = get_start_pose(pos_str, height=height_str)
        except Exception as e:
            self.get_logger().error(f"[RolloutGate] Error resolving position '{pos_str}': {e}")
            self._publish_rollout_status("error", str(e))
            return

        pos_code = pos_str.upper() if pos_str.upper() in POSITIONEN else pos_str
        pos_lbl = POSITIONEN.get(pos_code, pos_code)
        target_pos_name = f"{pos_code} ({pos_lbl})"

        # workbench_ros_bridge repeats start/goto 3x within ~30 ms against
        # volatile drops; avoid restarting the 2.5s hand trajectory each time.
        if (
            self._approaching_start_pos
            and self._current_pos_name == target_pos_name
            and self._current_pos_height == height_str
            and self._rollout_auto_activate == auto_activate
            and time.monotonic() < self._hand_open_deadline
        ):
            return

        self._start_target_pose = target_pose
        self._current_pos_name = target_pos_name
        self._current_pos_height = height_str
        self._rollout_auto_activate = auto_activate
        self._approaching_start_pos = True
        self._approach_settle_start = 0.0
        self.policy_active = False
        self.schedule.flush()
        self.pose_smoother.reset()
        self.hand_smoother.reset()
        self._last_pose = self._read_current_pose()

        # Open all hand joints to 0.0 rad smoothly while the arm moves to start pose,
        # and wait at least HAND_OPEN_DURATION_S before activating the policy.
        self._publish_hand_pose(np.zeros(HAND_DIM, dtype=np.float64), HAND_OPEN_DURATION_S)
        self._last_hand_deg = np.zeros(HAND_DIM, dtype=np.float64)
        self._hand_initialised = True
        self._hand_open_deadline = time.monotonic() + HAND_OPEN_DURATION_S

        mode_lbl = "start" if auto_activate else "goto"
        self.get_logger().info(
            f"[RolloutGate] Moving arm ({mode_lbl}) to {self._current_pos_name} @ height '{height_str}' "
            f"+ opening hand to 0.0 (target: {np.round(target_pose[:3], 3).tolist()})...")
        self._publish_rollout_status("moving", f"{pos_code}:{height_str}:{mode_lbl}")

    def _trigger_pinch_release(self, duration_s: float):
        """Open only index + thumb tip for `duration_s` without stopping the policy."""
        self._pinch_release_until = time.monotonic() + duration_s
        self.get_logger().info(
            f"[PinchRelease] Opening thumb/index pinch for {duration_s:.2f}s "
            f"(policy_active={self.policy_active}).")
        if not self.policy_active:
            base_deg = (
                self._last_hand_deg.copy()
                if self._last_hand_deg is not None
                else np.zeros(HAND_DIM, dtype=np.float64)
            )
            if self._last_hand_deg is None:
                for jname, val in PINCH_RELEASE_IDLE_THUMB_DEG.items():
                    base_deg[HAND_JOINT_NAMES.index(jname)] = val
            for jname, val in PINCH_RELEASE_OVERRIDE_DEG.items():
                base_deg[HAND_JOINT_NAMES.index(jname)] = val
            self._publish_hand_pose(base_deg, 0.4)
            self._last_hand_deg = base_deg.copy()

    def _publish_rollout_status(self, status: str, detail: str = ""):
        msg = String()
        msg.data = f"{status}|{detail}"
        self.rollout_status_pub.publish(msg)

    def _deactivate(self, reason: str, status: str = "inactive"):
        self._approaching_start_pos = False
        self._start_target_pose = None
        self._hand_open_deadline = 0.0
        self._approach_settle_start = 0.0
        self.policy_active = False
        self._policy_activated_t = 0.0
        self._hand_freeze_since = None
        self._hand_freeze_ref_deg = None
        self.schedule.flush()
        self.pose_smoother.reset()
        self.hand_smoother.reset()
        self._last_pose = None
        self._approaching = True
        self._last_hand_deg = None
        self._hand_initialised = False
        # The hand is deliberately NOT sent anywhere on deactivation: it may be
        # holding the foil, and opening here would drop it.
        # Immediately pin /target_frame to live TF so the cartesian controller
        # does not hold a stale setpoint between ticks.
        current = self._read_current_pose(timeout_s=0.0)
        if current is not None:
            self._publish_target_pose(current)
        if status == "error":
            self.get_logger().error(reason)
            # Emit 'inactive' first so log_rollout cleanly closes any active
            # recording before 'error' latches the red UI alert banner.
            self._publish_rollout_status("inactive", f"ABORTED: {reason}")
            self._publish_rollout_status("error", reason)
        else:
            self.get_logger().info(reason)
            self._publish_rollout_status("inactive", reason)

    # ------------------------------------------------------------------
    # Chunk intake
    # ------------------------------------------------------------------

    def _chunk_callback(self, msg: Float64MultiArray):
        """Wire format: [anchor_step, a0_0 .. a0_26, a1_0 .. ] (ACTION_DIM=27).

        anchor_step >= 0 is an absolute step index assigned by the producer at
        send time; < 0 means "anchor at my cursor".
        """
        if not self.policy_active:
            return

        raw = np.asarray(msg.data, dtype=np.float64)
        if len(raw) < 2:
            return

        anchor_field = raw[0]
        payload = raw[1:]

        if len(payload) % ACTION_DIM != 0:
            # Reject rather than guess. A chunk that still carries the policy's
            # raw 15-dim pinch output, or the old 13-dim Inspire layout, ends
            # up here; reinterpreting it against 27 would feed quaternion
            # components to finger joints. deploy.expand_hand_action() is what
            # turns a reduced prediction into this format.
            self.get_logger().error(
                f"Chunk of {len(payload)} values is not divisible by "
                f"action_dim={ACTION_DIM}. The producer must expand its "
                f"action to {POSE_DIM} pose + {HAND_DIM} hand values "
                f"(see expand_hand_action in deploy.py). Ignoring chunk.",
                throttle_duration_sec=2.0)
            return

        actions = payload.reshape(len(payload) // ACTION_DIM, ACTION_DIM)
        anchor = (int(anchor_field) if anchor_field >= 0
                  else self.schedule.next_action_step())

        timestamp = time.monotonic()
        installed = self.schedule.merge_chunk(
            actions, timestamp, anchor_step=anchor)
        if installed > 0:
            self._last_chunk_wall = timestamp
            self._publish_buffer_status()

    # ------------------------------------------------------------------
    # Fixed-rate execution
    # ------------------------------------------------------------------

    def _execute_step(self):
        # 0. Safety interlock: never command motion while UR program is stopped / unsafe.
        if not self._is_robot_runnable():
            if self.policy_active or self._approaching_start_pos:
                self._deactivate(
                    "Robot program stopped / safety stop active - policy deactivated.")
            else:
                current = self._read_current_pose(timeout_s=0.0)
                if current is not None:
                    self._publish_target_pose(current)
            return

        # 0b. Tesollo hand fault interlock (error_code != 0, disconnect, or driver timeout).
        hand_fault = self._hand_fault_reason()
        if hand_fault:
            if self.policy_active or self._approaching_start_pos:
                self._abort_hand_fault(hand_fault)
                return
            elif hand_fault != self._hand_fault_latched:
                self.get_logger().error(f"[HAND FAULT] {hand_fault}")
                self._publish_rollout_status("error", hand_fault)
                self._hand_fault_latched = hand_fault

        # 1. Approach defined rollout start position (P1..P5)
        if self._approaching_start_pos and self._start_target_pose is not None:
            if self._last_pose is None:
                self._last_pose = self._read_current_pose()
                if self._last_pose is None:
                    return

            cmd_gap = self._start_target_pose[:3] - self._last_pose[:3]
            cmd_dist = float(np.linalg.norm(cmd_gap))
            cmd_rot_err = _quat_angle_rad(
                self._start_target_pose[3:7], self._last_pose[3:7])

            # Phase 1: ramp the commanded setpoint smoothly in both XYZ and rotation.
            if cmd_dist >= APPROACH_DONE_M or cmd_rot_err >= APPROACH_DONE_RAD:
                limited = self._approach_limit(self._start_target_pose)
                if self._validate_cartesian(limited):
                    self._publish_target_pose(limited)
                    self._last_pose = limited.copy()
                    self._publish_rollout_status("moving", f"{cmd_dist:.3f}")
                return

            # Phase 2: commanded ramp reached target; keep publishing the full
            # target pose until the REAL robot pose (TF) settles in BOTH XYZ
            # and orientation (rot gain is ~3-4x slower than trans) AND the
            # hand finishes opening.
            if self._validate_cartesian(self._start_target_pose):
                self._publish_target_pose(self._start_target_pose)
                self._last_pose = self._start_target_pose.copy()

            now = time.monotonic()
            if self._approach_settle_start == 0.0:
                self._approach_settle_start = now

            current = self._read_current_pose()
            if current is not None:
                actual_dist = float(np.linalg.norm(
                    self._start_target_pose[:3] - current[:3]))
                actual_rot_err = _quat_angle_rad(
                    self._start_target_pose[3:7], current[3:7])
            else:
                actual_dist = float("inf")
                actual_rot_err = float("inf")

            pose_settled = (
                actual_dist < APPROACH_DONE_M
                and actual_rot_err < APPROACH_DONE_RAD
            )
            settle_elapsed = now - self._approach_settle_start
            timed_out = settle_elapsed >= APPROACH_SETTLE_TIMEOUT_S
            remaining_hand_s = self._hand_open_deadline - now

            if (not pose_settled and not timed_out) or remaining_hand_s > 0.0:
                if not pose_settled and not timed_out:
                    self.get_logger().info(
                        f"[RolloutGate] Settling at start pose "
                        f"(pos={actual_dist * 1000:.0f} mm, "
                        f"rot={math.degrees(actual_rot_err):.1f} deg)...",
                        throttle_duration_sec=1.0)
                    self._publish_rollout_status(
                        "moving",
                        f"settle:{actual_dist * 1000:.0f}mm/"
                        f"{math.degrees(actual_rot_err):.1f}deg")
                else:
                    self.get_logger().info(
                        f"[RolloutGate] Start pose reached; waiting "
                        f"{remaining_hand_s:.1f}s for hand to finish opening...",
                        throttle_duration_sec=1.0)
                    self._publish_rollout_status(
                        "moving", f"hand:{remaining_hand_s:.1f}s")
                return

            if timed_out and not pose_settled:
                self.get_logger().warn(
                    f"[RolloutGate] Settle timeout ({APPROACH_SETTLE_TIMEOUT_S:.0f}s) "
                    f"with residual {actual_dist * 1000:.0f} mm, "
                    f"{math.degrees(actual_rot_err):.1f} deg; continuing.")

            # Target start position + orientation settled AND hand open duration elapsed!
            self._approaching_start_pos = False
            self._start_target_pose = None
            self._hand_open_deadline = 0.0
            self._approach_settle_start = 0.0
            self._approaching = True
            self._last_pose = current if current is not None else self._read_current_pose()
            if self._rollout_auto_activate:
                self.policy_active = True
                self._policy_activated_t = time.monotonic()
                self._hand_freeze_since = None
                self._hand_freeze_ref_deg = None
                self.get_logger().info(
                    f"[RolloutGate] Reached start position {self._current_pos_name} "
                    f"({actual_dist * 1000:.0f} mm, "
                    f"{math.degrees(actual_rot_err):.1f} deg residual). Policy ACTIVE!")
                self._publish_rollout_status("active", f"{self._current_pos_name}")
            else:
                self.policy_active = False
                self.get_logger().info(
                    f"[RolloutGate] Reached start position {self._current_pos_name} "
                    f"({actual_dist * 1000:.0f} mm, "
                    f"{math.degrees(actual_rot_err):.1f} deg residual). Ready (waiting for gate).")
                self._publish_rollout_status("ready", f"{self._current_pos_name}")
            return

        if not self.policy_active:
            # Keep the cartesian controller's internal target pinned to the
            # live pose, so re-enabling it cannot snap the arm back to a stale
            # setpoint after a manual move.
            current = self._read_current_pose(timeout_s=0.0)
            if current is not None:
                self._publish_target_pose(current)
            return

        # Secondary safety net (even if io_and_status_controller is absent):
        # if the real arm diverges far from the last commanded pose (e.g. E-stop
        # + manual move without status topic), abort immediately and hold live pose.
        if not self._approaching and self._last_pose is not None:
            live = self._read_current_pose(timeout_s=0.0)
            if live is not None:
                err_m = float(np.linalg.norm(self._last_pose[:3] - live[:3]))
                err_rad = _quat_angle_rad(self._last_pose[3:7], live[3:7])
                if err_m > TRACKING_ERROR_ABORT_M or err_rad > TRACKING_ERROR_ABORT_RAD:
                    self._deactivate(
                        f"Tracking divergence ({err_m * 1000:.0f} mm, "
                        f"{math.degrees(err_rad):.1f} deg) - aborting & holding live pose.")
                    return

        action = self.schedule.pop_next()
        if action is None:
            self._steps_starved += 1
            self._check_watchdog()
            return

        self._steps_executed += 1
        self._publish_buffer_status()

        pose_7d = action[:POSE_DIM].copy()
        hand_deg = action[POSE_DIM:ACTION_DIM].copy()

        # No tool-frame correction: the dataset's ee_pose is already tool0.
        smoothed_pose = self.pose_smoother.filter(pose_7d)
        smoothed_hand = self.hand_smoother.filter(hand_deg)
        if time.monotonic() < self._pinch_release_until:
            for jname, val in PINCH_RELEASE_OVERRIDE_DEG.items():
                smoothed_hand[HAND_JOINT_NAMES.index(jname)] = val
            # Allow faster opening (up to 12 deg/tick) during release override
            if self._last_hand_deg is not None:
                for jname in PINCH_RELEASE_OVERRIDE_DEG:
                    idx = HAND_JOINT_NAMES.index(jname)
                    delta = smoothed_hand[idx] - self._last_hand_deg[idx]
                    if abs(delta) > 12.0:
                        smoothed_hand[idx] = self._last_hand_deg[idx] + math.copysign(12.0, delta)
        else:
            smoothed_hand = self._stabilize_hand(smoothed_hand)

        clamped_pose = self._clamp_pose_delta(smoothed_pose)
        if clamped_pose is None:
            return

        if not self._validate_cartesian(clamped_pose):
            self.get_logger().warn(
                f"Arm target out of workspace: "
                f"{clamped_pose[:3].round(3)}. Holding.",
                throttle_duration_sec=1.0)
            return

        self._publish_target_pose(clamped_pose)

        # The very first commanded point is a move from an unknown hand pose to
        # the demonstrated start posture, which can be tens of degrees away. A
        # one-tick deadline would ask for that in 50 ms; the controller would
        # either saturate or reject it.
        if self._hand_initialised:
            hand_duration = HAND_POINT_DURATION_S
        else:
            hand_duration = HAND_INIT_DURATION_S
            self._hand_initialised = True
            self.get_logger().info(
                f"Hand -> first commanded pose over {hand_duration:.1f}s: "
                f"{np.round(smoothed_hand, 1).tolist()} deg")

        self._publish_hand_pose(smoothed_hand, hand_duration)

        now_hand = time.monotonic()
        if now_hand < self._pinch_release_until:
            self._hand_freeze_since = None
            self._hand_freeze_ref_deg = None
        else:
            if (
                self._live_hand_t > 0.0
                and (now_hand - self._live_hand_t) > HAND_STATE_STALE_TIMEOUT_S
            ):
                self._abort_hand_fault(
                    "Tesollo Hand /joint_states Timeout (>2s) — Hand prüfen!"
                )
                return
            if self._live_hand_deg is not None:
                trig, f_since, f_ref, _ = check_hand_freeze_step(
                    now=now_hand,
                    activated_t=self._policy_activated_t,
                    cmd_hand_deg=smoothed_hand,
                    actual_hand_deg=self._live_hand_deg,
                    freeze_since=self._hand_freeze_since,
                    freeze_ref_deg=self._hand_freeze_ref_deg,
                )
                self._hand_freeze_since = f_since
                self._hand_freeze_ref_deg = f_ref
                if trig:
                    act = self._live_hand_deg
                    self._abort_hand_fault(
                        f"HAND FROZEN (Tesollo Error 401?) — Daumen reagiert nicht "
                        f"(cmd=[{smoothed_hand[0]:.0f}°, {smoothed_hand[1]:.0f}°], "
                        f"ist=[{act[0]:.0f}°, {act[1]:.0f}°]). Hand neu starten!"
                    )
                    return

        self._last_pose = clamped_pose.copy()
        self._last_hand_deg = smoothed_hand.copy()

    def _stabilize_hand(self, hand_deg: np.ndarray) -> np.ndarray:
        """Deadband plus per-tick step clamp, in degrees.

        The deadband is set just above the ~0.1 deg quantisation of the
        recorded hand state, so it suppresses dither without swallowing real
        motion. Contact transients in this task are tens of degrees.

        Applied to every joint, including the ones the policy does not predict:
        those arrive as a constant, so the deadband holds them exactly and the
        step clamp ramps them in rather than stepping on the first tick.
        """
        out = np.asarray(hand_deg, dtype=np.float64).ravel().copy()
        for jname, max_deg in HAND_JOINT_MAX_DEG.items():
            idx = HAND_JOINT_NAMES.index(jname)
            if idx < len(out) and out[idx] > max_deg:
                out[idx] = max_deg

        if self._last_hand_deg is None:
            return out

        for i in range(len(out)):
            delta = out[i] - self._last_hand_deg[i]
            if abs(delta) < HAND_DEADBAND_DEG:
                out[i] = self._last_hand_deg[i]
            elif abs(delta) > HAND_MAX_STEP_DEG:
                out[i] = (self._last_hand_deg[i]
                          + math.copysign(HAND_MAX_STEP_DEG, delta))
        return out

    def _approach_limit(self, pose_7d: np.ndarray) -> np.ndarray:
        """Slew-rate limit the target while still approaching the start pose.

        Returns a pose at most APPROACH_SPEED_MPS * tick and
        APPROACH_ROT_RAD_S * tick away from the last one, so the controller is
        always given a setpoint it can reach within a cycle. Clears itself once
        both translation and orientation gaps are under APPROACH_DONE_M /
        APPROACH_DONE_RAD, after which the normal MAX_POSITION_STEP clamp takes
        over.
        """
        gap = pose_7d[:3] - self._last_pose[:3]
        dist = float(np.linalg.norm(gap))
        rot_err = _quat_angle_rad(pose_7d[3:7], self._last_pose[3:7])

        if dist < APPROACH_DONE_M and rot_err < APPROACH_DONE_RAD:
            self._approaching = False
            self.get_logger().info(
                f"Approach complete ({dist * 1000:.0f} mm, "
                f"{math.degrees(rot_err):.1f} deg); "
                f"handing over to the policy stream.")
            return pose_7d

        max_step = APPROACH_SPEED_MPS / CONTROL_HZ
        pos = (pose_7d[:3] if dist <= max_step
               else self._last_pose[:3] + gap * (max_step / dist))

        quat = pose_7d[3:7].copy()
        last_quat = self._last_pose[3:7]
        if float(np.dot(quat, last_quat)) < 0.0:
            quat = -quat
        n = float(np.linalg.norm(quat))
        if n > 0.0:
            quat = quat / n

        max_chord = APPROACH_ROT_RAD_S / CONTROL_HZ
        chord = float(np.linalg.norm(quat - last_quat))
        if chord > max_chord:
            quat = last_quat + (quat - last_quat) * (max_chord / chord)
            n = float(np.linalg.norm(quat))
            if n > 0.0:
                quat = quat / n

        self.get_logger().info(
            f"Approaching start pose: {dist * 1000:.0f} mm, "
            f"{math.degrees(rot_err):.1f} deg to go",
            throttle_duration_sec=1.0)
        return np.concatenate([pos, quat])

    def _clamp_pose_delta(self, pose_7d: np.ndarray) -> Optional[np.ndarray]:
        """Cap per-tick translation and rotation; last line of defence."""
        if self._last_pose is None:
            # Seeding from TF failed at activation. Retry here rather than
            # waving the target through: without a reference pose there is no
            # way to rate-limit anything, and the first target is typically
            # half a metre out. TF usually arrives within a tick or two.
            self._last_pose = self._read_current_pose()
            if self._last_pose is None:
                self.get_logger().warn(
                    "No TF yet; holding instead of publishing an unramped "
                    "target.", throttle_duration_sec=1.0)
                return None

        # The approach ramp is a tighter limit on the same quantity, so it
        # replaces this clamp rather than stacking with it.
        if self._approaching:
            limited = self._approach_limit(pose_7d)
            return limited if self._validate_cartesian(limited) else None

        pos_delta = pose_7d[:3] - self._last_pose[:3]
        dist = float(np.linalg.norm(pos_delta))
        if dist > MAX_POSITION_STEP:
            pos = self._last_pose[:3] + (pos_delta / dist) * MAX_POSITION_STEP
        else:
            pos = pose_7d[:3]

        quat = pose_7d[3:7].copy()
        last_quat = self._last_pose[3:7]

        # q and -q are the same rotation; pick the hemisphere that makes the
        # chord distance below meaningful.
        if float(np.dot(quat, last_quat)) < 0.0:
            quat = -quat

        norm = float(np.linalg.norm(quat))
        if norm > 0.0:
            quat = quat / norm

        chord = float(np.linalg.norm(quat - last_quat))
        if chord > MAX_ROTATION_STEP:
            t = MAX_ROTATION_STEP / chord
            quat = last_quat + t * (quat - last_quat)
            norm = float(np.linalg.norm(quat))
            if norm > 0.0:
                quat = quat / norm

        return np.concatenate([pos, quat])

    # ------------------------------------------------------------------
    # Publishing, validation, telemetry
    # ------------------------------------------------------------------

    def _publish_target_pose(self, pose_7d: np.ndarray):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = ROBOT_BASE_LINK
        msg.pose.position.x = float(pose_7d[0])
        msg.pose.position.y = float(pose_7d[1])
        msg.pose.position.z = float(pose_7d[2])
        msg.pose.orientation.x = float(pose_7d[3])
        msg.pose.orientation.y = float(pose_7d[4])
        msg.pose.orientation.z = float(pose_7d[5])
        msg.pose.orientation.w = float(pose_7d[6])
        self.target_pub.publish(msg)

    def _publish_buffer_status(self):
        msg = Float64MultiArray()
        msg.data = [
            float(self.schedule.queue_depth()),
            float(self.schedule.cursor()),
            float(self.schedule.next_action_step()),
        ]
        self.buffer_status_pub.publish(msg)

    def _validate_cartesian(self, pose_7d: np.ndarray) -> bool:
        x, y, z = float(pose_7d[0]), float(pose_7d[1]), float(pose_7d[2])
        if not (WORKSPACE["x"][0] <= x <= WORKSPACE["x"][1] and
                WORKSPACE["y"][0] <= y <= WORKSPACE["y"][1] and
                WORKSPACE["z"][0] <= z <= WORKSPACE["z"][1]):
            return False
        reach = math.sqrt(x * x + y * y + (z - UR10E_SHOULDER_Z_M) ** 2)
        max_r = HIGH_Z_MAX_REACH_M if z > HIGH_Z_THRESHOLD_M else MAX_REACH_RADIUS_M
        if reach > max_r or (z > HIGH_Z_THRESHOLD_M and y < HIGH_Z_MIN_Y_M):
            self.get_logger().warn(
                f"Arm target exceeds reach/cell guard (reach={reach:.3f}m > {max_r:.3f}m, "
                f"xyz=[{x:.3f}, {y:.3f}, {z:.3f}]) - blocking to avoid singularity.",
                throttle_duration_sec=1.0)
            return False
        return 0.90 <= float(np.linalg.norm(pose_7d[3:7])) <= 1.10

    def _read_current_pose(self, timeout_s: float = 0.1) -> Optional[np.ndarray]:
        try:
            t = self._tf_buffer.lookup_transform(
                ROBOT_BASE_LINK, ROBOT_TIP_LINK, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=timeout_s))
            return np.array([
                t.transform.translation.x,
                t.transform.translation.y,
                t.transform.translation.z,
                t.transform.rotation.x,
                t.transform.rotation.y,
                t.transform.rotation.z,
                t.transform.rotation.w,
            ])
        except Exception:
            return None

    def _check_watchdog(self):
        if self._last_chunk_wall == 0.0:
            return
        elapsed = time.monotonic() - self._last_chunk_wall
        if elapsed > WATCHDOG_TIMEOUT_S:
            self.get_logger().warn(
                f"No action chunk for {elapsed:.1f}s - inference stalled?",
                throttle_duration_sec=WATCHDOG_TIMEOUT_S)

    def _log_telemetry(self):
        if not self.policy_active:
            return
        total = self._steps_executed + self._steps_starved
        if total == 0:
            return
        self.get_logger().info(
            f"[EXEC] steps={self._steps_executed} "
            f"starved={self._steps_starved} "
            f"({100.0 * self._steps_starved / total:.1f}%) | "
            f"buffer={self.schedule.queue_depth()} | "
            f"cursor={self.schedule.cursor()}")
        self._steps_executed = 0
        self._steps_starved = 0


def main(args=None):
    rclpy.init(args=args)
    node = TesolloCartesianExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()