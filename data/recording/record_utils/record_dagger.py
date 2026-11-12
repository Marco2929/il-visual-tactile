#!/usr/bin/env python3
"""SVO2 + wrist-camera HG-DAgger recorder (UR arm + Tesollo DG-5F hand).

Integrates live ZED RGB/Depth streaming for policy deployment with continuous
SVO2 + wrist-bag recording across autonomous policy execution, brief PAUSED
handover intervals, and MoveIt Servo human teleoperation interventions.
"""

import json
import os
import shutil
import sys
import threading
import time
from enum import IntEnum

import numpy as np
import pyzed.sl as sl
import rclpy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, Joy
from std_msgs.msg import Bool, String

try:
    from controller_manager_msgs.srv import SwitchController
except ImportError:
    SwitchController = None

try:
    from record_utils import episode_labels as el
    from record_utils.record import (
        ARM_ACTION_TOPIC,
        SVORecorder,
        _qos,
        _shutdown,
        _write_json,
        env,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from record_utils import episode_labels as el
    from record_utils.record import (
        ARM_ACTION_TOPIC,
        SVORecorder,
        _qos,
        _shutdown,
        _write_json,
        env,
    )


ZED_COLOR_TOPIC = env("ZED_COLOR_TOPIC", "/zed/zed_node/rgb/color/rect/image")
ZED_DEPTH_TOPIC = env("ZED_DEPTH_TOPIC", "/zed/zed_node/depth/depth_registered")
ZED_FRAME_ID = env("ZED_FRAME_ID", "zed_left_camera_frame")

POLICY_ARM_ACTION_TOPIC = env("POLICY_ARM_ACTION_TOPIC", "/target_frame")
POLICY_GATE_TOPIC = env("POLICY_GATE_TOPIC", "/policy_gate")
POLICY_DONE_TOPIC = env("POLICY_DONE_TOPIC", "/policy_done")
DAGGER_CMD_TOPIC = env("DAGGER_CMD_TOPIC", "/dagger_cmd")

CONTROLLER_MANAGER_NS = env("CONTROLLER_MANAGER_NS", "/controller_manager").rstrip("/")
POLICY_ARM_CONTROLLER = env("POLICY_ARM_CONTROLLER", "cartesian_motion_controller")
TELEOP_ARM_CONTROLLER = env("TELEOP_ARM_CONTROLLER", "forward_position_controller")
CONTROLLER_SWITCH_SETTLE_SEC = float(env("CONTROLLER_SWITCH_SETTLE_SEC", "0.35"))
CONTROLLER_SWITCH_TIMEOUT_SEC = float(env("CONTROLLER_SWITCH_TIMEOUT_SEC", "3.0"))
SKIP_CONTROLLER_SWITCH = env("DAGGER_SKIP_CONTROLLER_SWITCH", "0") == "1"

TRACKER_BUTTON_INDEX = int(env("TRACKER_BUTTON_INDEX", "3"))


class DaggerState(IntEnum):
    IDLE = 0
    POLICY = 1
    PAUSED = 2
    TELEOP = 3


_STATE_TO_NAME = {
    DaggerState.IDLE: "IDLE",
    DaggerState.POLICY: "POLICY",
    DaggerState.PAUSED: "PAUSED",
    DaggerState.TELEOP: "TELEOP",
}

_STATE_TO_MODE = {
    DaggerState.POLICY: "policy",
    DaggerState.PAUSED: "paused",
    DaggerState.TELEOP: "teleop",
}


def _parse_pose_stamped(msg: PoseStamped, prev_pose: np.ndarray | None) -> np.ndarray | None:
    """Convert PoseStamped into a normalized, hemisphere-continuous 7D pose."""
    p, q = msg.pose.position, msg.pose.orientation
    quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if not (0.9 <= norm <= 1.1):
        return None
    quat /= norm
    if prev_pose is not None and float(np.dot(quat, prev_pose[3:7])) < 0.0:
        quat = -quat
    return np.array([p.x, p.y, p.z, quat[0], quat[1], quat[2], quat[3]], dtype=np.float32)


def _numpy_to_image_msg(arr: np.ndarray, encoding: str, stamp, frame_id: str) -> Image:
    """Build sensor_msgs/Image from a contiguous HxWxC or HxW array without cv_bridge."""
    c_arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(c_arr.shape[0])
    msg.width = int(c_arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(c_arr.nbytes // c_arr.shape[0])
    msg.data = c_arr.tobytes()
    return msg


class DaggerSVORecorder(SVORecorder):
    """Continuous SVO2 + wrist-bag recorder with live ZED exposure and HG-DAgger handover."""

    def __init__(self):
        # DAgger-specific state initialized before SVORecorder.__init__() calls hooks.
        self.latest_policy_arm_action = None
        self._policy_arm_action_last_seen = 0.0
        self._teleop_cmd_received_in_segment = False

        self.active_controller = POLICY_ARM_CONTROLLER
        self._transition_lock = threading.Lock()
        self._transition_busy = False
        self._last_policy_off_wall = 0.0
        self._last_teleop_off_wall = 0.0
        self._last_pause_reason = ""

        self._interventions_count = 0
        self._frames_by_mode = {"policy": 0, "paused": 0, "teleop": 0}
        self._zed_rgb_mat = sl.Mat()
        self._zed_depth_mat = sl.Mat()

        self.policy_gate_pub = None
        self.zed_image_pub = None
        self.zed_depth_pub = None
        self._switch_cli = None

        super().__init__(node_name="dagger_svo_recorder")
        # Override base State.IDLE with DaggerState.IDLE cleanly.
        self.state = DaggerState.IDLE

    # --- SVORecorder hooks -------------------------------------------------
    def _camera_init_params(self) -> sl.InitParameters:
        # Expose ZED in meters so live /zed/zed_node/depth/depth_registered
        # matches deploy.py directly; SVO2 extraction still reads native stereo.
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = 60
        init.depth_mode = sl.DEPTH_MODE.NEURAL
        init.coordinate_units = sl.UNIT.METER
        init.depth_minimum_distance = 0.2
        init.depth_maximum_distance = 2.0
        init.sdk_verbose = 1
        return init

    def _init_subscriptions(self):
        self.policy_gate_pub = self.create_publisher(Bool, POLICY_GATE_TOPIC, _qos(10, reliable=True))
        self.zed_image_pub = self.create_publisher(Image, ZED_COLOR_TOPIC, _qos(10, reliable=True))
        self.zed_depth_pub = self.create_publisher(Image, ZED_DEPTH_TOPIC, _qos(10, reliable=True))

        if SwitchController is not None and not SKIP_CONTROLLER_SWITCH:
            self._switch_cli = self.create_client(
                SwitchController, f"{CONTROLLER_MANAGER_NS}/switch_controller"
            )

        self._init_robot_subs()
        self._init_fingertip_subs()
        self._init_wrist_subs()

        self.create_subscription(
            PoseStamped, POLICY_ARM_ACTION_TOPIC, self._policy_arm_action_cb, _qos(50)
        )
        self.create_subscription(Bool, POLICY_DONE_TOPIC, self._policy_done_cb, _qos(10))
        self.create_subscription(String, DAGGER_CMD_TOPIC, self._dagger_cmd_cb, _qos(10))
        self.create_subscription(Joy, "libsurvive/joy", self._joy_cb, _qos(10, reliable=False))

    def _log_usage(self):
        self.get_logger().info("=" * 64)
        self.get_logger().info(f"HG-DAgger Recorder saving episodes to: {self.root_dir}")
        self.get_logger().info(
            f"Live ZED topics: {ZED_COLOR_TOPIC}, {ZED_DEPTH_TOPIC} (UNIT.METER, RELIABLE)"
        )
        self.get_logger().info(
            f"Controllers: policy={POLICY_ARM_CONTROLLER} <-> teleop={TELEOP_ARM_CONTROLLER} "
            f"({'SKIP switch' if SKIP_CONTROLLER_SWITCH else CONTROLLER_MANAGER_NS})"
        )
        self.get_logger().info(
            f"Vive Button {TRACKER_BUTTON_INDEX}: POLICY -> PAUSED, PAUSED <-> TELEOP | "
            f"{DAGGER_CMD_TOPIC}: start / pause / teleop / resume / finish_success / finish_failed / discard"
        )
        self.get_logger().info("=" * 64)

    def _should_record_joint_tick(self) -> bool:
        return self.state in (DaggerState.POLICY, DaggerState.PAUSED, DaggerState.TELEOP)

    def _should_ingest_svo(self) -> bool:
        return self.state in (DaggerState.POLICY, DaggerState.PAUSED, DaggerState.TELEOP)

    def _current_arm_action(self):
        if self.state == DaggerState.TELEOP:
            if self._teleop_cmd_received_in_segment and self.latest_arm_action is not None:
                return self.latest_arm_action
            if self.latest_policy_arm_action is not None:
                return self.latest_policy_arm_action
            return self.latest_arm_action
        if self.latest_policy_arm_action is not None:
            return self.latest_policy_arm_action
        return self.latest_arm_action

    def _extra_state_fields(self) -> dict:
        mode = _STATE_TO_MODE.get(self.state, "paused")
        self._frames_by_mode[mode] = self._frames_by_mode.get(mode, 0) + 1
        return {
            "control_mode": mode,
            "intervention": bool(self.state == DaggerState.TELEOP),
        }

    def _on_grab_frame_locked(self):
        self.cam.retrieve_image(self._zed_rgb_mat, sl.VIEW.LEFT)
        self.cam.retrieve_measure(self._zed_depth_mat, sl.MEASURE.DEPTH)
        bgr = np.array(self._zed_rgb_mat.get_data()[:, :, :3], dtype=np.uint8, copy=True)
        depth_m = np.array(self._zed_depth_mat.get_data(), dtype=np.float32, copy=True)
        return (bgr, depth_m)

    def _after_grab_frame_unlocked(self, frame_payload):
        if not self.running or not rclpy.ok():
            return
        bgr, depth_m = frame_payload
        stamp = self.get_clock().now().to_msg()
        self.zed_image_pub.publish(_numpy_to_image_msg(bgr, "bgr8", stamp, ZED_FRAME_ID))
        self.zed_depth_pub.publish(_numpy_to_image_msg(depth_m, "32FC1", stamp, ZED_FRAME_ID))

    def _get_status_payload(self) -> dict:
        return {
            "mode": "hg_dagger",
            "pid": os.getpid(),
            "state": _STATE_TO_NAME.get(self.state, "IDLE"),
            "collection": self.collection,
            "root_dir": self.root_dir,
            "episode_idx": self.episode_idx,
            "active_episode": os.path.basename(self.current_episode_dir) if self.current_episode_dir else None,
            "active_controller": self.active_controller,
            "transition_busy": bool(self._transition_busy),
            "pause_reason": self._last_pause_reason,
            "interventions": int(self._interventions_count),
            "frames_by_mode": dict(self._frames_by_mode),
            "last_episode_dir": self.last_episode_dir,
            "last_episode_status": self.last_episode_status,
            "preset": el.read_active_preset(),
            "checks": {
                "arm_ready": bool(self.arm_ready),
                "wrist_live": bool(self._is_wrist_camera_live()),
                "ft_live": bool(self._is_hand_ft_live()),
                "hand_joints_live": self.latest_hand_joints is not None,
                "hand_action_live": self.latest_hand_action is not None,
                "arm_action_live": bool(self._is_arm_action_live()),
                "policy_arm_action_live": bool(
                    self.latest_policy_arm_action is not None
                    and (time.time() - self._policy_arm_action_last_seen) < 2.0
                ),
            },
        }

    # --- Extra topic callbacks ---------------------------------------------
    def _arm_action_cb(self, msg: PoseStamped):
        super()._arm_action_cb(msg)
        if self.state == DaggerState.TELEOP and self.latest_arm_action is not None:
            self._teleop_cmd_received_in_segment = True

    def _policy_arm_action_cb(self, msg: PoseStamped):
        pose_7d = _parse_pose_stamped(msg, self.latest_policy_arm_action)
        if pose_7d is not None:
            self.latest_policy_arm_action = pose_7d
            self._policy_arm_action_last_seen = time.time()

    def _policy_done_cb(self, msg: Bool):
        if msg.data and self.state == DaggerState.POLICY:
            self._pause_from_policy(reason="policy_done")

    def _joy_cb(self, msg: Joy):
        if len(msg.buttons) <= TRACKER_BUTTON_INDEX:
            return
        current = msg.buttons[TRACKER_BUTTON_INDEX]
        if current == 1 and self.prev_button_state == 0:
            if self.state == DaggerState.POLICY:
                self._pause_from_policy(reason="vive_button")
            elif self.state == DaggerState.PAUSED:
                self._launch_transition(self._enter_teleop)
            elif self.state == DaggerState.TELEOP:
                self._pause_from_teleop(reason="vive_button")
        self.prev_button_state = current

    def _dagger_cmd_cb(self, msg: String):
        raw = (msg.data or "").strip()
        if not raw:
            return
        cmd = raw.lower()
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                cmd = str(payload.get("cmd", "")).strip().lower()
            except Exception as exc:
                self.get_logger().error(f"Invalid JSON on {DAGGER_CMD_TOPIC}: {exc}")
                return

        if cmd == "start":
            self._launch_transition(self._start_episode)
        elif cmd == "pause":
            if self.state == DaggerState.POLICY:
                self._pause_from_policy(reason="cmd_pause")
            elif self.state == DaggerState.TELEOP:
                self._pause_from_teleop(reason="cmd_pause")
        elif cmd == "teleop":
            if self.state == DaggerState.PAUSED:
                self._launch_transition(self._enter_teleop)
        elif cmd == "resume":
            if self.state == DaggerState.PAUSED:
                self._launch_transition(self._resume_policy)
        elif cmd == "finish_success":
            if self.state != DaggerState.IDLE:
                self._launch_transition(lambda: self._finish_episode("dagger_success"))
        elif cmd == "finish_failed":
            if self.state != DaggerState.IDLE:
                self._launch_transition(lambda: self._finish_episode("dagger_failed"))
        elif cmd == "discard":
            if self.state != DaggerState.IDLE:
                self._launch_transition(self._discard_active_episode)
        else:
            self.get_logger().warn(f"Unknown command on {DAGGER_CMD_TOPIC}: '{raw}'")

    # --- Controller switching ----------------------------------------------
    def _launch_transition(self, fn):
        with self._transition_lock:
            if self._transition_busy:
                self.get_logger().warn("Transition already in progress; ignoring trigger.")
                return
            self._transition_busy = True

        def _runner():
            try:
                fn()
            except Exception as exc:
                self.get_logger().error(f"DAgger transition failed: {exc}")
            finally:
                with self._transition_lock:
                    self._transition_busy = False
                self._publish_status()

        threading.Thread(target=_runner, daemon=True).start()

    def _wait_settle(self, last_stop_wall: float):
        if last_stop_wall <= 0.0:
            return
        remaining = CONTROLLER_SWITCH_SETTLE_SEC - (time.monotonic() - last_stop_wall)
        if remaining > 0.0:
            time.sleep(remaining)

    def _switch_arm_controller(self, target_controller: str) -> bool:
        if self.active_controller == target_controller:
            return True

        other = (
            TELEOP_ARM_CONTROLLER
            if target_controller == POLICY_ARM_CONTROLLER
            else POLICY_ARM_CONTROLLER
        )

        if SKIP_CONTROLLER_SWITCH:
            self.get_logger().info(
                f"[SKIP_SWITCH] active_controller: {other} -> {target_controller}"
            )
            self.active_controller = target_controller
            return True

        if not rclpy.ok():
            return False

        if self._switch_cli is None:
            self.get_logger().error(
                "controller_manager_msgs unavailable; cannot switch controllers!"
            )
            return False

        if not self._switch_cli.wait_for_service(timeout_sec=1.5):
            self.get_logger().error(
                f"Service {CONTROLLER_MANAGER_NS}/switch_controller unavailable!"
            )
            return False

        req = SwitchController.Request()
        if hasattr(req, "activate_controllers"):
            req.activate_controllers = [target_controller]
            req.deactivate_controllers = [other]
        else:
            req.start_controllers = [target_controller]
            req.stop_controllers = [other]
        if hasattr(req, "strictness"):
            req.strictness = SwitchController.Request.STRICT
        if hasattr(req, "activate_asap"):
            req.activate_asap = True
        if hasattr(req, "timeout") and hasattr(req.timeout, "sec"):
            req.timeout.sec = int(CONTROLLER_SWITCH_TIMEOUT_SEC)
            req.timeout.nanosec = int(
                (CONTROLLER_SWITCH_TIMEOUT_SEC - int(CONTROLLER_SWITCH_TIMEOUT_SEC)) * 1e9
            )

        future = self._switch_cli.call_async(req)
        deadline = time.monotonic() + CONTROLLER_SWITCH_TIMEOUT_SEC + 0.5
        while not future.done() and time.monotonic() < deadline and self.running:
            time.sleep(0.01)

        if not future.done():
            self.get_logger().error(
                f"Timed out switching controller {other} -> {target_controller}"
            )
            return False

        res = future.result()
        if res is None or not res.ok:
            self.get_logger().error(
                f"Controller switch {other} -> {target_controller} rejected (ok={getattr(res, 'ok', None)})"
            )
            return False

        self.active_controller = target_controller
        self.get_logger().info(f"Switched controller: {other} -> {target_controller}")
        return True

    # --- HG-DAgger State Transitions ---------------------------------------
    def _preflight_problem_dagger(self):
        # Reuse all robot/wrist/FT/hand checks except hand_action can also come
        # from policy once policy_gate opens; arm pose command comes from policy first.
        if not self.arm_ready:
            return "warn", "Arm joints not ready!"
        if not self._is_wrist_camera_live():
            return "error", (
                f"❌ Wrist camera ({self.wrist_model}) not publishing on "
                f"{self.wrist_topics['color']}! Start camera first."
            )
        if not self._is_hand_ft_live():
            return "error", (
                f"❌ No fingertip F/T on /{HAND_NS}/fingertip_*_broadcaster! Start hand driver with fingertip_sensor:=true."
            )
        if self.latest_hand_joints is None:
            return "error", f"❌ No hand joints on /{HAND_NS}/joint_states!"
        return None

    def _start_episode(self):
        if self.state != DaggerState.IDLE:
            return
        problem = self._preflight_problem_dagger()
        if problem:
            level, message = problem
            getattr(self.get_logger(), level)(message)
            return

        self._sync_preset_collection()

        self.teleop_pub.publish(Bool(data=False))
        self.policy_gate_pub.publish(Bool(data=False))
        if self.active_controller != POLICY_ARM_CONTROLLER:
            self._wait_settle(self._last_teleop_off_wall)
            if not self._switch_arm_controller(POLICY_ARM_CONTROLLER):
                return

        self._ft_frames_total = 0
        self._ft_frames_zero = 0
        self._hand_action_frames_total = 0
        self._hand_action_frames_zero = 0
        self._arm_action_frames_total = 0
        self._arm_action_frames_zero = 0
        self._interventions_count = 0
        self._frames_by_mode = {"policy": 0, "paused": 0, "teleop": 0}
        self._last_pause_reason = ""
        self._teleop_cmd_received_in_segment = False
        with self.pending_lock:
            self.pending_states_queue.clear()

        self.current_episode_dir = self._create_episode_directory(
            suffixes=("_success", "_failed", "_dagger_success", "_dagger_failed")
        )
        svo_path = os.path.join(self.current_episode_dir, "recording.svo2")
        self._start_bag_recording(self.current_episode_dir)

        params = sl.RecordingParameters(svo_path, sl.SVO_COMPRESSION_MODE.H265)
        with self.cam_lock:
            err = self.cam.enable_recording(params)

        if err != sl.ERROR_CODE.SUCCESS:
            self.get_logger().error("ZED enable_recording failed!")
            self._stop_bag_recording()
            shutil.rmtree(self.current_episode_dir, ignore_errors=True)
            self.current_episode_dir = None
            self.state = DaggerState.IDLE
            return

        self._active_preset = el.read_active_preset()
        self._preview_start_saved = False
        labels = el.write_episode_labels(
            self.current_episode_dir,
            self._active_preset,
            collection=self.collection,
            episode_idx=self.episode_idx,
        )
        labels["recording_mode"] = "hg_dagger"
        el.atomic_write_json(os.path.join(self.current_episode_dir, "labels.json"), labels)

        self.state = DaggerState.POLICY
        self.policy_gate_pub.publish(Bool(data=True))
        self.get_logger().info(f"[POLICY] Episode {self.episode_idx:03d} started — policy gate OPEN.")
        self._publish_status()

    def _pause_from_policy(self, reason: str = ""):
        if self.state != DaggerState.POLICY:
            return
        self.policy_gate_pub.publish(Bool(data=False))
        self.teleop_pub.publish(Bool(data=False))
        self._last_policy_off_wall = time.monotonic()
        self._last_pause_reason = reason
        self.state = DaggerState.PAUSED
        self.get_logger().info(
            f"[PAUSED] Policy gate CLOSED ({reason}). Recording paused frames; "
            f"Vive Button {TRACKER_BUTTON_INDEX} -> TELEOP, UI -> Resume/Finish."
        )
        self._publish_status()

    def _pause_from_teleop(self, reason: str = ""):
        if self.state != DaggerState.TELEOP:
            return
        self.teleop_pub.publish(Bool(data=False))
        self._last_teleop_off_wall = time.monotonic()
        self._last_pause_reason = reason
        self.state = DaggerState.PAUSED
        self.get_logger().info(
            f"[PAUSED] Teleop disabled ({reason}). "
            f"Vive Button {TRACKER_BUTTON_INDEX} -> TELEOP again, or UI -> Resume Policy / Finish."
        )
        self._publish_status()

    def _enter_teleop(self):
        if self.state != DaggerState.PAUSED:
            return
        self._wait_settle(self._last_policy_off_wall)
        if not self._switch_arm_controller(TELEOP_ARM_CONTROLLER):
            return
        self._interventions_count += 1
        self._teleop_cmd_received_in_segment = False
        self.state = DaggerState.TELEOP
        self.teleop_pub.publish(Bool(data=True))
        self.get_logger().info(
            f"[TELEOP] Intervention #{self._interventions_count} ACTIVE (controller={TELEOP_ARM_CONTROLLER})."
        )
        self._publish_status()

    def _resume_policy(self):
        if self.state != DaggerState.PAUSED:
            return
        self.teleop_pub.publish(Bool(data=False))
        self._wait_settle(self._last_teleop_off_wall)
        if not self._switch_arm_controller(POLICY_ARM_CONTROLLER):
            return
        self.state = DaggerState.POLICY
        self.policy_gate_pub.publish(Bool(data=True))
        self.get_logger().info(
            f"[POLICY] Resumed autonomous control (controller={POLICY_ARM_CONTROLLER})."
        )
        self._publish_status()

    def _halt_motion_and_close_recording(self):
        was_policy = self.state == DaggerState.POLICY
        was_teleop = self.state == DaggerState.TELEOP
        if rclpy.ok():
            try:
                self.policy_gate_pub.publish(Bool(data=False))
                self.teleop_pub.publish(Bool(data=False))
            except Exception:
                pass
        if was_policy:
            self._last_policy_off_wall = time.monotonic()
        if was_teleop:
            self._last_teleop_off_wall = time.monotonic()

        with self.cam_lock:
            self._save_preview_jpg(el.PREVIEW_END)
            self.cam.disable_recording()
        self._stop_bag_recording()

        # Return arm controller cleanly to cartesian_motion_controller for next rollout.
        if rclpy.ok() and self.active_controller != POLICY_ARM_CONTROLLER:
            self._wait_settle(self._last_teleop_off_wall)
            self._switch_arm_controller(POLICY_ARM_CONTROLLER)

    def _finish_episode(self, suffix: str):
        if self.state == DaggerState.IDLE or not self.current_episode_dir:
            return
        ep_dir = self.current_episode_dir
        ep_idx = self.episode_idx
        self.current_episode_dir = None

        self._halt_motion_and_close_recording()
        self._log_force_coverage()
        self._log_hand_action_coverage()
        self._log_arm_action_coverage()

        meta_path = os.path.join(ep_dir, "dagger_meta.json")
        _write_json(meta_path, {
            "recording_mode": "hg_dagger",
            "interventions": int(self._interventions_count),
            "frames_by_mode": dict(self._frames_by_mode),
            "last_pause_reason": self._last_pause_reason,
            "policy_arm_topic": POLICY_ARM_ACTION_TOPIC,
            "teleop_arm_topic": ARM_ACTION_TOPIC,
        })

        final_dir = os.path.join(self.root_dir, f"episode_{ep_idx:03d}_{suffix}")
        os.rename(ep_dir, final_dir)
        el.update_episode_labels(final_dir)
        self.last_episode_dir = final_dir
        self.last_episode_status = "success" if suffix.endswith("_success") else "failed"
        self.episode_idx = ep_idx + 1
        self.state = DaggerState.IDLE
        self.get_logger().info(
            f"[DONE] Episode {ep_idx:03d} -> {suffix} "
            f"(interventions={self._interventions_count}, frames={self._frames_by_mode})"
        )
        self._publish_status()

    def _discard_active_episode(self):
        if self.state == DaggerState.IDLE:
            return
        ep_dir = self.current_episode_dir
        ep_idx = self.episode_idx
        self.current_episode_dir = None

        self._halt_motion_and_close_recording()

        if ep_dir and os.path.exists(ep_dir):
            shutil.rmtree(ep_dir, ignore_errors=True)
            self.get_logger().info(f"🗑  Episode {ep_idx:03d} discarded (index {ep_idx:03d} reused).")
        self.state = DaggerState.IDLE
        self._publish_status()

    # --- Shutdown hooks ----------------------------------------------------
    def _disable_outputs_on_shutdown(self):
        if self.policy_gate_pub is not None:
            self.policy_gate_pub.publish(Bool(data=False))
        self.teleop_pub.publish(Bool(data=False))

    def _stop_active_episode_on_shutdown(self):
        if self.state != DaggerState.IDLE and self.current_episode_dir:
            self.get_logger().warn("Shutdown during active DAgger episode — saving as dagger_failed.")
            self._finish_episode("dagger_failed")


def main(args=None):
    rclpy.init(args=args)
    node = DaggerSVORecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown(node)


if __name__ == "__main__":
    main()
