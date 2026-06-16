import math
import time
import warnings

import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation as R, Slerp


class Quaternion:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.w = w


class Pose:
    def __init__(self):
        self.position = np.array([0.0, 0.0, 0.0], dtype=float)
        self.orientation = Quaternion()


class GestureRecognizer:
    def __init__(self):
        self.speed_percent = 40
        self.command_interval = 0.12
        self.gripper_command_interval = 0.15
        self.enable_timeout = 5.0
        self.enable_poll_interval = 0.05
        self.last_motion_command_time = None
        self.last_gripper_command_time = None
        self.last_gripper_target = None
        self.robot = None
        self.end_effector = None
        self.gripper_force = 1.0
        self.gripper_max_width = 0.07

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.mp_drawing = mp.solutions.drawing_utils

        print("Initializing RealSense D435...")
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        print(f"Camera intrinsics loaded: fx={self.intrinsics.fx}, fy={self.intrinsics.fy}")

        self.count = 0
        self.armEndPos = Pose()
        self.armEndPos.position = np.array(
            [0.335391640663147, -3.91155481338501e-08, 0.2967674732208252],
            dtype=float,
        )
        self.armEndPos.orientation = Quaternion(
            -1.1353528606150576e-07,
            0.953766942024231,
            1.811207184232444e-09,
            0.3005475699901581,
        )

        self.centroid = (0.0, 0.0, 0.0)
        self.smoothing_factor = 0.3
        self.smoothed_centroid = None
        self.smoothed_rotation = None
        self.position_history = []
        self.history_size = 5

        self.gripper_cmd = 0.0
        self.is_end_pose_recieved = False
        self.last_gesture = None
        self.gesture_start_time = None
        self.base_frame_origin = None
        self.base_frame_rotation = None
        self.last_valid_orientation = self._sanitize_quaternion(self.armEndPos.orientation)

        self._connect_robot()
        self.capture_arm_reference_pose("startup")
        print("Init complete. Hold FIST for 3 seconds to calibrate, OPEN_HAND to move, r to recapture pose, q to quit.")

    def _connect_robot(self):
        from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

        cfg = create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=NeroFW.V111,
            channel="0",
            interface="agx_cando",
        )
        self.robot = AgxArmFactory.create_arm(cfg)
        self.robot.connect()

        start_time = time.monotonic()
        while True:
            if self.robot.enable():
                break
            if time.monotonic() - start_time >= self.enable_timeout:
                raise RuntimeError("Failed to enable Nero arm within timeout")
            time.sleep(self.enable_poll_interval)

        self.robot.set_speed_percent(self.speed_percent)
        self.end_effector = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        print(f"Nero arm connected. speed_percent={self.speed_percent}")
        print("AGX_GRIPPER initialized.")

    def _quaternion_to_array(self, quat):
        if quat is None:
            return None
        return np.array([quat.x, quat.y, quat.z, quat.w], dtype=float)

    def _array_to_quaternion(self, quat_array):
        return Quaternion(
            float(quat_array[0]),
            float(quat_array[1]),
            float(quat_array[2]),
            float(quat_array[3]),
        )

    def _normalized_quaternion_array(self, quat_array):
        if quat_array is None:
            return None
        quat_array = np.asarray(quat_array, dtype=float)
        if quat_array.shape != (4,):
            return None
        if not np.all(np.isfinite(quat_array)):
            return None
        norm = np.linalg.norm(quat_array)
        if norm < 1e-8:
            return None
        quat_array = quat_array / norm
        if quat_array[3] < 0:
            quat_array = -quat_array
        return quat_array

    def _sanitize_quaternion(self, quat, fallback=None):
        candidates = [
            quat,
            fallback,
            getattr(self, "last_valid_orientation", None),
            Quaternion(),
        ]
        for candidate in candidates:
            quat_array = self._normalized_quaternion_array(self._quaternion_to_array(candidate))
            if quat_array is not None:
                safe_quat = self._array_to_quaternion(quat_array)
                self.last_valid_orientation = safe_quat
                return safe_quat
        safe_quat = Quaternion()
        self.last_valid_orientation = safe_quat
        return safe_quat

    def _rotation_from_quaternion(self, quat, fallback=None):
        safe_quat = self._sanitize_quaternion(quat, fallback=fallback)
        return R.from_quat(self._quaternion_to_array(safe_quat)), safe_quat

    def _rotation_to_rpy(self, rotation):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rpy = rotation.as_euler("xyz", degrees=False)
        return [float(rpy[0]), float(rpy[1]), float(rpy[2])]

    def _parse_pose_msg(self, pose_msg):
        if pose_msg is None:
            return None
        msg = getattr(pose_msg, "msg", pose_msg)
        if msg is None or len(msg) < 6:
            return None
        return [float(msg[index]) for index in range(6)]

    def capture_arm_reference_pose(self, label="manual"):
        if self.robot is None:
            return False
        pose_msg = self.robot.get_flange_pose()
        pose = self._parse_pose_msg(pose_msg)
        if pose is None:
            print(f"[{label}] Failed to read flange pose from Nero arm.")
            return False

        self.armEndPos.position = np.array(pose[:3], dtype=float)
        quat_array = R.from_euler("xyz", pose[3:]).as_quat()
        self.armEndPos.orientation = self._sanitize_quaternion(self._array_to_quaternion(quat_array))
        self.smoothed_rotation = self.armEndPos.orientation
        self.is_end_pose_recieved = True
        print(
            f"[{label}] Captured flange pose "
            f"xyz=({pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f}) "
            f"rpy=({pose[3]:.4f}, {pose[4]:.4f}, {pose[5]:.4f})"
        )
        return True

    def smooth_position(self, new_position):
        if self.smoothed_centroid is None:
            self.smoothed_centroid = new_position
            return new_position

        smoothed = (
            self.smoothed_centroid[0] * (1 - self.smoothing_factor) + new_position[0] * self.smoothing_factor,
            self.smoothed_centroid[1] * (1 - self.smoothing_factor) + new_position[1] * self.smoothing_factor,
            self.smoothed_centroid[2] * (1 - self.smoothing_factor) + new_position[2] * self.smoothing_factor,
        )
        self.position_history.append(smoothed)
        if len(self.position_history) > self.history_size:
            self.position_history.pop(0)

        avg_x = sum(point[0] for point in self.position_history) / len(self.position_history)
        avg_y = sum(point[1] for point in self.position_history) / len(self.position_history)
        avg_z = sum(point[2] for point in self.position_history) / len(self.position_history)
        self.smoothed_centroid = (avg_x, avg_y, avg_z)
        return self.smoothed_centroid

    def smooth_rotation(self, new_rotation):
        safe_new = self._sanitize_quaternion(new_rotation)
        if self.smoothed_rotation is None:
            self.smoothed_rotation = safe_new
            return safe_new

        safe_current = self._sanitize_quaternion(self.smoothed_rotation, fallback=safe_new)
        q1 = self._quaternion_to_array(safe_current)
        q2 = self._quaternion_to_array(safe_new)

        if np.dot(q1, q2) < 0:
            q2 = -q2

        try:
            rotations = R.from_quat([q1, q2])
            slerp_interpolator = Slerp([0, 1], rotations)
            interp_rot = slerp_interpolator([self.smoothing_factor]).as_quat()[0]
            self.smoothed_rotation = self._sanitize_quaternion(
                self._array_to_quaternion(interp_rot),
                fallback=safe_current,
            )
        except ValueError as exc:
            print(f"Rotation smoothing fallback triggered: {exc}")
            self.smoothed_rotation = safe_current
        return self.smoothed_rotation

    def pixel_to_3d(self, u, v, depth):
        if depth == 0:
            return None
        depth_m = depth * 0.001
        point = rs.rs2_deproject_pixel_to_point(self.intrinsics, [u, v], depth_m)
        return (point[0], point[1], point[2])

    def calculate_distance(self, p1, p2):
        if hasattr(p1, "x"):
            return math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2 + (p2.z - p1.z) ** 2)
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2)

    def calculate_distance_new(self, p1, p2):
        return math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)

    def calculate_hand_orientation(self, landmarks_3d):
        try:
            wrist = np.array(landmarks_3d[0], dtype=float)
            middle_mcp = np.array(landmarks_3d[9], dtype=float)
            index_mcp = np.array(landmarks_3d[5], dtype=float)
            pinky_mcp = np.array(landmarks_3d[17], dtype=float)

            v1 = index_mcp - wrist
            v2 = pinky_mcp - wrist
            if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
                return self._sanitize_quaternion(None)

            palm_normal = np.cross(v1, v2)
            palm_normal_norm = np.linalg.norm(palm_normal)
            if palm_normal_norm < 1e-6:
                return self._sanitize_quaternion(None)
            palm_normal = palm_normal / palm_normal_norm

            palm_direction = middle_mcp - wrist
            palm_direction_norm = np.linalg.norm(palm_direction)
            if palm_direction_norm < 1e-6:
                return self._sanitize_quaternion(None)
            palm_direction = palm_direction / palm_direction_norm

            z_axis = -palm_normal
            y_axis = palm_direction
            x_axis = np.cross(y_axis, z_axis)
            x_axis_norm = np.linalg.norm(x_axis)
            if x_axis_norm < 1e-6:
                return self._sanitize_quaternion(None)
            x_axis = x_axis / x_axis_norm
            y_axis = np.cross(z_axis, x_axis)
            y_axis_norm = np.linalg.norm(y_axis)
            if y_axis_norm < 1e-6:
                return self._sanitize_quaternion(None)
            y_axis = y_axis / y_axis_norm

            rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
            u, _, vh = np.linalg.svd(rotation_matrix)
            rotation_matrix = u @ vh
            if np.linalg.det(rotation_matrix) < 0:
                u[:, -1] *= -1
                rotation_matrix = u @ vh

            quat = R.from_matrix(rotation_matrix).as_quat()
            return self._sanitize_quaternion(self._array_to_quaternion(quat))
        except Exception as exc:
            print(f"Hand orientation calculation error: {exc}")
            return self._sanitize_quaternion(None)

    def recognize_gesture(self, hand_landmarks):
        landmarks = hand_landmarks.landmark
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        palm_size = max(self.calculate_distance(wrist, middle_mcp), 1e-6)

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]

        thumb_index_dist_new = self.calculate_distance_new(thumb_tip, index_tip) / palm_size

        index_mcp = landmarks[5]
        middle_mcp = landmarks[9]
        ring_mcp = landmarks[13]
        pinky_mcp = landmarks[17]

        index_extended = self.calculate_distance(index_tip, wrist) > self.calculate_distance(index_mcp, wrist)
        middle_extended = self.calculate_distance(middle_tip, wrist) > self.calculate_distance(middle_mcp, wrist)
        ring_extended = self.calculate_distance(ring_tip, wrist) > self.calculate_distance(ring_mcp, wrist)
        pinky_extended = self.calculate_distance(pinky_tip, wrist) > self.calculate_distance(pinky_mcp, wrist)
        thumb_extended = self.calculate_distance(thumb_tip, wrist) > self.calculate_distance(landmarks[3], wrist)

        def clamp(value, min_value, max_value):
            return max(min(value, max_value), min_value)

        self.gripper_cmd = (clamp(abs(thumb_index_dist_new), 0.7, 1.4) - 0.7) / 10
        self.gripper_cmd = 0.07 if self.gripper_cmd >= 0.035 else 0.0

        if all([index_extended, middle_extended, ring_extended, pinky_extended, thumb_extended]):
            return "OPEN_HAND"
        if index_extended and middle_extended and not ring_extended and not pinky_extended:
            return "VICTORY"
        if not any([index_extended, middle_extended, ring_extended, pinky_extended]):
            return "FIST"
        return "UNKNOWN"

    def _build_target_rotation(self, hand_rotation):
        r_hand, safe_hand = self._rotation_from_quaternion(hand_rotation)
        if self.base_frame_rotation is not None:
            r_base, _ = self._rotation_from_quaternion(self.base_frame_rotation, fallback=safe_hand)
            r_arm_end, _ = self._rotation_from_quaternion(
                self.armEndPos.orientation,
                fallback=self.last_valid_orientation,
            )
            final_rotation = r_hand * r_base.inv() * r_arm_end
        else:
            final_rotation = r_hand * R.from_euler("z", 90, degrees=True)

        final_quat = self._sanitize_quaternion(
            self._array_to_quaternion(final_rotation.as_quat()),
            fallback=self.armEndPos.orientation,
        )
        return R.from_quat(self._quaternion_to_array(final_quat)), final_quat

    def _send_gripper_command(self, now):
        if self.end_effector is None:
            return False
        if self.last_gripper_command_time is not None:
            if now - self.last_gripper_command_time < self.gripper_command_interval:
                return False
        if self.last_gripper_target is not None:
            if abs(self.last_gripper_target - self.gripper_cmd) < 1e-4:
                return False

        target_width = max(0.0, min(self.gripper_max_width, float(self.gripper_cmd)))
        try:
            self.end_effector.move_gripper_m(value=target_width, force=self.gripper_force)
            self.last_gripper_command_time = now
            self.last_gripper_target = target_width
            print(f"move_gripper_m width={target_width:.4f} force={self.gripper_force:.3f}")
            return True
        except Exception as exc:
            print(f"move_gripper_m failed: {exc}")
            return False

    def publish_target_pose(self, relativeX, relativeY, relativeZ, hand_rotation):
        if abs(relativeX) > 1.5 or abs(relativeY) > 1.5 or abs(relativeZ) > 1.5:
            print(f"Large movement ignored: {relativeX}, {relativeY}, {relativeZ}")
            return False

        now = time.monotonic()
        if self.last_motion_command_time is not None:
            if now - self.last_motion_command_time < self.command_interval:
                return False

        targetX = float(self.armEndPos.position[0] + relativeX)
        targetY = float(self.armEndPos.position[1] + relativeY)
        targetZ = float(self.armEndPos.position[2] + relativeZ)

        final_rotation, final_quat = self._build_target_rotation(hand_rotation)
        target_rpy = self._rotation_to_rpy(final_rotation)
        target_pose = [targetX, targetY, targetZ, target_rpy[0], target_rpy[1], target_rpy[2]]

        if self.robot is None:
            print("Robot is not connected; motion command skipped.")
            return False

        try:
            self.robot.move_p(target_pose)
            self._send_gripper_command(now)
            self.last_motion_command_time = now
            print(
                f"move_p xyz=({targetX:.4f}, {targetY:.4f}, {targetZ:.4f}) "
                f"quat=({final_quat.x:.4f}, {final_quat.y:.4f}, {final_quat.z:.4f}, {final_quat.w:.4f}) "
                f"rpy=({target_rpy[0]:.4f}, {target_rpy[1]:.4f}, {target_rpy[2]:.4f}) "
                f"gripper={self.gripper_cmd:.4f}"
            )
            return True
        except Exception as exc:
            print(f"move_p failed: {exc}")
            return False

    def run(self):
        try:
            while True:
                frames = self.pipeline.wait_for_frames()
                aligned_frames = self.align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                color_image = np.asanyarray(color_frame.get_data())
                image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
                results = self.hands.process(image_rgb)
                marked_image = color_image.copy()

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            marked_image,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                        )

                        landmarks_3d = []
                        for landmark in hand_landmarks.landmark:
                            u = int(landmark.x * color_image.shape[1])
                            v = int(landmark.y * color_image.shape[0])
                            if 0 <= u < color_image.shape[1] and 0 <= v < color_image.shape[0]:
                                depth = depth_frame.get_distance(u, v) * 1000
                                point_3d = self.pixel_to_3d(u, v, depth)
                                landmarks_3d.append(point_3d if point_3d is not None else (0.0, 0.0, 0.0))
                            else:
                                landmarks_3d.append((0.0, 0.0, 0.0))

                        hand_rotation = None
                        desired_indices = [0, 5, 9, 13, 17]
                        selected_pts = [landmarks_3d[index] for index in desired_indices if landmarks_3d[index] != (0.0, 0.0, 0.0)]
                        if selected_pts:
                            center_point = np.mean(np.array(selected_pts, dtype=float), axis=0)
                            self.centroid = (float(center_point[0]), float(center_point[1]), float(center_point[2]))
                            hand_rotation = self.calculate_hand_orientation(landmarks_3d)
                            self.centroid = self.smooth_position(self.centroid)
                            hand_rotation = self.smooth_rotation(hand_rotation)

                            if self.base_frame_origin is not None and self.last_gesture == "OPEN_HAND":
                                relative_x = self.centroid[0] - self.base_frame_origin[0]
                                relative_y = self.centroid[1] - self.base_frame_origin[1]
                                relative_z = self.centroid[2] - self.base_frame_origin[2]
                                self.publish_target_pose(
                                    relative_x * 1.5,
                                    relative_y * 1.5,
                                    relative_z * 1.5,
                                    hand_rotation,
                                )

                        current_gesture = self.recognize_gesture(hand_landmarks)
                        cv2.putText(
                            marked_image,
                            f"Gesture: {current_gesture}",
                            (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2,
                        )

                        if current_gesture == self.last_gesture:
                            if current_gesture == "FIST":
                                current_time = time.time()
                                if self.gesture_start_time is None:
                                    self.gesture_start_time = current_time
                                elif current_time - self.gesture_start_time >= 3.0:
                                    if self.centroid and hand_rotation is not None:
                                        self.base_frame_origin = self.centroid
                                        self.base_frame_rotation = self._sanitize_quaternion(hand_rotation)
                                        print(f"Calibration captured. hand_origin={self.centroid}")
                                        self.gesture_start_time = None
                        else:
                            self.last_gesture = current_gesture
                            self.gesture_start_time = None

                cv2.imshow("Gesture Recognition (Windows)", marked_image)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    self.capture_arm_reference_pose("manual")

        finally:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            try:
                self.hands.close()
            except Exception:
                pass
            if self.robot is not None and hasattr(self.robot, "disconnect"):
                try:
                    self.robot.disconnect()
                except Exception:
                    pass
            cv2.destroyAllWindows()


if __name__ == "__main__":
    recognizer = GestureRecognizer()
    recognizer.run()
