import math
import threading
import time
import warnings

import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation as R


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
        self.command_interval = 0.05          # 20Hz，原来是 0.2s（5Hz）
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
        self.rotation_history = []          # 新增：旋转历史队列，仿照官方
        self.history_size = 5

        self.gripper_cmd = 0.0
        self.is_end_pose_recieved = False
        self.last_gesture = None
        self.gesture_start_time = None
        self.base_frame_origin = None
        self.base_frame_rotation = None
        self.last_valid_orientation = self._sanitize_quaternion(self.armEndPos.orientation)

        # 安全位姿（急停后机械臂回到的固定位置）
        self.SAFE_POSE = [0.0164, -0.339, 0.415, -1.662, 0.311, -1.708]

        # 非阻塞运动发送
        self._cmd_lock = threading.Lock()
        self._latest_target = None
        self._stopped = False  # 急停标志，为 True 时不处理手势运动
        self._cmd_thread = threading.Thread(target=self._motion_sender, daemon=True)
        self._cmd_thread.start()

        self._connect_robot()
        self.capture_arm_reference_pose("startup")
        print("Init complete. Hold FIST for 3 seconds to calibrate, OPEN_HAND to move, r to recapture pose, q to quit.")

    # ------------------------------------------------------------------
    # 运动发送线程（非阻塞，最新值覆盖旧值）
    # ------------------------------------------------------------------
    def _motion_sender(self):
        """专用线程：以固定频率发送最新的目标位姿，旧目标自动丢弃"""
        while True:
            with self._cmd_lock:
                target = self._latest_target
                self._latest_target = None
            if target is not None and self.robot is not None and not self._stopped:
                try:
                    self.robot.move_p(target)
                except Exception as exc:
                    print(f"move_p failed: {exc}")
            time.sleep(0.01)  # 100Hz 发送频率

    # ------------------------------------------------------------------
    # 机械臂连接
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 四元数工具函数
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 仿照官方的四元数有效性检查
    # ------------------------------------------------------------------
    def is_valid_quaternion(self, quat):
        """检查四元数模长是否接近 1，允许一定数值误差"""
        magnitude_sq = quat.x ** 2 + quat.y ** 2 + quat.z ** 2 + quat.w ** 2
        return 0.9 < magnitude_sq < 1.1

    # ------------------------------------------------------------------
    # 仿照官方的旋转矩阵有效性检查
    # ------------------------------------------------------------------
    def is_valid_rotation_matrix(self, rot):
        det = np.linalg.det(rot)
        if abs(det - 1.0) > 0.01:
            return False
        should_be_identity = np.dot(rot, rot.T)
        return np.allclose(should_be_identity, np.eye(3), atol=0.1)

    # ------------------------------------------------------------------
    # 仿照官方的稳定旋转矩阵→四元数（用 trace 分支）
    # ------------------------------------------------------------------
    def rotation_matrix_to_quaternion_stable(self, rot):
        """使用 trace 分支的稳定旋转矩阵→四元数转换"""
        U, _, Vt = np.linalg.svd(rot)
        rot = np.dot(U, Vt)

        trace = rot[0, 0] + rot[1, 1] + rot[2, 2]

        if trace > 0:
            s = math.sqrt(trace + 1.0) * 2
            qw = 0.25 * s
            qx = (rot[2, 1] - rot[1, 2]) / s
            qy = (rot[0, 2] - rot[2, 0]) / s
            qz = (rot[1, 0] - rot[0, 1]) / s
        elif (rot[0, 0] > rot[1, 1]) and (rot[0, 0] > rot[2, 2]):
            s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2
            qw = (rot[2, 1] - rot[1, 2]) / s
            qx = 0.25 * s
            qy = (rot[0, 1] + rot[1, 0]) / s
            qz = (rot[0, 2] + rot[2, 0]) / s
        elif rot[1, 1] > rot[2, 2]:
            s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2
            qw = (rot[0, 2] - rot[2, 0]) / s
            qx = (rot[0, 1] + rot[1, 0]) / s
            qy = 0.25 * s
            qz = (rot[1, 2] + rot[2, 1]) / s
        else:
            s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2
            qw = (rot[1, 0] - rot[0, 1]) / s
            qx = (rot[0, 2] + rot[2, 0]) / s
            qy = (rot[1, 2] + rot[2, 1]) / s
            qz = 0.25 * s

        quat = np.array([qx, qy, qz, qw], dtype=float)
        quat = quat / np.linalg.norm(quat)
        if quat[3] < 0:
            quat = -quat
        return Quaternion(quat[0], quat[1], quat[2], quat[3])

    # ------------------------------------------------------------------
    # 仿照官方的加权四元数平均
    # ------------------------------------------------------------------
    def weighted_quaternion_average(self, quaternions):
        """加权四元数平均，最近的数据权重最大"""
        n = len(quaternions)
        weights = np.linspace(0.1, 1.0, n)
        weights = weights / np.sum(weights)

        quats_array = np.array([[q.x, q.y, q.z, q.w] for q in quaternions], dtype=float)

        Q = np.zeros((4, 4), dtype=float)
        for i, q in enumerate(quats_array):
            q_norm = q / np.linalg.norm(q)
            Q += weights[i] * np.outer(q_norm, q_norm)

        eigenvalues, eigenvectors = np.linalg.eig(Q)
        max_idx = np.argmax(eigenvalues.real)
        avg_quat = eigenvectors[:, max_idx].real

        if avg_quat[3] < 0:
            avg_quat = -avg_quat
        return avg_quat / np.linalg.norm(avg_quat)

    # ------------------------------------------------------------------
    # 仿照官方的 SLERP
    # ------------------------------------------------------------------
    def slerp(self, q1, q2, t):
        """球面线性插值，仿照官方实现"""
        q1 = q1 / np.linalg.norm(q1)
        q2 = q2 / np.linalg.norm(q2)

        dot = np.dot(q1, q2)
        if dot < 0.0:
            q2 = -q2
            dot = -dot

        # 四元数非常接近时用线性插值
        if dot > 0.9995:
            result = q1 + t * (q2 - q1)
            return result / np.linalg.norm(result)

        theta_0 = np.arccos(dot)
        theta = theta_0 * t
        q3 = q2 - q1 * dot
        q3 = q3 / np.linalg.norm(q3)

        return q1 * np.cos(theta) + q3 * np.sin(theta)

    # ------------------------------------------------------------------
    # 位置平滑（保持原有，指数移动平均 + 移动平均）
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 旋转平滑 —— 仿照官方：加权平均 + SLERP + 有效性检查
    # ------------------------------------------------------------------
    def smooth_rotation(self, new_rotation):
        """仿照官方的双层旋转平滑：加权平均 → SLERP"""
        if self.smoothed_rotation is None:
            self.smoothed_rotation = self._sanitize_quaternion(new_rotation)
            self.rotation_history = [self.smoothed_rotation] * self.history_size
            return self.smoothed_rotation

        # 有效性检查
        if not self.is_valid_quaternion(new_rotation):
            print("Invalid quaternion received, using previous value")
            return self.smoothed_rotation

        safe_new = self._sanitize_quaternion(new_rotation)

        # 添加到旋转历史队列
        self.rotation_history.append(safe_new)
        if len(self.rotation_history) > self.history_size:
            self.rotation_history.pop(0)

        # 第一层：加权平均
        if len(self.rotation_history) >= 2:
            avg_quat_arr = self.weighted_quaternion_average(self.rotation_history)
            target_quat = self._array_to_quaternion(avg_quat_arr)

            # 第二层：与上一帧做 SLERP 插值
            current_q = self._quaternion_to_array(self.smoothed_rotation)
            target_q = self._quaternion_to_array(target_quat)
            interp_q = self.slerp(current_q, target_q, self.smoothing_factor)
            self.smoothed_rotation = self._sanitize_quaternion(
                self._array_to_quaternion(interp_q),
                fallback=self.smoothed_rotation,
            )
        else:
            # 不够两帧时只做与上一帧的 SLERP
            q1 = self._quaternion_to_array(self.smoothed_rotation)
            q2 = self._quaternion_to_array(safe_new)
            if np.dot(q1, q2) < 0:
                q2 = -q2
            try:
                interp_q = self.slerp(q1, q2, self.smoothing_factor)
                self.smoothed_rotation = self._sanitize_quaternion(
                    self._array_to_quaternion(interp_q),
                    fallback=self.smoothed_rotation,
                )
            except Exception as exc:
                print(f"Rotation smoothing fallback: {exc}")
                self.smoothed_rotation = self.smoothed_rotation

        return self.smoothed_rotation

    # ------------------------------------------------------------------
    # 解析 flange pose 消息
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 像素→3D（直接从深度数组取值，不再逐点 API 调用）
    # ------------------------------------------------------------------
    def pixel_to_3d(self, u, v, depth_mm):
        if depth_mm == 0:
            return None
        depth_m = depth_mm * 0.001
        point = rs.rs2_deproject_pixel_to_point(self.intrinsics, [u, v], depth_m)
        return (point[0], point[1], point[2])

    def calculate_distance(self, p1, p2):
        if hasattr(p1, "x"):
            return math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2 + (p2.z - p1.z) ** 2)
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2)

    def calculate_distance_new(self, p1, p2):
        return math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)

    # ------------------------------------------------------------------
    # 手部方向计算 —— 仿照官方：加拇指参考 + 旋转矩阵有效性检查
    # ------------------------------------------------------------------
    def calculate_hand_orientation(self, landmarks_3d):
        try:
            wrist = np.array(landmarks_3d[0], dtype=float)
            middle_mcp = np.array(landmarks_3d[9], dtype=float)
            index_mcp = np.array(landmarks_3d[5], dtype=float)
            pinky_mcp = np.array(landmarks_3d[17], dtype=float)
            thumb_cmc = np.array(landmarks_3d[1], dtype=float)   # THUMB_CMC

            # 手掌平面的两个向量
            v1 = index_mcp - wrist
            v2 = pinky_mcp - wrist

            palm_normal = np.cross(v1, v2)
            palm_normal_norm = np.linalg.norm(palm_normal)
            if palm_normal_norm < 1e-6:
                print("Invalid palm normal, using default orientation")
                return self.last_valid_orientation

            palm_normal = palm_normal / palm_normal_norm

            # 手掌方向（手腕→中指MCP）
            palm_direction = middle_mcp - wrist
            palm_direction_norm = np.linalg.norm(palm_direction)
            if palm_direction_norm < 1e-6:
                print("Invalid palm direction, using default orientation")
                return self.last_valid_orientation
            palm_direction = palm_direction / palm_direction_norm

            # 仿照官方：用拇指方向作为参考来提高稳定性
            thumb_direction = thumb_cmc - wrist
            thumb_direction_norm = np.linalg.norm(thumb_direction)

            if thumb_direction_norm > 1e-6:
                thumb_direction = thumb_direction / thumb_direction_norm
                side_direction = np.cross(palm_normal, palm_direction)
                side_direction_norm = np.linalg.norm(side_direction)
                if side_direction_norm > 1e-6:
                    side_direction = side_direction / side_direction_norm

                z_axis = -palm_normal
                y_axis = palm_direction
                x_axis = np.cross(y_axis, z_axis)
                x_axis_norm = np.linalg.norm(x_axis)
                if x_axis_norm < 1e-6:
                    x_axis = side_direction
                else:
                    x_axis = x_axis / x_axis_norm

                y_axis = np.cross(z_axis, x_axis)
                y_axis_norm = np.linalg.norm(y_axis)
                if y_axis_norm > 1e-6:
                    y_axis = y_axis / y_axis_norm
                else:
                    y_axis = palm_direction
            else:
                # 备用：使用世界 Y 轴作为参考
                z_axis = -palm_normal
                x_axis = np.cross([0, 1, 0], z_axis)
                if np.linalg.norm(x_axis) < 1e-6:
                    x_axis = np.cross([1, 0, 0], z_axis)
                x_axis = x_axis / np.linalg.norm(x_axis)
                y_axis = np.cross(z_axis, x_axis)

            # 构建旋转矩阵
            rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])

            # 仿照官方：检查旋转矩阵有效性
            if not self.is_valid_rotation_matrix(rotation_matrix):
                print("Invalid rotation matrix, using previous orientation")
                return self.last_valid_orientation

            # 仿照官方：用 trace 分支法稳定转换
            quat = self.rotation_matrix_to_quaternion_stable(rotation_matrix)
            self.last_valid_orientation = quat
            return quat

        except Exception as exc:
            print(f"Hand orientation calculation error: {exc}")
            return self.last_valid_orientation

    # ------------------------------------------------------------------
    # 手势识别
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 目标旋转计算
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 夹爪控制
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 发布目标位姿 —— 只设置最新目标，由专用线程发送
    # ------------------------------------------------------------------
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

        # 非阻塞：只更新最新目标
        with self._cmd_lock:
            self._latest_target = target_pose

        self._send_gripper_command(now)
        self.last_motion_command_time = now
        print(
            f"move_p xyz=({targetX:.4f}, {targetY:.4f}, {targetZ:.4f}) "
            f"quat=({final_quat.x:.4f}, {final_quat.y:.4f}, {final_quat.z:.4f}, {final_quat.w:.4f}) "
            f"rpy=({target_rpy[0]:.4f}, {target_rpy[1]:.4f}, {target_rpy[2]:.4f}) "
            f"gripper={self.gripper_cmd:.4f}"
        )
        return True

    # ------------------------------------------------------------------
    # 急停：回到安全位姿并重置标定状态
    # ------------------------------------------------------------------
    def emergency_stop(self):
        """按下空格键触发：清空运动队列，移动机械臂到安全位姿，重置标定"""
        print("\n[EMERGENCY STOP] Triggered! Moving arm to safe pose...")

        # 1. 清空运动队列，停止手势跟随
        with self._cmd_lock:
            self._latest_target = None
        self._stopped = True

        # 2. 直接调用 move_p 回到安全位姿（不走线程，确保执行）
        if self.robot is not None:
            try:
                self.robot.move_p(self.SAFE_POSE)
                print(f"[EMERGENCY STOP] Safe pose sent: {self.SAFE_POSE}")
            except Exception as exc:
                print(f"[EMERGENCY STOP] move_p to safe pose failed: {exc}")
                return

        # 3. 重置标定状态，下次需要重新握拳标定和 r 标定
        self.base_frame_origin = None
        self.base_frame_rotation = None
        self.gesture_start_time = None
        self.last_gesture = None
        print("[EMERGENCY STOP] Calibration cleared. Re-calibrate with FIST (3s) and 'r' key.")

        # 4. 稍微等一下机械臂到位，然后解除急停，允许重新标定
        time.sleep(3)
        self._stopped = False
        print("[EMERGENCY STOP] Released. Ready for re-calibration.\n")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self):
        depth_scale = None  # 用于深度图 mm 转米时验证单位
        try:
            while True:
                frames = self.pipeline.wait_for_frames()
                aligned_frames = self.align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                # 整帧深度数组一次性取出来，后续用数组索引取值
                depth_image = np.asanyarray(depth_frame.get_data())
                if depth_scale is None:
                    depth_scale = depth_frame.get_units()  # 通常 0.001
                    print(f"Depth scale: {depth_scale} (value * scale = meters)")

                color_image = np.asanyarray(color_frame.get_data())
                image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
                results = self.hands.process(image_rgb)
                marked_image = color_image.copy()

                h, w = color_image.shape[:2]

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            marked_image,
                            hand_landmarks,
                            self.mp_hands.HAND_CONNECTIONS,
                        )

                        landmarks_3d = []
                        for landmark in hand_landmarks.landmark:
                            u = int(landmark.x * w)
                            v = int(landmark.y * h)
                            if 0 <= u < w and 0 <= v < h:
                                # 直接从深度数组取值，避免逐点 API 调用
                                depth_mm = depth_image[v, u]
                                if depth_mm > 0:
                                    point_3d = self.pixel_to_3d(u, v, depth_mm)
                                    landmarks_3d.append(point_3d if point_3d is not None else (0.0, 0.0, 0.0))
                                else:
                                    landmarks_3d.append((0.0, 0.0, 0.0))
                            else:
                                landmarks_3d.append((0.0, 0.0, 0.0))

                        hand_rotation = None
                        desired_indices = [0, 5, 9, 13, 17]
                        selected_pts = [
                            landmarks_3d[index]
                            for index in desired_indices
                            if index < len(landmarks_3d) and landmarks_3d[index] != (0.0, 0.0, 0.0)
                        ]
                        if selected_pts:
                            center_point = np.mean(np.array(selected_pts, dtype=float), axis=0)
                            self.centroid = (float(center_point[0]), float(center_point[1]), float(center_point[2]))
                            hand_rotation = self.calculate_hand_orientation(landmarks_3d)
                            self.centroid = self.smooth_position(self.centroid)
                            hand_rotation = self.smooth_rotation(hand_rotation)

                            if (not self._stopped
                                    and self.base_frame_origin is not None
                                    and self.last_gesture == "OPEN_HAND"):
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

                        if not self._stopped and current_gesture == self.last_gesture:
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
                if key == 32:  # 空格键
                    self.emergency_stop()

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
