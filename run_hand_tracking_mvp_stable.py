import time

import cv2

from nero_hand_tracking.app import HandTrackingApp
from nero_hand_tracking.hand_tracker import MediaPipeHandTracker
from nero_hand_tracking.nero_controller import MotionConfig, NeroController
from nero_hand_tracking.position_smoother import StablePositionSmoother
from nero_hand_tracking.realsense_camera import RealSenseCamera
from nero_hand_tracking.runner_config import build_stable_mapper_config
from nero_hand_tracking.teleop_mapper import TeleopMapper, mm_deg_pose_to_m_rad


INITIAL_POSE_MM_DEG = (18.0, 38.0, 538.0, -91.0, 0.0, -91.0)


def create_robot():
    from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

    cfg = create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.V111,
        channel="0",
        interface="agx_cando",
    )
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    return robot


def main() -> None:
    initial_pose_m_rad = mm_deg_pose_to_m_rad(INITIAL_POSE_MM_DEG)
    initial_xyz = initial_pose_m_rad[:3]
    initial_rpy = initial_pose_m_rad[3:]
    smoother = StablePositionSmoother(alpha=0.2, history_size=5)

    camera = RealSenseCamera()
    camera.start()
    tracker = MediaPipeHandTracker()
    robot = create_robot()
    controller = NeroController(
        robot=robot,
        motion_config=MotionConfig(
            speed_percent=10,
            command_interval=0.45,
            orientation_rpy=initial_rpy,
        ),
        pose_source="flange",
    )
    mapper = TeleopMapper(build_stable_mapper_config())
    app = HandTrackingApp(
        camera=camera,
        tracker=tracker,
        mapper=mapper,
        controller=controller,
        min_target_change=0.0015,
    )

    print("[Stable Startup] configured initial pose mm/deg =", INITIAL_POSE_MM_DEG)
    print("[Stable Startup] configured initial pose m/rad =", initial_pose_m_rad)
    print("[Stable Startup] smoother alpha=0.2 history_size=5 min_target_change=0.003")
    print("[Stable Startup] keyboard: q=quit, j=manual x+, k=manual x-")

    try:
        while True:
            color_image, depth_image, intrinsics = camera.get_frame()
            detection = tracker.process(color_image, depth_image, intrinsics)
            if detection and detection.get("palm_center_3d") is not None:
                smoothed_palm = smoother.update(detection["palm_center_3d"])
                detection = dict(detection)
                detection["palm_center_3d"] = smoothed_palm

            if detection and detection.get("landmarks") is not None:
                tracker.draw(color_image, detection["landmarks"])
                gesture = detection.get("gesture", "UNKNOWN")
                palm = detection.get("palm_center_3d")
                label = f"STABLE {gesture} palm={palm}"
                cv2.putText(
                    color_image,
                    label,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 200, 255),
                    2,
                )

            app.process_detection(detection, now=time.monotonic())
            cv2.imshow("Nero Hand Tracking MVP Stable", color_image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("j"):
                controller.send_target_xyz((initial_xyz[0] + 0.02, initial_xyz[1], initial_xyz[2]), now=time.monotonic())
            elif key == ord("k"):
                controller.send_target_xyz((initial_xyz[0] - 0.02, initial_xyz[1], initial_xyz[2]), now=time.monotonic())
            elif key == ord("q"):
                break
    finally:
        tracker.close()
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
