from typing import Dict, Tuple


class RealSenseUnavailableError(RuntimeError):
    """Raised when pyrealsense2 is unavailable."""


class RealSenseCamera:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.profile = None

    def start(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RealSenseUnavailableError("pyrealsense2 is not installed") from exc

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)

    def get_frame(self):
        if self.pipeline is None or self.align is None or self.profile is None:
            raise RuntimeError("RealSenseCamera.start() must be called before get_frame()")

        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to read aligned RealSense frames")

        import numpy as np

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
        intrinsics = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
        return color_image, depth_image, intrinsics

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
            self.align = None
            self.profile = None
