from nero_hand_tracking.teleop_mapper import MapperConfig


def build_original_mapper_config() -> MapperConfig:
    return MapperConfig(
        scale_xyz=(1.0, 0.0, 1.0),
        deadband_xyz=(0.01, 0.01, 0.01),
        max_delta_xyz=(0.05, 0.05, 0.05),
        workspace_min_xyz=(-0.08, -0.06, 0.44),
        workspace_max_xyz=(0.12, 0.14, 0.64),
        alpha=0.35,
        calibration_hold_seconds=3.0,
        axis_order=("x", "z", "y"),
        axis_signs=(1.0, 1.0, -1.0),
    )


def build_stable_mapper_config() -> MapperConfig:
    return MapperConfig(
        scale_xyz=(3.0, 0.0, 3.0),
        deadband_xyz=(0.008, 0.008, 0.008),
        max_delta_xyz=(1, 0.20, 1),
        workspace_min_xyz=(-0.3, -0.06, 0.44),
        workspace_max_xyz=(0.5, 0.14, 0.64),
        alpha=0.2,
        calibration_hold_seconds=3.0,
        axis_order=("x", "z", "y"),
        axis_signs=(1.0, 1.0, -1.0),
    )
