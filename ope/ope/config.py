import os
import yaml
import numpy as np

from ope.paths import CONFIG_DIR
from ope.utils import mkcool


def get_app_params() -> dict:
    """Load `config/<SETUP_NAME>/app_params.yaml`."""
    path = os.path.join(CONFIG_DIR, "app_params.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(mkcool("Error") + f"Application configuration file not found at {path}")

    app_params = yaml.safe_load(open(path, "r"))
    return {
        "camera_id": app_params["camera_id"],
        "target_object": app_params["target_object"],
        "ope": app_params["ope"],
        "segment_model": app_params["segment_model"],
        "segm_score_thresh": app_params["segm_score_thresh"],
        "pose_score_thresh": app_params["pose_score_thresh"],
    }


def get_camera_params(camera_id: str = None) -> dict:
    """Load the parameters of `camera_id` (default: the one in app_params) from `config/<SETUP_NAME>/cameras.yaml`."""
    if camera_id is None:
        camera_id = get_app_params()["camera_id"]

    path = os.path.join(CONFIG_DIR, "cameras.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(mkcool("Error") + f"Camera configuration file not found at {path}")

    camera_params = yaml.safe_load(open(path, "r"))
    # Camera parameters
    output_resolution = camera_params[camera_id]['output_resolution']
    rgb_resolution = camera_params[camera_id]['rgb_resolution']
    depth_resolution = camera_params[camera_id]['depth_resolution']
    depth_scale = camera_params[camera_id]['depth_scale']
    optimal_sensor_distance = camera_params[camera_id]['optimal_sensor_distance']
    preset = camera_params[camera_id].get('preset', None)

    # Intrinsics
    resolution_str = f"{output_resolution[0]}x{output_resolution[1]}"
    camera_matrix = np.array(camera_params[camera_id]['intrinsics'].get(resolution_str, {}).get('camera_matrix', np.eye(3)))
    dist_coeffs = np.array(camera_params[camera_id]['intrinsics'].get(resolution_str, {}).get('dist_coeffs', np.zeros(5)))

    # Extrinsics
    parent_frame = camera_params[camera_id]['extrinsics']['parent_frame']
    tool_t_camera = np.array(camera_params[camera_id]['extrinsics']['tool_t_camera'])
    tool_q_camera = np.array(camera_params[camera_id]['extrinsics']['tool_q_camera'])

    return {
        "camera_id": camera_id,
        "rgb_resolution": rgb_resolution,
        "depth_resolution": depth_resolution,
        "output_resolution": output_resolution,
        "depth_scale": depth_scale,
        "optimal_sensor_distance": optimal_sensor_distance,
        "preset": preset,
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs,
        "parent_frame": parent_frame,
        "tool_t_camera": tool_t_camera,
        "tool_q_camera": tool_q_camera,
    }
