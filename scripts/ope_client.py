#!/usr/bin/env python3
"""Example client of the OPE ROS 2 service: send an RGB-D image to /pose_estimation (or /segment) and print the result.

Start the service first (`pixi run -e ope-ros run_ope`), then in another terminal:
    pixi run -e ope-ros call_ope                                    # pose of the example mug
    pixi run -e ope-ros call_ope --service segment                  # mask and center of the example mug
    pixi run -e ope-ros call_ope --target_object <name> --rgb my_rgb.png --depth my_depth.png

The world frame is the camera frame (w_h_c = identity), so the returned poses are camera_H_object, in meters.
"""

import os
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from pose_interfaces.srv import Pose, Segment
from ope.paths import RGBD_DIR
from ope.ros_utils import H_to_TransformS, TransformS_to_H, img_np_to_ros, img_ros_to_np
from ope.utils import mkcool


TARGET_OBJECT = "mug"


class OPEClient(Node):

    def __init__(self, timeout_sec: float):
        super().__init__("ope_client")
        self.timeout_sec = timeout_sec
        self.pose_cli = self.create_client(Pose, "pose_estimation")
        self.segm_cli = self.create_client(Segment, "segment")

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=self.timeout_sec):
            raise TimeoutError(mkcool("Error") + f"Service {client.srv_name} not available: is `pixi run -e ope-ros run_ope` running?")
        self.get_logger().info(f"Calling {client.srv_name}")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def estimate_pose(self, rgb: np.ndarray, depth: np.ndarray, target_objects: list[str], w_H_c: np.ndarray) -> Pose.Response:
        request = Pose.Request()
        request.w_h_c = H_to_TransformS(w_H_c, start_frame="world", target_frame="camera")
        request.target_objects = target_objects
        request.rgb = img_np_to_ros(rgb, encoding="bgr8")
        request.depth = img_np_to_ros(depth)
        return self._call(self.pose_cli, request)

    def segment(self, rgb: np.ndarray, depth: np.ndarray, target_object: str, w_H_c: np.ndarray) -> Segment.Response:
        request = Segment.Request()
        request.w_h_c = H_to_TransformS(w_H_c, start_frame="world", target_frame="camera")
        request.target_object = target_object
        request.rgb = img_np_to_ros(rgb, encoding="bgr8")
        request.depth = img_np_to_ros(depth)
        return self._call(self.segm_cli, request)


def main(service: str, target_object: str, rgb_path: str, depth_path: str, timeout_sec: float) -> int:
    rgb = cv2.imread(rgb_path)
    if rgb is None:
        raise FileNotFoundError(mkcool("Error") + f"RGB image not found at {rgb_path}")
    depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(mkcool("Error") + f"Depth image not found at {depth_path}")

    w_H_c = np.eye(4)  # camera pose in the world frame: here the world is the camera

    rclpy.init()
    client = OPEClient(timeout_sec)
    try:
        if service == "pose_estimation":
            response = client.estimate_pose(rgb, depth, [target_object], w_H_c)
            if not response.success:
                print(mkcool("Error") + f"No pose estimated for '{target_object}'")
                return 1
            scores = list(response.scores.data)
            print(mkcool("Success") + f"{len(response.w_h_objs)} pose(s), scores: {[round(s, 3) for s in scores]}")
            for label, tf in zip(response.labels, response.w_h_objs):
                print(f"{label} - world_H_object:\n{TransformS_to_H(tf).round(4)}")
        else:
            response = client.segment(rgb, depth, target_object, w_H_c)
            if not response.success:
                print(mkcool("Error") + f"Segmentation of '{target_object}' failed (none or several detections)")
                return 1
            mask = img_ros_to_np(response.mask)
            c = response.w_obj_center
            print(mkcool("Success") + f"Mask of {int(np.count_nonzero(mask))} pixels, "
                  f"object center in world frame: [{c.x:.4f}, {c.y:.4f}, {c.z:.4f}] m")
    finally:
        client.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--service', choices=["pose_estimation", "segment"], default="pose_estimation", help="Service to call")
    parser.add_argument('--target_object', type=str, default=TARGET_OBJECT, help="Object label (model in assets/models/<label>)")
    parser.add_argument('--rgb', type=str, default=None, help="RGB image (default: assets/rgbd/<target_object>/rgb.png)")
    parser.add_argument('--depth', type=str, default=None, help="Depth image (default: assets/rgbd/<target_object>/depth.png)")
    parser.add_argument('--timeout', type=float, default=10.0, help="Seconds to wait for the service to be available")

    args = parser.parse_args()
    rgb_path = args.rgb or os.path.join(RGBD_DIR, args.target_object, "rgb.png")
    depth_path = args.depth or os.path.join(RGBD_DIR, args.target_object, "depth.png")
    sys.exit(main(args.service, args.target_object, rgb_path, depth_path, args.timeout))
