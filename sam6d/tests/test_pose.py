#!/usr/bin/env python3
"""Segment (SAM3) and estimate the 6D pose (SAM-6D) of an object in an RGB-D example from `assets/rgbd/<object>/`."""

import os, sys
import numpy as np
import cv2
from argparse import ArgumentParser
from ope.paths import SAM6D_DIR, RGBD_DIR
from ope.config import get_camera_params
from ope.utils import mkcool

from sam6d.sam6d import SAM6D


TARGET_OBJECT = "mug"


def main(target_object: str, rgb_path: str, depth_path: str, output_dir: str, show: bool) -> int:

    ope = SAM6D([target_object], segment_model="sam3", segm_score_thresh=0.1, pose_score_thresh=0.1)

    camera_params = get_camera_params()
    camera_info = {
        "camera_matrix": camera_params["camera_matrix"].tolist(),
        "dist_coeffs": camera_params["dist_coeffs"].tolist(),
        "depth_scale": camera_params["depth_scale"],
    }

    rgb = cv2.imread(rgb_path)
    if rgb is None:
        raise FileNotFoundError(mkcool("Error") + f"RGB image not found at {rgb_path}")
    depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise FileNotFoundError(mkcool("Error") + f"Depth image not found at {depth_path}")

    c_H_objs, labels, scores, pose_img, segm_img = ope.pose_inference(rgb, depth, [target_object], camera_info)

    if pose_img is None:
        print(mkcool("Error") + f"No pose estimated for '{target_object}'")
        return 1

    print(mkcool("Success") + f"{len(c_H_objs)} pose(s) for '{target_object}', scores: {[round(float(s), 3) for s in scores]}")
    for H in c_H_objs:
        print(f"camera_H_object:\n{np.array(H).round(4)}")

    os.makedirs(output_dir, exist_ok=True)
    vis_img = np.hstack((segm_img, pose_img))
    img_path = os.path.join(output_dir, f"{target_object}_pose.png")
    cv2.imwrite(img_path, vis_img)
    np.save(os.path.join(output_dir, f"{target_object}_c_H_obj.npy"), np.array(c_H_objs))
    print(f"Saved poses and visualization to {output_dir}")

    if show:
        cv2.imshow("Segmentation & Pose", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--target_object', type=str, default=TARGET_OBJECT, help="Object label (model in assets/models/<label>)")
    parser.add_argument('--rgb', type=str, default=None, help="RGB image (default: assets/rgbd/<target_object>/rgb.png)")
    parser.add_argument('--depth', type=str, default=None, help="Depth image (default: assets/rgbd/<target_object>/depth.png)")
    parser.add_argument('--output', type=str, default=os.path.join("local_data", "test_pose"), help="Output folder")
    parser.add_argument('--no_show', action='store_true', help="Do not open a window with the result")

    args = parser.parse_args()
    breakpoint()  # Debugging line, can be removed in production
    rgb_path = args.rgb or os.path.join(RGBD_DIR, args.target_object, "rgb.png")
    depth_path = args.depth or os.path.join(RGBD_DIR, args.target_object, "depth.png")
    sys.exit(main(args.target_object, rgb_path, depth_path, args.output, show=not args.no_show))
