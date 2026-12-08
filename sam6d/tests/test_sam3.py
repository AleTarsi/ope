#!/usr/bin/env python3
"""Run SAM3 text-prompted segmentation on an RGB-D example from `assets/rgbd/<object>/`."""

import os, sys
import numpy as np
import cv2
from argparse import ArgumentParser
from ope.paths import SAM6D_DIR, RGBD_DIR
from ope.config import get_camera_params
from ope.utils import mkcool

from sam6d.sam6d import SAM6D
from sam6d.segm_utils import rle_to_mask


TARGET_OBJECT = "mug"


def main(target_object: str, rgb_path: str, depth_path: str, output_dir: str, show: bool):

    segm_model = SAM6D._init_segm_model(segment_model_name="sam3", target_objects=[target_object])

    camera_params = get_camera_params()
    breakpoint()  # Debugging line, can be removed in production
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

    dets = segm_model.run_segm_infer(target_object,
                                     rgb,
                                     depth,
                                     camera_info,
                                     segmentation_thresh=0.01,
                                     run_cnos_model=False,
                                     verbose=True)

    if len(dets) == 0:
        print(mkcool("Warning") + f"No detection for '{target_object}'")
        return

    print(mkcool("Success") + f"{len(dets)} detection(s) for '{target_object}', "
          f"scores: {[round(float(d['score']), 3) for d in dets]}")

    os.makedirs(output_dir, exist_ok=True)
    masks = np.array([rle_to_mask(det["segmentation"]) for det in dets])
    np.save(os.path.join(output_dir, f"{target_object}_masks.npy"), masks)

    segm_img = segm_model.visualize(rgb.copy(), [dets], visualize_all=True)
    img_path = os.path.join(output_dir, f"{target_object}_segmentation.png")
    cv2.imwrite(img_path, segm_img)
    print(f"Saved masks {masks.shape} and visualization to {output_dir}")
    if show:
        cv2.imshow("Segmentation", segm_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--target_object', type=str, default=TARGET_OBJECT, help="Text prompt / object label to segment")
    parser.add_argument('--rgb', type=str, default=None, help="RGB image (default: assets/rgbd/<target_object>/rgb.png)")
    parser.add_argument('--depth', type=str, default=None, help="Depth image (default: assets/rgbd/<target_object>/depth.png)")
    parser.add_argument('--output', type=str, default=os.path.join("local_data", "test_sam3"), help="Output folder")
    parser.add_argument('--no_show', action='store_true', help="Do not open a window with the result")

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    rgb_path = args.rgb or os.path.join(RGBD_DIR, args.target_object, "rgb.png")
    print(f"RGB path: {rgb_path}")
    depth_path = args.depth or os.path.join(RGBD_DIR, args.target_object, "depth.png")
    main(args.target_object, rgb_path, depth_path, args.output, show=not args.no_show)
