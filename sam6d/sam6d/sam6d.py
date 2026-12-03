#!/usr/bin/env python3

import os, sys
import numpy as np
import cv2
from argparse import ArgumentParser
from ope.paths import SAM6D_DIR, CAD_DIR, RGBD_DIR, fake_cwd
from ope.utils import mkcool
    
import json

LOCAL_DATA_DIR = os.path.join(SAM6D_DIR, "local_data")
SAM3_DIR = os.path.join(SAM6D_DIR, "sam3")
POSE_ESTIMATION_DIR = os.path.join(SAM6D_DIR, "SAM-6D", "SAM-6D", "Pose_Estimation_Model")
SEGMENTATION_DIR = os.path.join(SAM6D_DIR, "SAM-6D", "SAM-6D", "Instance_Segmentation_Model")

class SAM6D:
    def __init__(self, target_objects: list[str], segment_model: str, segm_score_thresh: float, pose_score_thresh: float):

        # check if target_objects is a list
        if type(target_objects) is not list: target_objects = [target_objects]
        
        self.target_objects = target_objects
        self.segm_score_thresh = segm_score_thresh
        self.pose_score_thresh = pose_score_thresh

        for label in target_objects:
            self.check_templates(label)
            
        self.pose_model = self._init_pose_model(target_objects)
        self.segm_model = self._init_segm_model(segment_model, target_objects)
        
        print(f"Target object: {target_objects}") 

    @staticmethod
    def _init_segm_model(segment_model_name: str, target_objects: list[str]):
        print("=> initializing Segmentation Model")

        with fake_cwd(SEGMENTATION_DIR): # Fake the cwd to the pose estimation directory
            # Add the pose estimation directory to the sys.path
            if SEGMENTATION_DIR not in sys.path:
                sys.path.insert(0, SEGMENTATION_DIR)

            from sam6d.segment import Detector
            
            segm_model = Detector(segment_model_name, target_objects)            
            
            return segm_model
        
    @staticmethod
    def _init_pose_model(target_objects: list[str]):
        print("=> initializing Pose Model")

        with fake_cwd(POSE_ESTIMATION_DIR): # Fake the cwd to the pose estimation directory
            # Add the pose estimation directory to the sys.path
            if POSE_ESTIMATION_DIR not in sys.path:
                sys.path.insert(0, POSE_ESTIMATION_DIR)

            from sam6d.pose import PoseEstimator

            pose_model = PoseEstimator()

        pose_model.load_objects_data(target_objects)
        
        return pose_model

    @staticmethod
    def check_templates(label: str):
        # Initialize templates for pose estimation
        CAD_PATH = os.path.join(CAD_DIR, label, f"{label}.ply")
        template_dir = os.path.join(LOCAL_DATA_DIR, "templates", label)
        
        if not os.path.exists(template_dir):
            print("=> Rendering templates for pose estimation")
            script_path = os.path.join(SAM6D_DIR, "sam6d", "render_custom_templates.py")
            # Check if the script exists
            if not os.path.exists(script_path):
                raise FileNotFoundError(f"Script for rendering templates not found at {script_path}")
            # Run the BlenderProc script to generate templates
            with fake_cwd(SAM6D_DIR):
                res = os.system(f"blenderproc run {script_path} --cad_path {CAD_PATH} --sam6d_dir {SAM6D_DIR}")
                if res != 0:
                    raise RuntimeError(f"BlenderProc script failed with exit code {res}")

    def pose_inference(self, rgb:np.ndarray, depth:np.ndarray, target_objects: list[str], camera_info: dict, w_H_c: np.ndarray = np.eye(4)):

        for label in target_objects:
            self.check_templates(label)

        obj_detected = False
        dets_by_label = []
        for label in target_objects:
            dets = self.segm_model.run_segm_infer(label,
                                                  rgb,
                                                  depth, 
                                                  camera_info, 
                                                  segmentation_thresh = self.segm_score_thresh,
                                                  run_cnos_model=False,
                                                  verbose=True)
            dets_by_label.append(dets)
            
            if len(dets) > 0:
                obj_detected = True

        if not obj_detected:
            print(mkcool("No target object detected"))
            return [], [], [], None, None

        segm_img = self.segm_model.visualize(rgb.copy(), dets_by_label, visualize_all=True)
        
        # cv2.imshow("Segmentation", segm_img)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        try:
            estimated_poses = []
            for i, label in enumerate(target_objects):
                if len(dets_by_label[i]) == 0:
                    continue
                for det in dets_by_label[i]:
                    result = self.pose_model.run_pose_estim([det],
                                                            label,
                                                            rgb,
                                                            depth, 
                                                            camera_info, 
                                                            pose_score_thresh = self.pose_score_thresh)
                    
                    estimated_poses.extend(result)
        except Exception as e:
            print(mkcool("WARNING"), "Pose estimation failed, error:", e)
            return [], [], [], None, None

        os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
        # Save final results to JSON at the end
        with open(os.path.join(LOCAL_DATA_DIR, "detection_pem.json"), "w") as f:
            json.dump(estimated_poses, f)

        # estimated_poses = estimated_poses[0]
        
        c_H_objs = [np.array(pred["c_H_obj"]) for pred in estimated_poses]
        
        labels = [pred["label"] for pred in estimated_poses]
        scores = [pred["score"] for pred in estimated_poses]

        pose_img = None
        if estimated_poses != []:
            pose_img = self.pose_model.visualize(rgb.copy(), estimated_poses, camera_info, visualize_all=True)
            
        w_H_objs = [w_H_c @ c_H_obj for c_H_obj in c_H_objs]

        return w_H_objs, labels, scores, pose_img, segm_img


def main(target_object: str):
    
    from ope.config import get_app_params, get_camera_params
        
    # Parsing parameters
    app_params = get_app_params()
    camera_id = app_params["camera_id"]
    segment_model = app_params["segment_model"]

    # get target_objects from params if not provided
    if target_object == "": target_object = app_params["target_object"]

    camera_info = get_camera_params()
    
    rgb_resolution = camera_info["rgb_resolution"]
    depth_resolution = camera_info["depth_resolution"]

    ope = SAM6D([target_object], segment_model, 
                segm_score_thresh=app_params["segm_score_thresh"],
                pose_score_thresh=app_params["pose_score_thresh"])

    # physical_camera: PhysicalCamera = get_camera(camera_id, 
    #                                       rgb_resolution=rgb_resolution,
    #                                       depth_resolution=depth_resolution)
    
    
    rgb = cv2.imread(os.path.join(RGBD_DIR, "mug", "rgb.png"))
    depth = cv2.imread(os.path.join(RGBD_DIR, "mug", "depth.png"), cv2.IMREAD_ANYDEPTH)

    key = 0
    while key != 27:
        # frame = physical_camera.get_frame(output_resolution=[640,480])
        # if frame is None:
        #     continue
        
        pose_img, segm_img = ope.pose_inference(rgb, depth, [target_object], camera_info)[-2:]

        if segm_img is not None and pose_img is not None:
            vis_img = np.hstack((segm_img, pose_img))
            cv2.imshow("Segmentation&Pose", vis_img)
            cv2.waitKey(1)

    # physical_camera.release()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--target_object', type=str, default=f"", help="Path to the models model file")
    args = parser.parse_args()
    main(args.target_object)
    
