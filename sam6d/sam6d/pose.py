#!/usr/bin/env python3

import importlib
import json
import os
import random
import sys
import time

import cv2
import gorilla
import numpy as np
import torch
import torchvision.transforms as transforms
import trimesh
# launching w/ python or w/ ros2
from sam6d.pose_utils import draw_detections, label_to_color, get_bbox, get_point_cloud_from_depth, get_resize_rgb_choose

from run_inference_custom import get_templates
import pycocotools.mask as cocomask

from ope.paths import CAD_DIR, SAM6D_DIR
from ope.utils import H_from_Rt

LOCAL_DATA_DIR = os.path.join(SAM6D_DIR, "local_data")

rgb_transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

class PoseEstimator:
    def __init__(self):
        # Initialize the pose estimation model and configuration
        self._load_cfg()
        self._load_model()
        
        # To be filled with templates for pose estimation. 
        self.objects_data = {}
    
    def _load_cfg(self):
        BASE_DIR = os.getcwd()
        ROOT_DIR = os.path.join(BASE_DIR, "..", "Pose_Estimation_Model")
        sys.path.append(os.path.join(ROOT_DIR, "provider"))
        sys.path.append(os.path.join(ROOT_DIR, "utils"))
        sys.path.append(os.path.join(ROOT_DIR, "model"))
        sys.path.append(os.path.join(BASE_DIR, "model", "pointnet2"))

        cfg = gorilla.Config.fromfile("config/base.yaml")
        cfg.model_name = "pose_estimation_model"

        gorilla.utils.set_cuda_visible_devices(gpu_ids=0)
        self.cfg = cfg

    def _load_model(self):
        """ Load the pose estimation model with its weights. """
        random.seed(self.cfg.rd_seed)
        torch.manual_seed(self.cfg.rd_seed)
        
        MODEL = importlib.import_module(self.cfg.model_name)
        model = MODEL.Net(self.cfg.model)
        model = model.cuda()
        model.eval()
        checkpoint = os.path.join(os.getcwd(), "checkpoints", "sam-6d-pem-base.pth")
        gorilla.solver.load_checkpoint(model=model, filename=checkpoint)
        
        self.model = model
        
        # You would only need this later
        self.cfg = self.cfg.test_dataset
    
    def _load_templates(self, label):
        """ Load the templates for pose estimation, for a single object class. """
        
        # Initialize templates for pose estimation
        CAD_PATH = os.path.join(CAD_DIR, label, f"{label}.ply")
        tem_path = os.path.join(LOCAL_DATA_DIR, "templates", label)
        
        for i in range(self.cfg.n_template_view):
            if not (os.path.exists(os.path.join(tem_path, "rgb_" + str(i) + ".png"))
                and os.path.exists(os.path.join(tem_path, "mask_" + str(i) + ".png"))
                and os.path.exists(os.path.join(tem_path, "xyz_" + str(i) + ".npy"))
            ):
                raise FileExistsError(f"Template files for {label} do not exist in {tem_path}")

        all_tem, all_tem_pts, all_tem_choose = get_templates(tem_path, self.cfg)
        with torch.no_grad():
            all_tem_pts, all_tem_feat = self.model.feature_extraction.get_obj_feats(all_tem, all_tem_pts, all_tem_choose)
            
        return all_tem_pts, all_tem_feat
    
    def _get_test_data(self, preds, label, rgb, depth, camera_info):
        camera_matrix = np.array(camera_info['camera_matrix']).reshape(3, 3)

        whole_image = rgb.astype(np.uint8)
        if len(whole_image.shape)==2:
            whole_image = np.concatenate([whole_image[:,:,None], whole_image[:,:,None], whole_image[:,:,None]], axis=2)
        whole_depth = depth.astype(np.float32) * camera_info['depth_scale'] / 1000.0
        whole_pts = get_point_cloud_from_depth(whole_depth, camera_matrix)

        all_rgb = []
        all_cloud = []
        all_rgb_choose = []
        all_score = []
        all_dets = []

        for inst in preds:
            seg = inst['segmentation']
            score = inst['score']

            # mask
            h,w = seg['size']
            try:
                rle = cocomask.frPyObjects(seg, h, w)
            except:
                rle = seg
            mask = cocomask.decode(rle)
            mask = np.logical_and(mask > 0, whole_depth > 0)
            if np.sum(mask) > 32:
                bbox = get_bbox(mask)
                y1, y2, x1, x2 = bbox
            else:
                continue
            mask = mask[y1:y2, x1:x2]
            choose = mask.astype(np.float32).flatten().nonzero()[0]

            # pts
            model_points = self.objects_data[label]["mesh"] / 1000.0
            radius = np.max(np.linalg.norm(model_points, axis=1))
            cloud = whole_pts.copy()[y1:y2, x1:x2, :].reshape(-1, 3)[choose, :]
            center = np.mean(cloud, axis=0)
            tmp_cloud = cloud - center[None, :]
            # Check the cropped point cloud that is within a certain radius
            flag = np.linalg.norm(tmp_cloud, axis=1) < radius * 1.2
            if np.sum(flag) < 4:
                continue

            choose = choose[flag]
            cloud = cloud[flag]

            if len(choose) <= self.cfg.n_sample_observed_point:
                choose_idx = np.random.choice(np.arange(len(choose)), self.cfg.n_sample_observed_point)
            else:
                choose_idx = np.random.choice(np.arange(len(choose)), self.cfg.n_sample_observed_point, replace=False)
            choose = choose[choose_idx]
            cloud = cloud[choose_idx]

            # rgb
            rgb = whole_image.copy()[y1:y2, x1:x2, :][:,:,::-1]
            if self.cfg.rgb_mask_flag:
                rgb = rgb * (mask[:,:,None]>0).astype(np.uint8)
            rgb = cv2.resize(rgb, (self.cfg.img_size, self.cfg.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = rgb_transform(np.array(rgb))
            rgb_choose = get_resize_rgb_choose(choose, [y1, y2, x1, x2], self.cfg.img_size)

            all_rgb.append(torch.FloatTensor(rgb))
            all_cloud.append(torch.FloatTensor(cloud))
            all_rgb_choose.append(torch.IntTensor(rgb_choose).long())
            all_score.append(score)
            all_dets.append(inst)

        ret_dict = {}
        ret_dict['pts'] = torch.stack(all_cloud).cuda()
        ret_dict['rgb'] = torch.stack(all_rgb).cuda()
        ret_dict['rgb_choose'] = torch.stack(all_rgb_choose).cuda()
        ret_dict['score'] = torch.FloatTensor(all_score).cuda()

        ninstance = ret_dict['pts'].size(0)
        ret_dict['model'] = torch.FloatTensor(model_points).unsqueeze(0).repeat(ninstance, 1, 1).cuda()
        ret_dict['K'] = torch.FloatTensor(camera_matrix).unsqueeze(0).repeat(ninstance, 1, 1).cuda()
        return ret_dict, all_dets
    
    def load_objects_data(self, labels:list[str]):
        """ Load templates for all target object classes. """

        # Load templates for labels that are not already loaded
        for label in labels:
            if label not in self.objects_data:
                tem_pts, tem_feat = self._load_templates(label)
                CAD_PATH = os.path.join(CAD_DIR, f"{label}/{label}.ply")
                self.objects_data[label] = {
                    "pts": tem_pts,
                    "feat": tem_feat,
                    "mesh": trimesh.load_mesh(CAD_PATH).sample(self.cfg.n_sample_model_point).astype(np.float32),
                }
                
        # Remove templates for labels that are not in the current list
        for existing_label in list(self.objects_data.keys()):
            if existing_label not in labels:
                del self.objects_data[existing_label]
        
    def run_pose_estim(
        self,
        preds,
        label,
        rgb,
        depth,
        camera_info,
        pose_score_thresh,
    ):
        if preds is None or len(preds) == 0:
            return []
        
        if label not in self.objects_data:
            self.load_objects_data([label])

        input_data, detections = self._get_test_data(preds, label, rgb, depth, camera_info)
        ninstance = input_data['pts'].size(0)

        # Speed up at inference time wrt torch.no_grad(), but it is not working
        with torch.no_grad(): 
            input_data['dense_po'] = self.objects_data[label]["pts"].repeat(ninstance, 1, 1)
            input_data["dense_fo"] = self.objects_data[label]["feat"].repeat(ninstance, 1, 1)
            out = self.model(input_data)

        if 'pred_pose_score' in out.keys():
            pose_scores = out['pred_pose_score'] * out['score']
        else:
            pose_scores = out['score']
        pose_scores = pose_scores.detach().cpu().numpy()

        pred_rot = out['pred_R'].detach().cpu().numpy()
        pred_trans = out['pred_t'].detach().cpu().numpy()

        filtered_detections = []
        for idx, det in enumerate(detections):
            det['score'] = float(pose_scores[idx])
            det["label"] = label
            det['c_H_obj'] = list(H_from_Rt(pred_rot[idx], pred_trans[idx]).tolist())
            
            if pose_scores[idx] >= pose_score_thresh:
                filtered_detections.append(det)
        
        return filtered_detections
    
    

    def visualize(self, rgb: np.ndarray, estimated_poses, camera_info: dict, visualize_all=False):
        labels = list(set([pred["label"] for pred in estimated_poses]))
        
        img = rgb.copy()
        for label in labels:
            H_list = [np.array(pred["c_H_obj"]) for pred in estimated_poses if pred["label"]==label]
            scores = [pred["score"] for pred in estimated_poses if pred["label"]==label]    
            
            R_list = [H[:3, :3] for H in H_list]
            t_list = [H[:3, 3]*1000 for H in H_list] # Convert to mm again just for visualization
        
            K = [np.array(camera_info['camera_matrix']).reshape(3, 3) for _ in range(len(H_list))]
        
            pc = self.objects_data[label]["mesh"]
            color = label_to_color(label)

            if not visualize_all:
                R_list = [R_list[np.argmax(scores)]]
                t_list = [t_list[np.argmax(scores)]]
                    
            img = draw_detections(img, R_list, t_list, pc, K, color=color)
            
        return img
