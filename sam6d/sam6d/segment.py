#!/usr/bin/env python

import os, sys
import numpy as np
import torch
from PIL import Image
import logging
import os, sys

# set level logging
logging.basicConfig(level=logging.INFO)
import logging
import trimesh
import numpy as np
import argparse
import glob
from omegaconf import OmegaConf
import torchvision.transforms as T
from skimage.feature import canny
from skimage.morphology import binary_dilation

# is project tools available?
from ope.paths import SAM6D_DIR, CAD_DIR
from ope.utils import dotdict
from ope.utils import mkcool

from sam6d.segm_utils import label2prompt, segm_vis, rle_to_mask

SEGMENTATION_DIR = os.path.join(SAM6D_DIR,  "SAM-6D", "SAM-6D", "Instance_Segmentation_Model")
SAM3_DIR = os.path.join(SAM6D_DIR, "sam3")

POSE_CONFIG_DIR = os.path.join(SAM6D_DIR, "SAM-6D", "SAM-6D", "Pose_Estimation_Model") 
LOCAL_CONFIG_DIR = os.path.join(SAM6D_DIR, "config")
LOCAL_DATA_DIR = os.path.join(SAM6D_DIR, "local_data")


# print the path of utils folder
from utils.poses.pose_utils import get_obj_poses_from_template_level, load_index_level_in_level2
from utils.bbox_utils import CropResizePad
from model.utils import Detections, convert_npz_to_json
from model.loss import Similarity
from utils.inout import load_json, save_json_bop23
import yaml

inv_rgb_transform = T.Compose(
        [
            T.Normalize(
                mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
            ),
        ]
    )

class Detector():
    def __init__(self, segmentor_model_name:str, label:str):

        self.objects_data = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._init_segm_model(segmentor_model_name, label)

    def _init_segm_model(self, segmentor_model_name:str, label:str):
        from model.detector import Instance_Segmentation_Model
        config = yaml.safe_load(open(os.path.join(LOCAL_CONFIG_DIR, "Instance_Segmentation_Model.yaml"), "r"))
        
        ############## Segmentation Model
        if segmentor_model_name == "sam3":
            segm_config = config[segmentor_model_name]
            from sam6d.sam3_interface import SAM3_interface
            segmentor_model = SAM3_interface(checkpoint_path=os.path.join(SAM6D_DIR, segm_config["checkpoint_path"]),
                                             device=self.device)
        else:
            raise ValueError("The segmentor_model {} is not supported now!".format(segmentor_model_name))

        ############## Descriptor Model
        from model.dinov2 import CustomDINOv2
        descriptor_model_config = config["dino_v2"]
        descriptor_model = CustomDINOv2(
            model_name = descriptor_model_config["model_name"],
            token_name = descriptor_model_config["token_name"],
            image_size = descriptor_model_config["image_size"],
            chunk_size = descriptor_model_config["chunk_size"],
            descriptor_width_size = descriptor_model_config["descriptor_width_size"],
            checkpoint_dir = descriptor_model_config["checkpoint_dir"],
            patch_size = descriptor_model_config["patch_size"],
            validpatch_thresh = descriptor_model_config["validpatch_thresh"],
        )

        ############## Loss
        loss_metric_config = config["instance_segmentation_model"]["matching_config"]["metric"]
        from model.loss import PairwiseSimilarity
        loss = PairwiseSimilarity(metric = loss_metric_config["metric"], chunk_size = loss_metric_config["chunk_size"])
        matching_config = dotdict(config["instance_segmentation_model"]["matching_config"])
        matching_config.metric = loss

        ############## ISM model
        ISM_config = config["instance_segmentation_model"]
        
        self.model = Instance_Segmentation_Model(
            segmentor_model = segmentor_model,
            descriptor_model = descriptor_model,
            onboarding_config = dotdict(ISM_config["onboarding_config"]),
            matching_config = matching_config, 
            post_processing_config = dotdict(ISM_config["post_processing_config"]),
            log_interval = ISM_config["log_interval"],
            log_dir = ISM_config["log_dir"],
            visible_thred = ISM_config["visible_thred"],
            pointcloud_sample_num = ISM_config["pointcloud_sample_num"],
        )

        self.model.descriptor_model.model = self.model.descriptor_model.model.to(self.device)
        self.model.descriptor_model.model.device = self.device
        logging.info(f"Moving models to {self.device} done!")

        self.cfg = yaml.safe_load(open(os.path.join(POSE_CONFIG_DIR, "config", "base.yaml"), "r"))


    def _batch_input_data(self, depth, camera_info):
        batch = {}

        batch["depth"] = torch.from_numpy(depth.astype(np.int32)).unsqueeze(0).to(self.device)
        batch["cam_intrinsic"] = torch.from_numpy(np.array(camera_info["camera_matrix"])).unsqueeze(0).to(self.device)
        batch['depth_scale'] = torch.from_numpy(np.array(camera_info["depth_scale"])).unsqueeze(0).to(self.device)
        return batch
    
    def _load_objects_data(self, label:str):
        # Load templates for labels that are not already loaded
        # Load the mesh of the object
        CAD_PATH = os.path.join(CAD_DIR, f"{label}/{label}.ply")
        
        if not os.path.exists(CAD_PATH):
            raise FileNotFoundError(f"CAD model path {CAD_PATH} does not exist!")
        
        template_dir = os.path.join(LOCAL_DATA_DIR, 'templates', label)
    
        for i in range(self.cfg["test_dataset"]["n_template_view"]):
            if not (os.path.exists(os.path.join(template_dir, "rgb_" + str(i) + ".png"))
                and os.path.exists(os.path.join(template_dir, "mask_" + str(i) + ".png"))
                and os.path.exists(os.path.join(template_dir, "xyz_" + str(i) + ".npy"))
            ):
                raise FileExistsError("Template files for object class {} not found in {}".format(label, template_dir))
        
        # Load the template data for this object class
        num_templates = len(glob.glob(f"{template_dir}/*.npy"))
        boxes, masks, templates = [], [], []
        for idx in range(num_templates):
            image = Image.open(os.path.join(template_dir, 'rgb_'+str(idx)+'.png'))
            mask = Image.open(os.path.join(template_dir, 'mask_'+str(idx)+'.png'))
            boxes.append(mask.getbbox())

            image = torch.from_numpy(np.array(image.convert("RGB")) / 255).float()
            mask = torch.from_numpy(np.array(mask.convert("L")) / 255).float()
            image = image * mask[:, :, None]
            templates.append(image)
            masks.append(mask.unsqueeze(-1))
            
        templates = torch.stack(templates).permute(0, 3, 1, 2)
        masks = torch.stack(masks).permute(0, 3, 1, 2)
        boxes = torch.tensor(np.array(boxes))
        
        processing_config = OmegaConf.create(
            {
                "image_size": 224,
            }
        )
        proposal_processor = CropResizePad(processing_config.image_size)
        templates = proposal_processor(images=templates, boxes=boxes).to(self.device)
        masks_cropped = proposal_processor(images=masks, boxes=boxes).to(self.device)

        ref_data = {}
        ref_data["label"] = label
        ref_data["descriptors"] = self.model.descriptor_model.compute_features(
                        templates, token_name="x_norm_clstoken"
                    ).unsqueeze(0).data
        ref_data["appe_descriptors"] = self.model.descriptor_model.compute_masked_patch_feature(
                        templates, masks_cropped[:, 0, :, :]
                    ).unsqueeze(0).data
        
        template_poses = get_obj_poses_from_template_level(level=2, pose_distribution="all")
        template_poses[:, :3, 3] *= 0.4
        poses = torch.tensor(template_poses).to(torch.float32).to(self.device)
        ref_data["poses"] =  poses[load_index_level_in_level2(0, "all"), :, :]
            
        ref_data["pointcloud"] = torch.tensor(trimesh.load_mesh(CAD_PATH).sample(2048).astype(np.float32) / 1000.0).unsqueeze(0).data.to(self.device)
        
        return ref_data
        
    def load_objects_data(self, labels:list[str]):
        """ Load templates for all target object classes. """

        for label in labels:
            # Check if the object data is already loaded
            if label not in self.objects_data.keys():
                ref_data = self._load_objects_data(label)
                self.objects_data[label] = ref_data
                self.model.ref_data = ref_data
        
    def run_segm_infer(self, label, rgb, depth, camera_info, segmentation_thresh, run_cnos_model=True, verbose=False):
                
        # load label prompt to segmentor if required, e.g. SAM3 
        if hasattr(self.model.segmentor_model, "text_prompt"):
            self.model.segmentor_model.text_prompt = label2prompt(label)
            
        # run inference
        detections = self.model.segmentor_model.generate_masks(np.array(rgb))
        if detections['masks'].shape[0] == 0:
            if verbose: print("No masks generated by the segmentor.")
            return []
        
        detections = Detections(detections)
        
        # The CNOS model checks whether the detection mask is consistent with the object geometry.
        if run_cnos_model == False:            
            if not hasattr(detections, "scores"):
                detections.add_attribute("scores", torch.ones(len(detections.masks)))
            return self.pack_response(detections, label, segmentation_thresh, verbose=verbose)
            
        # load object data if not loaded
        if hasattr(self.model, "ref_data") == False or self.model.ref_data["label"] != label:
            if label not in self.objects_data:
                self.load_objects_data([label])
                
            self.model.ref_data = self.objects_data[label]
        
        query_decriptors, query_appe_descriptors = self.model.descriptor_model.forward(np.array(rgb), detections)

        # matching descriptors
        (
            idx_selected_proposals,
            pred_idx_objects,
            semantic_score,
            best_template,
        ) = self.model.compute_semantic_score(query_decriptors)

        # update detections
        detections.filter(idx_selected_proposals)
        query_appe_descriptors = query_appe_descriptors[idx_selected_proposals, :]

        # compute the appearance score
        appe_scores, ref_aux_descriptor= self.model.compute_appearance_score(best_template, pred_idx_objects, query_appe_descriptors)

        # compute the geometric score
        batch = self._batch_input_data(depth, camera_info)    
        detections.masks = detections.masks.reshape(-1, rgb.shape[0], rgb.shape[1])

        # if detections.masks.shape[0] <= 1: # Length equal to 1 means no detections
        #     if verbose:
        #         print("No Object Detected in Segmentation")
        #     return []
        
        image_uv = self.model.project_template_to_image(best_template, pred_idx_objects, batch, detections.masks)

        geometric_score, visible_ratio = self.model.compute_geometric_score(
            image_uv, detections, query_appe_descriptors, ref_aux_descriptor, visible_thred=self.model.visible_thred
            )

        # final score
        final_score = (semantic_score + appe_scores + geometric_score*visible_ratio) / (1 + 1 + visible_ratio)
        
        if hasattr(detections, "scores"):
            detections.scores = final_score
        else:
            detections.add_attribute("scores", final_score)
        
        return self.pack_response(detections, label, segmentation_thresh, verbose=verbose)
    
    
    def pack_response(self, detections, label, segmentation_thresh, verbose=False):
        
        detections.add_attribute("object_ids", torch.zeros_like(detections.scores))  
        detections.to_numpy()
        
        idx_to_keep = []
        for i in range(len(detections.scores)):
            if verbose: print(f"Score for detection {i}: {detections.scores[i]}")
            if detections.scores[i] >= segmentation_thresh:
                idx_to_keep.append(i)

        # filter out low score detections
        detections.filter(idx_to_keep)
        if len(detections) == 0:
            if verbose:
                print("All objects were filtered out after score thresholding.")
            return []
        
        os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
        save_path = f"{LOCAL_DATA_DIR}/detection_ism"
        detections.save_to_file(0, 0, 0, save_path, "Custom", return_results=False)
        
        detections.add_attribute("labels", [label]*len(detections.masks))
        
        detections = convert_npz_to_json(idx=0, list_npz_paths=[save_path+".npz"])
        save_json_bop23(save_path+".json", detections)
        for det in detections:
            det["label"] = label
        
        if verbose:
            print(f"Segmentation Done! {len(detections)} instances detected!")
        
        return detections
            
    def visualize(self, rgb, dets_per_label, visualize_all=False):
        dets = []
                
        for obj_dets in dets_per_label: # detections divided by label
            best_score = 0.
            for det in obj_dets:
                if visualize_all:
                    dets.append(det)

                else: # if not visualize all, only keep the best detection per label
                    if best_score < det['score']:
                        best_score = det['score']
                        best_det = det
                        dets.append(best_det) 
                
        img = rgb.copy()
        for det in dets:
            if "label" not in det:
                label = ""
            else:
                label = det["label"]
            mask = rle_to_mask(det['segmentation'])
            img = segm_vis(rgb, mask, img, label)
            
        return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--segmentor_model", default='sam3', help="The segmentor model in ISM")
    parser.add_argument("--output_dir", nargs="?", help="Path to root directory of the output")
    parser.add_argument("--cad_path", nargs="?", help="Path to models(mm)")
    parser.add_argument("--rgb_path", nargs="?", help="Path to RGB image")
    parser.add_argument("--depth_path", nargs="?", help="Path to Depth image(mm)")
    parser.add_argument("--cam_path", nargs="?", help="Path to camera information")
    parser.add_argument("--stability_score_thresh", default=0.97, type=float, help="stability_score_thresh of SAM")
    args = parser.parse_args()
    os.makedirs(f"{args.output_dir}/sam6d_results", exist_ok=True)

    run_inference(
        args.segmentor_model, args.output_dir, args.cad_path, args.rgb_path, args.depth_path, args.cam_path, 
        stability_score_thresh=args.stability_score_thresh,
    )