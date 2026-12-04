import sys
from typing import Any, Dict, List, Optional, Tuple
import torch
import numpy as np
from sam6d.segm_utils import cv2_to_pil
import os

from ope.paths import SAM6D_DIR, fake_cwd
from ope.utils import mkcool
    
LOCAL_DATA_DIR = os.path.join(SAM6D_DIR, "local_data")
SAM3_DIR = os.path.join(SAM6D_DIR, "sam3")
print(SAM3_DIR)
        
class SAM3_interface():
    def __init__(self, checkpoint_path: str, device: torch.device = None):
        
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.text_prompt = ""
        
        print(f"=> Initializing SAM3 Interface.")
        
        self._init_segm_model()
        
    def _init_segm_model(self):
        
        with fake_cwd(SAM3_DIR):
            if SAM3_DIR not in sys.path:
                sys.path.insert(0, SAM3_DIR)
                
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            
            if not os.path.isfile(self.checkpoint_path):
                raise FileNotFoundError(f"SAM3 weights not found: {self.checkpoint_path}. "
                                        "They require access approval on Hugging Face: see README.md, Quick start.")
            model = build_sam3_image_model(checkpoint_path=self.checkpoint_path)
            self.processor = Sam3Processor(model)
    
    def forward(self, image, text_prompt: str) -> List[Dict[str, Any]]:
        
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if isinstance(image, np.ndarray):
                # SAM3 doesn’t work well with cv2 images.
                image = cv2_to_pil(image)
                
            inference_state = self.processor.set_image(image)
            # Prompt the model with text
            output = self.processor.set_text_prompt(state=inference_state, prompt=text_prompt)
            
            # Get the masks, bounding boxes, and scores
            return output["masks"].float(), output["boxes"].float(), output["scores"].float()
    
    def load_text_prompt(self, text_prompt: str):
        self.text_prompt = text_prompt
    
    def generate_masks(self, image) -> List[Dict[str, Any]]:
        if self.text_prompt == "":
            raise ValueError("Text prompt is empty. Please set a text prompt before generating masks.")
        
        masks, boxes, scores = self.forward(image, self.text_prompt)
        
        mask_data = {
            "masks": masks,
            "boxes": boxes,
            "scores": scores,
        }
        
        # Format expected by the SAM-6D detections: float masks of shape (N, H, W)
        mask_data["masks"] = mask_data["masks"].squeeze(1)
        mask_data["masks"] = mask_data["masks"].float()
        
        print(f"Generated {mask_data['masks'].shape} masks for text prompt: '{self.text_prompt}'")
        return mask_data