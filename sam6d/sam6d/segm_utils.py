from PIL import Image
import cv2
import numpy as np
import os
import sys
import yaml
from typing import Any, Dict, Generator, ItemsView, List, Tuple
from ope.paths import SAM6D_DIR
from ope.utils import mkcool
from skimage.feature import canny
from skimage.morphology import binary_dilation

from sam6d.pose_utils import label_to_color
    
    
def rle_to_mask(rle: Dict[str, Any]) -> np.ndarray:
    """Compute a binary mask from an uncompressed RLE."""
    h, w = rle["size"]
    mask = np.empty(h * w, dtype=bool)
    idx = 0
    parity = False
    for count in rle["counts"]:
        mask[idx : idx + count] = parity
        idx += count
        parity ^= True
    mask = mask.reshape(w, h)
    return mask.transpose()  # Put in C order

def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """Convert a cv2 image (numpy array) to a PIL image."""
    
    # If already a PIL Image, return it
    if isinstance(image, Image.Image):
        return image
    
    # Ensure image is a numpy array
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy array or PIL Image, got {type(image)}")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image)

def label2prompt(label:str) -> str:
    """Convert a label to a text prompt using the provided mapping."""
    with(open(os.path.join(SAM6D_DIR, "config", "label2prompt_map.yaml"), "r")) as f:
        label2prompt_map = yaml.safe_load(f)
        
    if label in label2prompt_map:
        return label2prompt_map[label]
    if "reconstructed_" in label:
        # example label: "reconstructed_tomato_can_sam3d"
        label = label.replace("reconstructed_", "")
        split_label = label.split("_")
        final_label = " ".join(split_label[:-1])  # Remove the last part (e.g., "sam3d")
        if "n0" in label:
            # example label: "reconstructed_tomato_can_n01"
            label = final_label.replace(" ", "_")
            split_label = label.split("_")
            final_label = " ".join(split_label[:-1])  # Remove the last part (e.g., "_n01")
            return final_label
        return final_label
    
    if "n0" in label:
        # example label: "tomato_can_n01"
        split_label = label.split("_")
        final_label = " ".join(split_label[:-1])  # Remove the last part (e.g., "_n01")
        return final_label
    
    else:
        return label
    
    
def segm_vis(rgb, mask, img, label=""):
        alpha = 0.33
        edge = canny(mask)
        edge = binary_dilation(edge, np.ones((2, 2)))

        if label == "":
            print(f"{mkcool('Warning')}: No label info in detection, skip visualization!")
            r, g, b = 255, 0, 0
        else:
            r, g, b = label_to_color(label)

        img[mask, 0] = alpha*r + (1 - alpha)*rgb[mask, 0]
        img[mask, 1] = alpha*g + (1 - alpha)*rgb[mask, 1]
        img[mask, 2] = alpha*b + (1 - alpha)*rgb[mask, 2]
        img[edge, :] = 255

        return img
