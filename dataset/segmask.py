from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import os
import cv2
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch

sam = sam_model_registry["vit_b"](checkpoint="sam_vit_b_01ec64.pth")  
sam = sam.to(device="cuda:0")
sam.eval()
mask_generator = SamAutomaticMaskGenerator(sam)

SOURCE_DIRS = ['train/rgb', 'test/rgb']
DEST_DIR = ['train/segmentation_masks', 'test/segmentation_masks']

for src_images, dest_dir in zip(SOURCE_DIRS, DEST_DIR):
    os.makedirs(dest_dir, exist_ok=True)

    for img in tqdm(os.listdir(src_images), desc = f"Generating masks for {src_images}"):
        image_path = os.path.join(src_images, img)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            masks = mask_generator.generate(image)
        
        H, W, _ = image.shape
        combined_mask = np.zeros((H, W), dtype=np.uint8)
        for mask in masks:
            combined_mask = combined_mask | (mask['segmentation'].astype(np.uint8))

        combined_mask *= 255
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(dest_dir, f"{image_name}.png"), combined_mask)

