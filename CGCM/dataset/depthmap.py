import os
import cv2
import torch
import numpy as np
from torchvision.transforms import Compose
from tqdm import tqdm

midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid") 
midas.eval()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
midas.to(device)

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform

def process_image(img_path, output_dir):
    """Process a single image and save its depth map"""
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

   
    depth_min, depth_max = depth_map.min(), depth_map.max()
    depth_vis = (255 * (depth_map - depth_min) / (depth_max - depth_min)).astype("uint8")

    # Save with same filename in output directory
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(output_dir, f"{base_name}.png")
    cv2.imwrite(save_path, depth_vis)


def process_directory(input_dir, output_dir="depthmaps"):
    """Process all images in a directory"""
    os.makedirs(output_dir, exist_ok=True)
    exts = (".jpg", ".jpeg", ".png", ".bmp")

    files = [f for f in os.listdir(input_dir) if f.lower().endswith(exts)]

    for f in tqdm(files, desc="Processing images"):
        process_image(os.path.join(input_dir, f), output_dir)


if __name__ == "__main__":
    INPUT_DIRS = ['train/rgb', 'test/rgb']
    OUTPUT_DIRS = ['train/depth_maps', 'test/depth_maps']

    for input_dir, output_dir in zip(INPUT_DIRS, OUTPUT_DIRS):
        os.makedirs(output_dir, exist_ok=True)
        process_directory(input_dir, output_dir)
