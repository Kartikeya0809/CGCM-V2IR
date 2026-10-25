import os
import sys
import cv2
import lpips
import argparse
import torch
from tqdm import tqdm
from PIL import Image
import numpy as np
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms
from skimage.metrics import peak_signal_noise_ratio 

torch.cuda.empty_cache()
torch.manual_seed(0)
torch.cuda.manual_seed(0)


def calculate_lpips(real_image, sampled_image, model, img_transform):
    real_tensor = img_transform(real_image).unsqueeze(0).to(device)
    sampled_tensor = img_transform(sampled_image).unsqueeze(0).to(device)
    with torch.no_grad():
        score = model(real_tensor, sampled_tensor)
    return score.item()

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(img1, img2):

    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1, img2))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')
        
def calculate_psnr(img1, img2):
    return peak_signal_noise_ratio(img1, img2, data_range=255)

def calculate_fid(real_paths, fake_paths, device="cuda"):
    # Torchmetrics expects images in uint8 [0,255] format (N,3,H,W)
    transform = transforms.Compose([
        transforms.Resize((299, 299)),   # Inception-v3 standard input size
        transforms.ToTensor(),           # [0,1] float32
        transforms.Lambda(lambda x: (x * 255).to(torch.uint8))  # -> uint8 [0,255]
    ])

    fid = FrechetInceptionDistance(feature=2048).to(device)
    fid.reset()

    # Process real images
    for path in real_paths:
        img = Image.open(path).convert("RGB")
        crop = min(img.size[0], img.size[1])
        h,w = img.size[1], img.size[0]
        img = img.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        img = img.resize((256, 256), Image.BICUBIC)
        img_tensor = transform(img).unsqueeze(0).to(device)  # add batch dim
        fid.update(img_tensor, real=True)

    # Process sampled_images
    for path in fake_paths:
        img = Image.open(path).convert("RGB").resize((256, 256))
        img_tensor = transform(img).unsqueeze(0).to(device)
        fid.update(img_tensor, real=False)

    # Compute and return FID
    score = fid.compute().item()
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation script for image metrics")
    parser.add_argument("--gen_path", type=str, required=True, help="Path to the generated samples")
    parser.add_argument("--gt_path", type=str, required=True, help="Path to the ground truth IR samples")
    parser.add_argument("--gpu", type=str, default="0", help="GPU id to use (e.g. '0', '1') or 'cpu'")

    args = parser.parse_args()

    if args.gpu.lower() == "cpu":
        device = torch.device("cpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")


    GENERATIONS_DIR = args.gen_path
    GROUND_TRUTH_DIR = args.gt_path
    TEST_IMAGES = sorted(os.listdir(GROUND_TRUTH_DIR))
    SAMPLED_IMAGES = sorted(os.listdir(GENERATIONS_DIR))

    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()

    lpips_transform = transforms.Compose([
            transforms.ToTensor(),  
            transforms.Normalize(mean=[0.5], std=[0.5]) 
        ])

    lpips_scores = []
    psnr_scores = []
    ssim_scores = []

    for real_ir, gen_ir in tqdm(zip(TEST_IMAGES, SAMPLED_IMAGES), leave=False, desc="Calculating SSIM, PSNR, LPIPS"):
        real_ir_dir = os.path.join(GROUND_TRUTH_DIR, real_ir)
        gen_ir_dir = os.path.join(GENERATIONS_DIR, gen_ir)

        real = Image.open(real_ir_dir).convert('L')
        crop = min(real.size[0], real.size[1])
        h,w = real.size[1], real.size[0]
        real = real.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        
        
        real_image = real.resize((256, 256), Image.BICUBIC)
        gen_image = Image.open(gen_ir_dir).convert('L').resize((256, 256), Image.BICUBIC)

        gen_np = np.array(gen_image)
        real_np = np.array(real_image)

        lpips_scores.append(calculate_lpips(real_image, gen_image, lpips_model, lpips_transform))
        psnr_scores.append(calculate_psnr(real_np, gen_np))
        ssim_scores.append(calculate_ssim(real_np, gen_np))

    lpips_value = np.mean(lpips_scores)
    psnr_value = np.mean(psnr_scores)
    ssim_value = np.mean(ssim_scores)

    fid_value = calculate_fid(
        [os.path.join(GROUND_TRUTH_DIR, f) for f in TEST_IMAGES],
        [os.path.join(GENERATIONS_DIR, f) for f in SAMPLED_IMAGES],
        device=device
    )
    print(f"\nMetrics:\nLPIPS: {lpips_value:.4f}\nPSNR: {psnr_value:.4f}\nSSIM: {ssim_value:.4f}\nFID: {fid_value:.4f}\n")


