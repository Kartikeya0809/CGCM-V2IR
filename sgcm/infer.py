import os
import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F
import torchvision.transforms as T
from torchvision.transforms import functional as TF
from sgcm.utils import model_forward_wrapper, pad_dims_like
from sgcm.script import SGCMModel, UNetConfig
from tqdm import tqdm
import argparse

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

SIGMAS = [80.0, 40.0, 20.0, 10.0, 5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125]

def ConsistencySampler(model, y, v, segmask, depthMap, thermalgen_img, noise_levels, clip_denoised = False, sigma_min = 0.002, sigma_data = 0.5):
    x_ir = y
    x_ir = x_ir + noise_levels[0] * torch.randn_like(x_ir)

    x_rgb = torch.cat([v, segmask, depthMap, thermalgen_img], dim=1)
    # print(f"Shape of x_rgb: {x_rgb.shape}")
    batch_size = x_ir.shape[0]

    # creates a 1D tensor of size (batch_size,) where every entry is set to sigmas[0].
    curr_noise_level = torch.full((batch_size,), noise_levels[0], dtype=x_ir.dtype, device=x_ir.device)

    ir_sampled = model_forward_wrapper(
        model= model,
        x=x_ir,
        sigma=curr_noise_level,
        v=x_rgb,
        sigma_data=sigma_data,
        sigma_min=sigma_min
    )
    # print(f"Shape of ir_sampled: {ir_sampled.shape}\n")

    if clip_denoised:
        ir_sampled = ir_sampled.clamp(min=-1.0, max=1.0)

    for i in range(1, len(noise_levels)):
        next_noise_level = torch.full((batch_size,), noise_levels[i], dtype=x_ir.dtype, device=x_ir.device)
        ir_sampled = ir_sampled + pad_dims_like((next_noise_level**2 - sigma_min**2) ** 0.5, ir_sampled) * torch.randn_like(ir_sampled)

        ir_sampled = model_forward_wrapper(
            model=model,
            x=ir_sampled,
            sigma=next_noise_level,
            v=x_rgb,
            sigma_data=sigma_data,
            sigma_min=sigma_min
        )

        if clip_denoised:
            ir_sampled = ir_sampled.clamp(min=-1.0, max=1.0)

    return ir_sampled

def normalize_image(img):
    img_min = img.min()
    img_max = img.max()
    if img_max - img_min < 1e-8: 
        return np.zeros_like(img)
    return (img - img_min) / (img_max - img_min)

transform = T.Compose([
    # Input: PIL Image (values 0–255 per pixel)
    T.Resize((256, 256)), # resizes PIL image to size 256x256
    T.ToTensor(), # converted to pytorch tensor --> pixel values normalized to [0,1] --> Shape (C, H, W)
    T.Lambda(lambda x: (x * 2) - 1), # converts pixel values to [-1,1]
])

def getModel(path):
    model_ = SGCMModel(UNetConfig(in_channels = 7, ir_out_channels=1))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"]

    state_dict_copy = state_dict.copy()

    for k, v in state_dict_copy.items():
        if "ema_model." not in k:
            new_key = k.replace("model.", "")
            state_dict[new_key] = v
        del state_dict[k]

    load_info = model_.load_state_dict(state_dict)

    model_ = model_.to(device).eval()
    return model_

def find_image(base_dir, filename):
    name, _ = os.path.splitext(filename)
    for ext in (".jpg", ".png"):
        path = os.path.join(base_dir, name + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"File not found for {filename} in {base_dir}")

def process_checkpoint(ckpt, args):
    ckpt_step = ckpt.split("=")[2].split(".")[0]
    GEN_FOLDER = os.path.join(args.output_dir, f"ckpt_{ckpt_step}")
    os.makedirs(GEN_FOLDER, exist_ok=True)

    model = getModel(ckpt)

    VISIBLE_FOLDER = f"{args.dataset_root}/test/rgb"
    INFRARED_FOLDER = f"{args.dataset_root}/test/ir"
    SEMANTIC_MASK_FOLDER = f"{args.dataset_root}/test/segmentation_masks"
    DEPTH_MAP_FOLDER = f"{args.dataset_root}/test/depth_maps"
    THERMALGEN_OUTPUT_FOLDER = f"{args.dataset_root}/test/sota_outputs"
    TO_GEN = args.max_images if args.max_images > 0 else float('inf')

    for index, image_name in tqdm(enumerate(os.listdir(VISIBLE_FOLDER)), desc=f"Processing images for checkpoint {ckpt_step}", unit="image"):
        rgb_img_path = find_image(VISIBLE_FOLDER, image_name) 
        ir_img_path = find_image(INFRARED_FOLDER, image_name)
        mask_path = find_image(SEMANTIC_MASK_FOLDER, image_name)
        depthmap_path = find_image(DEPTH_MAP_FOLDER, image_name)
        thermalGen_path = find_image(THERMALGEN_OUTPUT_FOLDER, image_name)
        #skip if infrared image not found
        if not os.path.exists(ir_img_path):
            print(f"[SKIPPED] Infrared image not found: {ir_img_path}")
            continue

        try: 
            rgb_img = Image.open(rgb_img_path).convert("RGB") # (1024, 768) | Dtype: ('R', 'G', 'B')
            ir_img = Image.open(ir_img_path).convert("L") # (1024, 768) | Dtype: ('L',)
            segmask = Image.open(mask_path).convert("L") # (1024, 768) | Dtype: ('L',)
            depthmap = Image.open(depthmap_path).convert("L") #(1024, 768) | Dtype: ('L',)
            thermalGen_img = Image.open(thermalGen_path).convert("L")
        
        except Exception as e:
            print(f"[ERROR] Failed to process {image_name}: {e}")

        crop = min(ir_img.size[0], ir_img.size[1])
        w, h = ir_img.size[0], ir_img.size[1]
        ir_img = ir_img.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        rgb_img = rgb_img.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        segmask = segmask.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))
        depthmap = depthmap.crop(((w - crop) // 2, (h - crop) // 2, (w + crop) // 2, (h + crop) // 2))

        x_rgb = transform(rgb_img).unsqueeze(0).to(device) #(1, 3, 256, 256) torch.float32
        x_ir = transform(ir_img).unsqueeze(0).to(device) #(1, 1, 256, 256) torch.float32
        mask = transform(segmask).unsqueeze(0).to(device) #(1, 1, 256, 256) torch.float32
        depthmap = transform(depthmap).unsqueeze(0).to(device) #(1, 1, 256, 256) torch.float32
        thermalGen_img = transform(thermalGen_img).unsqueeze(0).to(device) #(1, 1, 256, 256) torch.float32
        
        try:
            # Generate the infrared image using consistency sampling
            with torch.no_grad():
                sampled_ir = ConsistencySampler(
                    model=model,
                    y=x_ir,
                    v=x_rgb,
                    segmask=mask,
                    depthMap=depthmap,
                    thermalgen_img=thermalGen_img,
                    noise_levels=SIGMAS,
                    clip_denoised=True,

                )
        except Exception as e:
            print(f"Error during model inference: {e}, skipping {image_name}")
            continue
        
        generated_ir_image = sampled_ir.squeeze(0).cpu() 
        generated_ir_image = ((generated_ir_image + 1) / 2).clamp(0, 1)
        generated_ir_image = (generated_ir_image.numpy() * 255).astype(np.uint8)

        if generated_ir_image.shape[0] == 1:
            generated_ir_image = generated_ir_image[0]  # (256, 256)
        else:
            generated_ir_image = np.transpose(generated_ir_image, (1, 2, 0))  # (H, W, C)

        # Convert to PIL and save
        generated_ir_image = Image.fromarray(generated_ir_image)
        out_path = os.path.join(GEN_FOLDER, f"{os.path.splitext(image_name)[0]}.png")
        generated_ir_image.save(out_path)
        
        TO_GEN -= 1
        if TO_GEN == 0:
            break


def generate(args):

    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.ckpt_path is not None:
        process_checkpoint(args.ckpt_path, args)
    else:
        ckpts = [os.path.join(args.checkpoint_dir, f) for f in os.listdir(args.checkpoint_dir) 
               if f.endswith(".ckpt") and "epoch" in f]
        ckpts = sorted(ckpts, key=lambda x: int(x.split("epoch=")[1].split("-")[0]) if "epoch=" in x else float("inf"))
        for ckpt in ckpts:
            process_checkpoint(ckpt, args)

