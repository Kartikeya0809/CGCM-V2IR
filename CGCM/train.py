import argparse
import os

from sgcm.script import run as run_sgcm
from cgcm.script import run as run_cgcm
from reduced_cgcm.script import run as run_reduced_cgcm
from cgcm_tfmr.script import run as run_cgcm_tfmr
from unet_tfmr.script import run as run_unet_tfmr
from cgcm_depthmap.script import run as run_cgcm_depthmap
from dual_decoder.script import run as run_dual_decoder
from rgb_only.script import run as run_rgb_only
from rgb_with_distill.script import run as run_rgb_distill

MODEL_RUNNERS = {
    "sgcm": run_sgcm,
    "cgcm": run_cgcm,
    "reduced_cgcm": run_reduced_cgcm,
    "cgcm_tfmr": run_cgcm_tfmr,
    "unet_tfmr" :run_unet_tfmr,
    "cgcm_depthmap": run_cgcm_depthmap,
    "dual_decoder": run_dual_decoder,
    "rgb_only": run_rgb_only,
    "rgb_with_distill": run_rgb_distill,
}

def main():
    parser = argparse.ArgumentParser(description="Train SGCM Model and other variants.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset root directory")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--logs_dir", type=str, default="logs", help="Directory to save logs")

    parser.add_argument("--model", type=str, choices=["sgcm", "dual_decoder", "rgb_only", "rgb_with_distill", "cgcm", "reduced_cgcm", "cgcm_tfmr", "cgcm_depthmap", "unet_tfmr"], required=True, help="Model variant to train")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--max_steps", type=int, default=200000, help="Number of training steps")
    parser.add_argument("--save_every_n_steps", type=int, default=5000, help="Frequency of saving checkpoints in steps")
    
    # continue training from a checkpoint
    parser.add_argument("--ckpt_path", type=str, default=None, help="Path to checkpoint to continue training from")  

    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)
    print("-" * 50)
    print(f"Training {args.model} model on dataset at {args.dataset}")
    print(f"Checkpoints will be saved to {args.ckpt_dir}")
    print(f"Logs will be saved to {args.logs_dir}")
    print(f"Batch size: {args.batch_size}, Max steps: {args.max_steps}")
    if args.ckpt_path:
        print(f"Continuing training from checkpoint: {args.ckpt_path}")
    print("-" * 50)

    MODEL_RUNNERS[args.model](
        dataset_root=args.dataset,
        ckpt_dir=args.ckpt_dir,
        logs_dir=args.logs_dir,
        batch_size=args.batch_size,
        save_every_n_steps=args.save_every_n_steps,
        max_steps=args.max_steps,
        ckpt_path=args.ckpt_path,
    )

if __name__ == "__main__":
    main()
        

