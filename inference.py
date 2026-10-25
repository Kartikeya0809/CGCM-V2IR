import argparse

from sgcm.infer import generate as generate_sgcm
from cgcm.infer import generate as generate_cgcm
from reduced_cgcm.infer import generate as generate_reduced_cgcm
from cgcm_tfmr.infer import generate as generate_cgcm_tfmr
from unet_tfmr.infer import generate as generate_unet_tfmr
from cgcm_depthmap.infer import generate as generate_cgcm_depthmap
from dual_decoder.infer import generate as generate_dual_decoder
from rgb_only.infer import generate as generate_rgb_only
from rgb_with_distill.infer import generate as generate_rgb_with_distill

GENERATORS = {
    "sgcm": generate_sgcm,
    "cgcm": generate_cgcm,
    "reduced_cgcm": generate_reduced_cgcm,
    "cgcm_tfmr": generate_cgcm_tfmr,
    "unet_tfmr": generate_unet_tfmr,
    "cgcm_depthmap": generate_cgcm_depthmap,
    "dual_decoder": generate_dual_decoder,
    "rgb_only": generate_rgb_only,
    "rgb_with_distill": generate_rgb_with_distill,
}


def main():
    parser = argparse.ArgumentParser(description="Performing Inference")

    parser.add_argument("--model", required=True, choices=list(GENERATORS.keys()), help="Which model to run")
    parser.add_argument("--dataset_root", required=True, help="Dataset root directory")
    parser.add_argument("--checkpoint_dir", required=True, help="Checkpoint directory")
    parser.add_argument("--output_dir", default="generations", help="Output directory")
    parser.add_argument("--ckpt_path", default=None, help="Specific checkpoint path")
    parser.add_argument("--max_images", type=int, default=-1, help="Max images to process")

    args = parser.parse_args()
    GENERATORS[args.model](args)


if __name__ == "__main__":
    main()
