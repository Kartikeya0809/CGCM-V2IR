#!/bin/bash

# ------------------------------
# Configuration
# ------------------------------
DATASET_DIR="./datasets"
CHECKPOINT_DIR="./checkpoints"
LOG_DIR="./logs"

MODEL_TYPE="cgcm"          # see README for all model options
BATCH_SIZE=1
MAX_STEPS=10
SAVE_EVERY=2
CKPT_PATH=""               # leave empty to start from scratch

# ------------------------------
# Run Training
# ------------------------------
python train.py \
  --dataset "${DATASET_DIR}" \
  --ckpt_dir "${CHECKPOINT_DIR}" \
  --logs_dir "${LOG_DIR}" \
  --model "${MODEL_TYPE}" \
  --batch_size ${BATCH_SIZE} \
  --max_steps ${MAX_STEPS} \
  --save_every_n_steps ${SAVE_EVERY} \
  ${CKPT_PATH:+--ckpt_path "$CKPT_PATH"}


# # !/bin/bash

# # ===============================
# # Configuration
# # ===============================
# DATASET_ROOT="./datasets"
# CHECKPOINT_DIR="./checkpoints"
# OUTPUT_DIR="./generations"
# MODEL_TYPE="rgb_only"  
# # Optional: specific checkpoint
# # Leave empty to run all checkpoints
# CKPT_PATH=""

# # Max number of images per checkpoint (-1 = all)
# MAX_IMAGES=10

# # GPU selection
# export CUDA_VISIBLE_DEVICES=0

# # ===============================
# # Run inference
# # ===============================
# python inference.py \
#   --model "${MODEL_TYPE}" \
#   --dataset_root "${DATASET_ROOT}" \
#   --checkpoint_dir "${CHECKPOINT_DIR}" \
#   --output_dir "${OUTPUT_DIR}" \
#   --max_images ${MAX_IMAGES} \
#   ${CKPT_PATH:+--ckpt_path "$CKPT_PATH"}
