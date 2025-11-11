export MODEL_NAME="black-forest-labs/FLUX.1-Fill-dev"
export TRANSFORMER_NAME="xiaozaa/catvton-flux-alpha"
export DATA_DIR="/path/to/data"
export OUTPUT_DIR="/path/to/ckpt"
export PRECISION="bf16"

accelerate launch --num_processes 1 --mixed_precision $PRECISION train_2k.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --pretrained_transformer_name_or_path=$TRANSFORMER_NAME \ 
  --dataset_root=$DATA_DIR \
  --output_dir=$OUTPUT_DIR \
  --mixed_precision=$PRECISION \
  --dataloader_num_workers=0 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --optimizer="prodigy" \
  --learning_rate=1. \
  --report_to="wandb" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=2000 \
  --seed="0" \
  --real_prompt_ratio=0.2 \
  --checkpointing_steps=100 \
  --gradient_checkpointing 
