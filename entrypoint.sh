#!/usr/bin/env bash
set -euo pipefail
source /app/train_env.sh

mkdir -p "${OUTPUT_DIR}" /data/models

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN secret required to download SDXL inpaint base"
  exit 1
fi

export HF_HOME="${HF_HOME:-/data/hf}"
mkdir -p "${HF_HOME}"

if [[ ! -f "${PRETRAINED_MODEL}/model_index.json" ]]; then
  echo "Downloading SDXL inpaint base to ${PRETRAINED_MODEL}..."
  huggingface-cli download diffusers/stable-diffusion-xl-1.0-inpainting-0.1 \
    --local-dir "${PRETRAINED_MODEL}" \
    --token "${HF_TOKEN}"
fi

if [[ ! -d "${DATA_IMG_DIR}" ]]; then
  echo "Missing dataset at ${DATA_IMG_DIR} — attach persistent volume with lora_pairs tarball extracted"
  exit 1
fi

MASK_DIR="/data/lora_pairs/train/masks"
mkdir -p "${MASK_DIR}"
shopt -s nullglob
for img in "${DATA_IMG_DIR}"/idx_*.png; do
  [[ "${img}" == *_mask.png ]] && continue
  stem="$(basename "${img}" .png)"
  mask_src="${DATA_IMG_DIR}/${stem}_mask.png"
  if [[ -f "${mask_src}" ]]; then
    ln -sf "${mask_src}" "${MASK_DIR}/${stem}.png"
  fi
done

n_png="$(find "${DATA_IMG_DIR}" -maxdepth 1 -name 'idx_*.png' ! -name '*_mask.png' | wc -l)"
echo "Training on ${n_png} images under ${DATA_IMG_DIR} (masks → ${MASK_DIR})"

cd "${SD_SCRIPTS}"
accelerate launch --num_cpu_threads_per_process 2 sdxl_train_network.py \
  --pretrained_model_name_or_path="${PRETRAINED_MODEL}" \
  --dataset_config=/app/dataset.toml \
  --output_dir="${OUTPUT_DIR}" \
  --output_name="${OUTPUT_NAME}" \
  --save_model_as=safetensors \
  --network_module=networks.lora \
  --network_dim="${NETWORK_DIM}" \
  --network_alpha="${NETWORK_ALPHA}" \
  --learning_rate="${LEARNING_RATE}" \
  --max_train_epochs="${MAX_TRAIN_EPOCHS}" \
  --save_every_n_epochs=2 \
  --mixed_precision=bf16 \
  --cache_latents \
  --gradient_checkpointing \
  --seed="${SEED}" \
  --no_half_vae \
  --masked_loss \
  "$@"

echo "Wrote LoRA under ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"

# Keep instance healthy so you can curl / to confirm done and fetch paths
cd "${OUTPUT_DIR}"
python3 -m http.server 8080 --bind 0.0.0.0