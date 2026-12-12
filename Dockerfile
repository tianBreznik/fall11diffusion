# SDXL inpaint LoRA pilot for Tinfoil (kohya sd-scripts).
# Build: see deploy/tinfoil_sdxl_lora/README.md

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git python3 python3-pip python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

RUN git clone --depth 1 https://github.com/kohya-ss/sd-scripts.git /sd-scripts \
    && pip install -r /sd-scripts/requirements.txt \
    && pip install xformers bitsandbytes accelerate transformers diffusers safetensors huggingface_hub

COPY dataset.toml entrypoint.sh train_env.sh /app/
RUN chmod +x /app/entrypoint.sh /app/train_env.sh

ENV SD_SCRIPTS=/sd-scripts \
    DATA_IMG_DIR=/data/lora_pairs/train/img \
    OUTPUT_DIR=/data/output \
    PRETRAINED_MODEL=/data/models/sdxl-inpaint-1.0

EXPOSE 8080

ENTRYPOINT ["/app/entrypoint.sh"]