#!/usr/bin/env bash
# Tunables via container env (set in tinfoil-config.yml `env` list).
export NETWORK_DIM="${NETWORK_DIM:-32}"
export NETWORK_ALPHA="${NETWORK_ALPHA:-16}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
export MAX_TRAIN_EPOCHS="${MAX_TRAIN_EPOCHS:-6}"
export SEED="${SEED:-42}"
export OUTPUT_NAME="${OUTPUT_NAME:-fall11_inpaint_pilot}"