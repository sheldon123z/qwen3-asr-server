#!/bin/bash
# Qwen3-ASR Server Startup Script
# 用于 systemd 或手动启动
# 请根据实际环境修改以下变量

CONDA_BASE="$HOME/miniconda3"
ENV_NAME="qwen3-asr"
SERVER_DIR="$HOME/exps/qwen3-asr-server"
MODEL_PATH="$HOME/exps/models/Qwen3-ASR-1.7B"
PROMPT_FILE="$SERVER_DIR/prompt.txt"

HOST="0.0.0.0"
PORT=8200
BACKEND="transformers"

# Activate conda environment
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

cd "$SERVER_DIR"

exec python server.py \
    --host "$HOST" \
    --port "$PORT" \
    --backend "$BACKEND" \
    --model "$MODEL_PATH" \
    --prompt-file "$PROMPT_FILE"
