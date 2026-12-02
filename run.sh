#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"

# 模型路径
export WETOP_CHECKPOINT="/srv/public/models/wetop-pi05-55k-inference/"
export WETOP_SAM3_CHECKPOINT="/srv/public/sam3.pt"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
mkdir -p "$OPENPI_DATA_HOME"

# Python 环境
export WETOP_ISAAC_PYTHON="/srv/public/conda-envs/wetop-sim/bin/python"
export WETOP_SAM3_PYTHON="/srv/public/conda-envs/wetop-sam3/bin/python"
export WETOP_OPENPI_PYTHON="/srv/public/conda-envs/wetop-openpi/bin/python"

# Astra 接口
export BUYCODE_API_KEY="${BUYCODE_API_KEY:-}"  # 使用终端已有的 Key，也可以把等号右侧改成 '你的 Key'
export WETOP_BUYCODE_PROXY="${WETOP_BUYCODE_PROXY:-http://127.0.0.1:7897}"  # 直连时填 'direct'

# main
# 默认运行任务 1，传入 1 到 20 选择任务，传入 all 运行全部任务
exec "$WETOP_ISAAC_PYTHON" reproduce.py run "runs/astra_$(date +%Y%m%d_%H%M%S)_$$" --task "${1:-1}"
