#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# SmolVLA 推理服务启动脚本
# ============================================================
# 功能：
#   1. 启动 TCP socket 推理服务
#   2. 启动时选择模型类型：训练前 base / 训练后 trained
#   3. 默认使用 GPU CUDA
#
# 常用命令：
#   启动训练后模型：
#     bash smolvla_pipeline/start_smolvla_inference_cn.sh --model-type trained
#
#   启动训练前模型：
#     bash smolvla_pipeline/start_smolvla_inference_cn.sh --model-type base
#
#   指定端口：
#     bash smolvla_pipeline/start_smolvla_inference_cn.sh --model-type trained --port 5555
# ============================================================

cd /home/nly/Lerobot-Mujoco
source .venv/bin/activate

MODEL_TYPE="trained"
HOST="0.0.0.0"
PORT="5555"
DEVICE="cuda"
CHUNK_SIZE="5"
N_ACTION_STEPS="5"
TRAINED_STEP="020000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-type)
      MODEL_TYPE="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --chunk-size)
      CHUNK_SIZE="$2"
      shift 2
      ;;
    --n-action-steps)
      N_ACTION_STEPS="$2"
      shift 2
      ;;
    --trained-step)
      TRAINED_STEP="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,38p' "$0"
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      exit 2
      ;;
  esac
done

# 训练前 SmolVLA base 模型，来自 Hugging Face 本地缓存。
BASE_MODEL_DIR="/home/nly/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/c83c3163b8ca9b7e67c509fffd9121e66cb96205"

# 训练后模型 checkpoint。
TRAINED_MODEL_DIR="./ckpt/smolvla_omy/checkpoints/${TRAINED_STEP}/pretrained_model"

# SmolVLA 依赖的 VLM 模型，来自 Hugging Face 本地缓存。
VLM_MODEL_DIR="/home/nly/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"

# 数据集 metadata/stats。server 用它构造 observation/action schema。
DATASET_ROOT="./omy_pnp_language"

case "${MODEL_TYPE}" in
  base|pretrained|before)
    MODEL_PATH="${BASE_MODEL_DIR}"
    MODEL_LABEL="训练前 base 模型"
    ;;
  trained|finetuned|after)
    MODEL_PATH="${TRAINED_MODEL_DIR}"
    MODEL_LABEL="训练后 checkpoint ${TRAINED_STEP}"
    ;;
  *)
    echo "--model-type 只能是 base 或 trained，当前是: ${MODEL_TYPE}" >&2
    exit 2
    ;;
esac

if [[ ! -f "${MODEL_PATH}/config.json" || ! -f "${MODEL_PATH}/model.safetensors" ]]; then
  echo "模型目录不完整: ${MODEL_PATH}" >&2
  echo "需要包含 config.json 和 model.safetensors" >&2
  exit 1
fi

if [[ ! -f "${VLM_MODEL_DIR}/config.json" || ! -f "${VLM_MODEL_DIR}/model.safetensors" ]]; then
  echo "VLM 模型目录不完整: ${VLM_MODEL_DIR}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=0

echo "启动 SmolVLA 推理服务"
echo "模型类型: ${MODEL_LABEL}"
echo "模型目录: ${MODEL_PATH}"
echo "VLM目录 : ${VLM_MODEL_DIR}"
echo "监听地址: ${HOST}:${PORT}"
echo "设备    : ${DEVICE}"

python smolvla_pipeline/vla_server.py \
  --host "${HOST}" \
  --port "${PORT}" \
  --dataset-root "${DATASET_ROOT}" \
  --model-path "${MODEL_PATH}" \
  --vlm-model-name "${VLM_MODEL_DIR}" \
  --device "${DEVICE}" \
  --local-files-only \
  --offline \
  --n-action-steps "${N_ACTION_STEPS}" \
  --chunk-size "${CHUNK_SIZE}"
