#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# SmolVLA 训练前模型推理服务启动教程
# ============================================================
# 使用方式：
#   cd /home/nly/Lerobot-Mujoco
#   bash smolvla_pipeline/start_base_inference_cn.sh
#
# 启动结果：
#   服务器会监听 0.0.0.0:5555
#   Mac / 其他执行端可以通过 TCP socket 请求 action chunk
#
# 注意：
#   这个脚本使用“训练之前”的 base 模型，不使用训练后的 checkpoint。
#   模型和 VLM 都优先使用本机 Hugging Face 缓存目录，避免启动时联网。
# ============================================================

# 这个脚本保留给旧命令使用；真正的通用启动逻辑在 start_smolvla_inference_cn.sh。
exec /home/nly/Lerobot-Mujoco/smolvla_pipeline/start_smolvla_inference_cn.sh --model-type base "$@"
