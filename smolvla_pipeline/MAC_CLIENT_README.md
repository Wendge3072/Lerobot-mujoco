# SmolVLA Mac MuJoCo Client

这个包只用于 Mac 端执行：

- 在 Mac 本地运行 MuJoCo
- 渲染 `agentview` 和 `egocentric` 两路图像
- 通过 TCP socket 请求 Linux GPU 服务器上的 SmolVLA
- 接收 action chunk
- 在本地维护 action queue
- 按顺序执行每个 7 维 action

这个包不包含模型权重、训练数据、checkpoint 或 Python 虚拟环境。

## 目录

```text
smolvla_mac_client/
  asset/
  smolvla_pipeline/
    mac_mujoco_socket_executor.py
    mac_requirements.txt
    MAC_CLIENT_README.md
```

## Mac 安装

在 Mac 上解压后进入目录：

```bash
cd smolvla_mac_client
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r smolvla_pipeline/mac_requirements.txt
```

## GPU 服务器启动方式

在 Linux GPU 机器 `/home/nly/Lerobot-Mujoco` 下启动：

```bash
source .venv/bin/activate

python smolvla_pipeline/vla_server.py \
  --host 0.0.0.0 \
  --port 5555 \
  --dataset-root ./omy_pnp_language \
  --model-path ./ckpt/smolvla_omy/checkpoints/020000/pretrained_model \
  --vlm-model-name HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --device cuda \
  --no-local-files-only \
  --no-offline \
  --n-action-steps 5 \
  --chunk-size 5
```

查看服务器 IP：

```bash
hostname -I
```

在 Mac 上测试端口连通：

```bash
nc -vz <GPU服务器IP> 5555
```

## Mac 运行 MuJoCo 客户端

打开可视化 MuJoCo viewer：

```bash
mjpython smolvla_pipeline/mac_mujoco_socket_executor.py \
  --server-host <GPU服务器IP> \
  --server-port 5555 \
  --xml-path ./asset/example_scene_y2.xml \
  --chunk-size 5 \
  --queue-threshold 2 \
  --max-steps 500
```

默认初始视角已经设置为正对机械臂、红蓝杯和盘子。需要手动调整时可以加：

```bash
  --viewer-lookat 0.34 0.0 0.94 \
  --viewer-distance 1.45 \
  --viewer-azimuth 145 \
  --viewer-elevation -28
```

无窗口 smoke test：

```bash
python smolvla_pipeline/mac_mujoco_socket_executor.py \
  --server-host <GPU服务器IP> \
  --server-port 5555 \
  --xml-path ./asset/example_scene_y2.xml \
  --chunk-size 5 \
  --queue-threshold 2 \
  --max-steps 20 \
  --no-viewer
```

macOS 注意：

- 只要需要打开 MuJoCo viewer，必须用 `mjpython` 启动。
- `mjpython` 会随 `mujoco` pip 包安装到当前虚拟环境里。
- 如果只做无窗口测试，可以继续用普通 `python`，但要加 `--no-viewer`。

## Socket 协议

传输格式：

```text
4-byte big-endian JSON length + JSON payload
```

请求：

```json
{
  "type": "infer",
  "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "image": "<base64 JPEG>",
  "wrist_image": "<base64 JPEG>",
  "task": "Place the red mug on the plate.",
  "chunk_size": 5
}
```

响应：

```json
{
  "type": "actions",
  "actions": [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  ],
  "latency_ms": 123.45
}
```

每个 action 是：

```text
[joint1, joint2, joint3, joint4, joint5, joint6, gripper]
```

## 注意

- Mac 端不需要安装 PyTorch、LeRobot 或模型权重。
- Mac 端必须保留 `asset/` 目录，否则 MuJoCo XML 无法加载。
- Mac 端 reset 使用 `5.language_env.ipynb`/`omy_pnp_language` 的初始物体位置和机械臂初始关节角。
- GPU 服务器防火墙需要允许 Mac 访问 `5555` 端口。
- 如果 Mac 和 GPU 服务器不在同一网络，可以用 SSH 隧道转发端口。
