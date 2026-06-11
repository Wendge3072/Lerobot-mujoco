# SmolVLA Socket Server

This directory provides a SmolVLA inference server only. The server owns the VLA model and exposes a TCP socket API that returns action chunks.

Your MacBook-side MuJoCo project should own:

- the MuJoCo environment
- the action queue
- robot stepping
- observation capture
- low-watermark requests to this VLA server

The server does not run MuJoCo and does not maintain the execution queue.

## Model Choice

The recommended startup script is:

```bash
bash smolvla_pipeline/start_smolvla_inference_cn.sh --model-type trained
```

Switch to the pre-training model with:

```bash
bash smolvla_pipeline/start_smolvla_inference_cn.sh --model-type base
```

For the model before task training, use:

```text
./lerobot/smolvla_base
```

or the Hugging Face repo id:

```text
lerobot/smolvla_base
```

This is the base SmolVLA model before your `omy_pnp_language` fine-tuning. It can be used to test the socket deployment pipeline, but its actions may not solve the OMY MuJoCo task well before fine-tuning.

The server still needs dataset metadata and stats to build the policy input/output schema. Use the same dataset root you trained or will train with, for example:

```text
./omy_pnp_language
```

## Start Server With Local Base Model

Run from `/home/nly/Lerobot-Mujoco`:

```bash
source .venv/bin/activate
export DISPLAY=:10

python smolvla_pipeline/vla_server.py \
  --host 0.0.0.0 \
  --port 5555 \
  --dataset-repo-id omy_pnp_language \
  --dataset-root ./omy_pnp_language \
  --model-path ./lerobot/smolvla_base \
  --vlm-model-name ./SmolVLM2-500M-Video-Instruct \
  --device cuda \
  --chunk-size 5 \
  --n-action-steps 5
```

If `./lerobot/smolvla_base` is not downloaded yet:

```bash
python -m pip install -U huggingface_hub

huggingface-cli download lerobot/smolvla_base \
  --local-dir ./lerobot/smolvla_base

huggingface-cli download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --local-dir ./SmolVLM2-500M-Video-Instruct
```

## Start Server With Online Hugging Face Loading

If you do not want local model directories:

```bash
python smolvla_pipeline/vla_server.py \
  --host 0.0.0.0 \
  --port 5555 \
  --dataset-repo-id omy_pnp_language \
  --dataset-root ./omy_pnp_language \
  --model-path lerobot/smolvla_base \
  --vlm-model-name HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --device cuda \
  --no-local-files-only \
  --no-offline
```

## Socket API

The transport is TCP. Each message is:

```text
4-byte big-endian unsigned integer: JSON payload byte length
JSON payload bytes encoded as UTF-8
```

Request:

```json
{
  "type": "infer",
  "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  "image": "<base64 JPEG RGB image, resized or resizable to 256x256>",
  "wrist_image": "<base64 JPEG RGB image, resized or resizable to 256x256>",
  "task": "Place the red mug on the plate.",
  "chunk_size": 5
}
```

Field semantics must match `5.language_env.ipynb`:

- `state`: 6 floats, robot joint state used by `observation.state`
- `image`: agent/global camera RGB image
- `wrist_image`: wrist/egocentric RGB image
- `task`: language instruction, for example `Place the red mug on the plate.`
- `chunk_size`: number of actions requested

Response:

```json
{
  "type": "actions",
  "actions": [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  ],
  "latency_ms": 123.45
}
```

Each action is 7 floats:

```text
[joint1, joint2, joint3, joint4, joint5, joint6, gripper]
```

In this repository's MuJoCo environment, the action is interpreted as a joint-angle target plus gripper command.

Reset request:

```json
{"type": "reset"}
```

Reset response:

```json
{"type": "ok"}
```

Error response:

```json
{"type": "error", "message": "..."}
```

## MacBook Client Logic

Your MacBook executor should do:

```text
while running:
  execute one action from local action_queue
  capture latest observation
  if len(action_queue) <= threshold and no request in flight:
    send infer request to VLA server in a background thread
    append returned actions to action_queue
```

Use `socket_client_example.py` as a minimal Python reference for the wire protocol.

```bash
python smolvla_pipeline/socket_client_example.py \
  --host <server-ip> \
  --port 5555 \
  --image ./agent.jpg \
  --wrist-image ./wrist.jpg \
  --task "Place the red mug on the plate." \
  --chunk-size 5
```

For a runnable MuJoCo executor on macOS, use `mac_mujoco_socket_executor.py`. It is self-contained for
the socket protocol and does not require PyTorch or LeRobot on the Mac side.

Install the Mac-side runtime:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r smolvla_pipeline/mac_requirements.txt
```

Start the trained model on the Linux GPU machine:

```bash
source .venv/bin/activate

python smolvla_pipeline/vla_server.py \
  --host 0.0.0.0 \
  --port 5555 \
  --dataset-repo-id omy_pnp_language \
  --dataset-root ./omy_pnp_language \
  --model-path ./ckpt/smolvla_omy/checkpoints/020000/pretrained_model \
  --vlm-model-name HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --device cuda \
  --no-local-files-only \
  --no-offline \
  --chunk-size 5 \
  --n-action-steps 5
```

Then run the Mac-side MuJoCo executor from the repository root copied to the Mac:

```bash
python smolvla_pipeline/mac_mujoco_socket_executor.py \
  --server-host <linux-gpu-server-ip> \
  --server-port 5555 \
  --xml-path ./asset/example_scene_y2.xml \
  --chunk-size 5 \
  --queue-threshold 2 \
  --max-steps 500
```

The Mac executor:

- loads MuJoCo locally
- renders `agentview` and `egocentric`
- sends `state/image/wrist_image/task` to the VLA server
- receives action chunks
- keeps a local action queue
- requests the next chunk in a background thread when the queue reaches the threshold
- applies each 7D action as OMY joint-angle position targets plus gripper command

## Network Notes

Find the server IP on the Linux GPU machine:

```bash
hostname -I
```

Make sure the port is reachable from the MacBook:

```bash
nc -vz <server-ip> 5555
```
