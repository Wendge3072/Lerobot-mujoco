import argparse
import os
import socket
import sys
import time
from pathlib import Path

import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.utils import dataset_to_policy_features
from lerobot.common.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.configs.types import FeatureType

from smolvla_pipeline.codec import decode_image_tensor
from smolvla_pipeline.wire import recv_message, send_message


def build_policy(args: argparse.Namespace) -> SmolVLAPolicy:
    if args.offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    features = dataset_to_policy_features(metadata.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    cfg = SmolVLAConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        vlm_model_name=args.vlm_model_name,
        device=args.device,
    )

    policy = SmolVLAPolicy.from_pretrained(
        args.model_path,
        config=cfg,
        dataset_stats=metadata.stats,
        local_files_only=args.local_files_only,
    )
    policy.to(args.device)
    policy.eval()
    policy.reset()
    return policy


def request_to_batch(request: dict, device: str) -> dict:
    state = torch.tensor([request["state"]], dtype=torch.float32, device=device)
    image = decode_image_tensor(request["image"], device=device)
    wrist_image = decode_image_tensor(request["wrist_image"], device=device)
    return {
        "observation.state": state,
        "observation.image": image,
        "observation.wrist_image": wrist_image,
        "task": [request["task"]],
    }


def infer_chunk(policy: SmolVLAPolicy, request: dict, device: str, default_chunk_size: int, action_dim: int) -> dict:
    chunk_size = int(request.get("chunk_size", default_chunk_size))
    batch = request_to_batch(request, device)

    start = time.perf_counter()
    actions: list[list[float]] = []
    with torch.inference_mode():
        # Each request represents "generate a fresh chunk from the latest observation".
        # Resetting avoids accidentally serving leftover actions from a previous request.
        policy.reset()
        for _ in range(chunk_size):
            action = policy.select_action(batch)
            actions.append(action[0, :action_dim].detach().cpu().float().tolist())

    return {
        "type": "actions",
        "actions": actions,
        "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
    }


def handle_client(conn: socket.socket, policy: SmolVLAPolicy, args: argparse.Namespace) -> None:
    request = recv_message(conn)
    if request is None:
        return

    try:
        msg_type = request.get("type")
        if msg_type == "reset":
            policy.reset()
            send_message(conn, {"type": "ok"})
        elif msg_type == "infer":
            response = infer_chunk(policy, request, args.device, args.n_action_steps, args.action_dim)
            send_message(conn, response)
        else:
            send_message(conn, {"type": "error", "message": f"unknown request type: {msg_type}"})
    except Exception as exc:
        send_message(conn, {"type": "error", "message": repr(exc)})


def serve(args: argparse.Namespace) -> None:
    model_path = Path(args.model_path)
    if not model_path.exists() and args.local_files_only:
        raise FileNotFoundError(
            f"model path not found: {model_path}. "
            "For the pre-training model, download it to ./lerobot/smolvla_base or run with "
            "--model-path lerobot/smolvla_base --no-local-files-only --no-offline."
        )

    policy = build_policy(args)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(args.backlog)
        print(f"SmolVLA server listening on {args.host}:{args.port}")

        while True:
            conn, addr = server.accept()
            with conn:
                print(f"request from {addr[0]}:{addr[1]}")
                handle_client(conn, policy, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SmolVLA TCP inference server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--backlog", type=int, default=8)
    parser.add_argument("--dataset-repo-id", default="omy_pnp_language")
    parser.add_argument("--dataset-root", default="./omy_pnp_language")
    parser.add_argument("--model-path", default="./lerobot/smolvla_base")
    parser.add_argument("--vlm-model-name", default="./SmolVLM2-500M-Video-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--n-action-steps", type=int, default=5)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    serve(parse_args())
