import argparse
import base64
import json
import socket
import struct
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def send_message(sock: socket.socket, payload: dict) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)))
    sock.sendall(data)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> dict:
    size = struct.unpack(">I", recv_exact(sock, 4))[0]
    return json.loads(recv_exact(sock, size).decode("utf-8"))


def encode_image(path: str, size: int = 256) -> str:
    img = Image.open(path).convert("RGB").resize((size, size))
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Example SmolVLA socket client.")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--image", required=True)
    parser.add_argument("--wrist-image", required=True)
    parser.add_argument("--task", default="Place the red mug on the plate.")
    parser.add_argument("--chunk-size", type=int, default=5)
    args = parser.parse_args()

    for path in [args.image, args.wrist_image]:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    payload = {
        "type": "infer",
        "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "image": encode_image(args.image),
        "wrist_image": encode_image(args.wrist_image),
        "task": args.task,
        "chunk_size": args.chunk_size,
    }

    with socket.create_connection((args.host, args.port), timeout=120) as sock:
        send_message(sock, payload)
        response = recv_message(sock)

    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
