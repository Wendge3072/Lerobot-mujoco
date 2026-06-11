import json
import socket
import struct
from typing import Any


MAX_MESSAGE_BYTES = 128 * 1024 * 1024


def _recv_exact(sock: socket.socket, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError(f"message too large: {len(data)} bytes")
    sock.sendall(struct.pack(">I", len(data)))
    sock.sendall(data)


def recv_message(sock: socket.socket) -> dict[str, Any] | None:
    header = _recv_exact(sock, 4)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if size > MAX_MESSAGE_BYTES:
        raise ValueError(f"message too large: {size} bytes")
    data = _recv_exact(sock, size)
    if data is None:
        return None
    return json.loads(data.decode("utf-8"))
