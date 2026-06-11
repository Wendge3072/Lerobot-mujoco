import argparse
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mujoco_env.y_env2 import SimpleEnv2
from smolvla_pipeline.codec import encode_image
from smolvla_pipeline.wire import recv_message, send_message


@dataclass
class Observation:
    state: list[float]
    image: str
    wrist_image: str
    task: str


class ActionChunkClient:
    def __init__(
        self,
        host: str,
        port: int,
        request_chunk_size: int,
        queue_threshold: int,
        timeout_s: float,
    ) -> None:
        self.host = host
        self.port = port
        self.request_chunk_size = request_chunk_size
        self.queue_threshold = queue_threshold
        self.timeout_s = timeout_s

        self.action_queue: deque[np.ndarray] = deque()
        self.lock = threading.Lock()
        self.in_flight = False
        self.last_error: str | None = None

    def _roundtrip(self, payload: dict) -> dict:
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as sock:
            sock.settimeout(self.timeout_s)
            send_message(sock, payload)
            response = recv_message(sock)
        if response is None:
            raise RuntimeError("server closed connection without response")
        if response.get("type") == "error":
            raise RuntimeError(response.get("message", "server error"))
        return response

    def reset_server(self) -> None:
        self._roundtrip({"type": "reset"})

    def request_actions(self, obs: Observation) -> list[np.ndarray]:
        response = self._roundtrip(
            {
                "type": "infer",
                "state": obs.state,
                "image": obs.image,
                "wrist_image": obs.wrist_image,
                "task": obs.task,
                "chunk_size": self.request_chunk_size,
            }
        )
        return [np.asarray(action, dtype=np.float32) for action in response["actions"]]

    def clear(self) -> None:
        with self.lock:
            self.action_queue.clear()
            self.in_flight = False
            self.last_error = None

    def maybe_request_async(self, obs: Observation) -> None:
        with self.lock:
            if self.in_flight or len(self.action_queue) > self.queue_threshold:
                return
            self.in_flight = True

        thread = threading.Thread(target=self._background_request, args=(obs,), daemon=True)
        thread.start()

    def _background_request(self, obs: Observation) -> None:
        try:
            actions = self.request_actions(obs)
            with self.lock:
                self.action_queue.extend(actions)
                self.last_error = None
        except Exception as exc:
            with self.lock:
                self.last_error = repr(exc)
        finally:
            with self.lock:
                self.in_flight = False

    def pop_or_request_blocking(self, obs: Observation) -> np.ndarray:
        with self.lock:
            if self.action_queue:
                return self.action_queue.popleft()

        actions = self.request_actions(obs)
        if not actions:
            raise RuntimeError("server returned an empty action chunk")

        with self.lock:
            self.action_queue.extend(actions[1:])
        return actions[0]

    def status(self) -> tuple[int, bool, str | None]:
        with self.lock:
            return len(self.action_queue), self.in_flight, self.last_error

    def queue_length(self) -> int:
        with self.lock:
            return len(self.action_queue)


def capture_observation(env: SimpleEnv2, image_size: tuple[int, int]) -> Observation:
    state = env.get_joint_state()[:6].astype(np.float32)
    image, wrist_image = env.grab_image()
    return Observation(
        state=state.tolist(),
        image=encode_image(image, size=image_size),
        wrist_image=encode_image(wrist_image, size=image_size),
        task=env.instruction,
    )


def run(args: argparse.Namespace) -> None:
    env = SimpleEnv2(args.xml_path, action_type="joint_angle")
    client = ActionChunkClient(
        host=args.server_host,
        port=args.server_port,
        request_chunk_size=args.request_chunk_size,
        queue_threshold=args.queue_threshold,
        timeout_s=args.timeout_s,
    )

    image_size = (args.image_size, args.image_size)
    env.reset(seed=None)
    step = 0

    while env.env.is_viewer_alive():
        env.step_env()
        if not env.env.loop_every(HZ=args.hz):
            continue

        if env.check_success():
            print("Success")
            client.clear()
            client.reset_server()
            env.reset(seed=None)
            step = 0
            continue

        obs = capture_observation(env, image_size=image_size)

        # Bootstrap synchronously when empty; otherwise refill before the queue runs dry.
        if client.queue_length() > 0:
            client.maybe_request_async(obs)
        action = client.pop_or_request_blocking(obs)
        action = action[: args.action_dim]

        env.step(action)
        env.render()

        queue_len, in_flight, error = client.status()
        if step % args.log_every == 0:
            print(f"step={step} queue={queue_len} in_flight={in_flight} error={error}")
        step += 1

        if args.max_steps > 0 and step >= args.max_steps:
            break

        if args.sleep_s > 0:
            time.sleep(args.sleep_s)

    env.env.close_viewer()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MuJoCo executor with an asynchronous action queue.")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=5555)
    parser.add_argument("--xml-path", default="./asset/example_scene_y2.xml")
    parser.add_argument("--request-chunk-size", type=int, default=5)
    parser.add_argument("--queue-threshold", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--hz", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--sleep-s", type=float, default=0.0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
