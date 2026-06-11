import argparse
import base64
import json
import os
import socket
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

# Linux CI/headless fallback. On macOS we leave MuJoCo's default GLFW path alone.
if sys.platform.startswith("linux") and "DISPLAY" not in os.environ and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from PIL import Image


MAX_MESSAGE_BYTES = 128 * 1024 * 1024

ROBOT_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["rh_r1", "rh_r2", "rh_l1", "rh_l2"]
JOINT_ACTUATOR_NAMES = [f"actuator_{name}" for name in ROBOT_JOINT_NAMES]
GRIPPER_ACTUATOR_NAMES = ["actuator_rh_r1", "actuator_rh_r2", "actuator_rh_l1", "actuator_rh_l2"]

# Episode 0 / frame 0 from omy_pnp_language. This matches the reset distribution
# produced by SimpleEnv2 in 5.language_env.ipynb without requiring the Mac client
# to install the repository's IK/helper stack.
DEFAULT_INITIAL_JOINTS = np.array(
    [0.38461056, -0.1109193, 1.1773853, 0.51062137, 1.5703042, -0.38503566],
    dtype=np.float64,
)
DEFAULT_RED_MUG_POS = (0.32568043, 0.018511932, 0.83)
DEFAULT_BLUE_MUG_POS = (0.2908713, 0.19040437, 0.83)
DEFAULT_PLATE_POS = (0.3, -0.25, 0.82)


@dataclass(frozen=True)
class Observation:
    state: list[float]
    image: str
    wrist_image: str
    task: str


def encode_image(image: np.ndarray, size: tuple[int, int] = (256, 256), quality: int = 85) -> str:
    img = Image.fromarray(image.astype(np.uint8)).convert("RGB").resize(size)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(sock: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError(f"message too large: {len(data)} bytes")
    sock.sendall(struct.pack(">I", len(data)))
    sock.sendall(data)


def recv_message(sock: socket.socket) -> dict[str, Any]:
    size = struct.unpack(">I", _recv_exact(sock, 4))[0]
    if size > MAX_MESSAGE_BYTES:
        raise ValueError(f"message too large: {size} bytes")
    return json.loads(_recv_exact(sock, size).decode("utf-8"))


def name_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise ValueError(f"missing MuJoCo object {name!r}")
    return obj_id


def joint_qpos_addr(model: mujoco.MjModel, joint_name: str) -> int:
    joint_id = name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    return int(model.jnt_qposadr[joint_id])


def set_hinge_joint(data: mujoco.MjData, model: mujoco.MjModel, joint_name: str, value: float) -> None:
    data.qpos[joint_qpos_addr(model, joint_name)] = value


def set_free_body_pose(
    data: mujoco.MjData,
    model: mujoco.MjModel,
    body_name: str,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    body_id = name_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    joint_adr = int(model.body_jntadr[body_id])
    joint_num = int(model.body_jntnum[body_id])
    if joint_num < 1:
        raise ValueError(f"body {body_name!r} has no joint")
    joint_type = int(model.jnt_type[joint_adr])
    if joint_type != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f"body {body_name!r} is not attached by a free joint")
    qpos_adr = int(model.jnt_qposadr[joint_adr])
    data.qpos[qpos_adr : qpos_adr + 3] = np.asarray(pos, dtype=np.float64)
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.asarray(quat, dtype=np.float64)


def set_actuator_ctrl(data: mujoco.MjData, model: mujoco.MjModel, actuator_name: str, value: float) -> None:
    actuator_id = name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
    if model.actuator_ctrllimited[actuator_id]:
        low, high = model.actuator_ctrlrange[actuator_id]
        value = float(np.clip(value, low, high))
    data.ctrl[actuator_id] = value


def set_robot_qpos_and_ctrl(data: mujoco.MjData, model: mujoco.MjModel, action: np.ndarray) -> None:
    q = np.asarray(action[:6], dtype=np.float64)
    gripper = float(action[6])
    gripper_cmd = np.array([gripper, gripper * 0.8, gripper, gripper * 0.8], dtype=np.float64)

    for joint_name, actuator_name, value in zip(ROBOT_JOINT_NAMES, JOINT_ACTUATOR_NAMES, q, strict=True):
        set_hinge_joint(data, model, joint_name, float(value))
        set_actuator_ctrl(data, model, actuator_name, float(value))

    for joint_name, actuator_name, value in zip(
        GRIPPER_JOINT_NAMES, GRIPPER_ACTUATOR_NAMES, gripper_cmd, strict=True
    ):
        set_hinge_joint(data, model, joint_name, float(value))
        set_actuator_ctrl(data, model, actuator_name, float(value))


def set_robot_ctrl(data: mujoco.MjData, model: mujoco.MjModel, action: np.ndarray) -> None:
    q = np.asarray(action[:6], dtype=np.float64)
    gripper = float(action[6])
    gripper_cmd = np.array([gripper, gripper * 0.8, gripper, gripper * 0.8], dtype=np.float64)

    for actuator_name, value in zip(JOINT_ACTUATOR_NAMES, q, strict=True):
        set_actuator_ctrl(data, model, actuator_name, float(value))

    for actuator_name, value in zip(GRIPPER_ACTUATOR_NAMES, gripper_cmd, strict=True):
        set_actuator_ctrl(data, model, actuator_name, float(value))


def reset_scene(data: mujoco.MjData, model: mujoco.MjModel) -> None:
    mujoco.mj_resetData(model, data)

    set_free_body_pose(data, model, "body_obj_plate_11", DEFAULT_PLATE_POS)
    set_free_body_pose(data, model, "body_obj_mug_5", DEFAULT_RED_MUG_POS)
    set_free_body_pose(data, model, "body_obj_mug_6", DEFAULT_BLUE_MUG_POS)

    set_robot_qpos_and_ctrl(data, model, np.r_[DEFAULT_INITIAL_JOINTS, 0.0])
    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)


def get_joint_state(data: mujoco.MjData, model: mujoco.MjModel) -> list[float]:
    return [float(data.qpos[joint_qpos_addr(model, name)]) for name in ROBOT_JOINT_NAMES]


def render_camera(renderer: mujoco.Renderer, data: mujoco.MjData, camera_name: str) -> np.ndarray:
    renderer.update_scene(data, camera=camera_name)
    return renderer.render()


class ActionChunkClient:
    def __init__(
        self,
        host: str,
        port: int,
        chunk_size: int,
        queue_threshold: int,
        timeout_s: float,
    ) -> None:
        self.host = host
        self.port = port
        self.chunk_size = chunk_size
        self.queue_threshold = queue_threshold
        self.timeout_s = timeout_s

        self.action_queue: deque[np.ndarray] = deque()
        self.lock = threading.Lock()
        self.in_flight = False
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None

    def _roundtrip(self, payload: dict[str, Any]) -> dict[str, Any]:
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as sock:
            sock.settimeout(self.timeout_s)
            send_message(sock, payload)
            response = recv_message(sock)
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
                "chunk_size": self.chunk_size,
            }
        )
        if response.get("type") != "actions":
            raise RuntimeError(f"unexpected response type: {response.get('type')}")
        actions = [np.asarray(action, dtype=np.float32) for action in response.get("actions", [])]
        if not actions:
            raise RuntimeError("server returned an empty action chunk")
        with self.lock:
            self.last_latency_ms = response.get("latency_ms")
        return actions

    def clear(self) -> None:
        with self.lock:
            self.action_queue.clear()
            self.in_flight = False
            self.last_error = None
            self.last_latency_ms = None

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
        with self.lock:
            self.action_queue.extend(actions[1:])
        return actions[0]

    def status(self) -> tuple[int, bool, str | None, float | None]:
        with self.lock:
            return len(self.action_queue), self.in_flight, self.last_error, self.last_latency_ms

    def queue_length(self) -> int:
        with self.lock:
            return len(self.action_queue)


class MujocoSocketExecutor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model = mujoco.MjModel.from_xml_path(str(Path(args.xml_path).expanduser().resolve()))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=args.render_height, width=args.render_width)
        self.viewer = None

    def __enter__(self) -> "MujocoSocketExecutor":
        if not self.args.no_viewer:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.configure_viewer_camera()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.renderer.close()
        if self.viewer is not None:
            self.viewer.close()

    def viewer_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def reset(self) -> None:
        reset_scene(self.data, self.model)
        self.sync_viewer()

    def sync_viewer(self) -> None:
        if self.viewer is not None:
            self.viewer.sync()

    def configure_viewer_camera(self) -> None:
        if self.viewer is None:
            return
        cam = self.viewer.cam
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(self.args.viewer_lookat, dtype=np.float64)
        cam.distance = self.args.viewer_distance
        cam.azimuth = self.args.viewer_azimuth
        cam.elevation = self.args.viewer_elevation
        self.sync_viewer()

    def capture_observation(self) -> Observation:
        agent_image = render_camera(self.renderer, self.data, self.args.agent_camera)
        wrist_image = render_camera(self.renderer, self.data, self.args.wrist_camera)
        image_size = (self.args.image_size, self.args.image_size)
        return Observation(
            state=get_joint_state(self.data, self.model),
            image=encode_image(agent_image, size=image_size),
            wrist_image=encode_image(wrist_image, size=image_size),
            task=self.args.task,
        )

    def step_action(self, action: np.ndarray) -> None:
        if action.shape[0] < self.args.action_dim:
            raise ValueError(f"action dim {action.shape[0]} is smaller than requested {self.args.action_dim}")
        action = action[: self.args.action_dim]
        set_robot_ctrl(self.data, self.model, action)
        for _ in range(self.args.control_steps):
            mujoco.mj_step(self.model, self.data)
        self.sync_viewer()


def run(args: argparse.Namespace) -> None:
    client = ActionChunkClient(
        host=args.server_host,
        port=args.server_port,
        chunk_size=args.chunk_size,
        queue_threshold=args.queue_threshold,
        timeout_s=args.timeout_s,
    )

    with MujocoSocketExecutor(args) as executor:
        executor.reset()
        obs = executor.capture_observation()
        print(f"obs_ok state_dim={len(obs.state)} image_size={args.image_size} task={obs.task!r}")

        if args.dry_run:
            print("dry_run_ok")
            return

        if args.reset_server:
            client.reset_server()

        next_tick = time.perf_counter()
        for step in range(args.max_steps if args.max_steps > 0 else 10**12):
            if not executor.viewer_running():
                break

            obs = executor.capture_observation()
            queue_len_before = client.queue_length()
            if 0 < queue_len_before <= args.queue_threshold:
                client.maybe_request_async(obs)

            action = client.pop_or_request_blocking(obs)
            executor.step_action(action)

            queue_len, in_flight, error, latency_ms = client.status()
            if step % args.log_every == 0:
                print(
                    f"step={step} queue={queue_len} in_flight={in_flight} "
                    f"latency_ms={latency_ms} error={error} action={action[:args.action_dim].tolist()}"
                )

            if args.hz > 0:
                next_tick += 1.0 / args.hz
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mac-friendly MuJoCo executor for the SmolVLA socket server.")
    parser.add_argument("--server-host", required=True, help="Linux GPU server IP or hostname.")
    parser.add_argument("--server-port", type=int, default=5555)
    parser.add_argument("--xml-path", default="./asset/example_scene_y2.xml")
    parser.add_argument("--task", default="Place the red mug on the plate.")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--queue-threshold", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--control-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--agent-camera", default="agentview")
    parser.add_argument("--wrist-camera", default="egocentric")
    parser.add_argument("--viewer-lookat", type=float, nargs=3, default=[0.34, 0.0, 0.94])
    parser.add_argument("--viewer-distance", type=float, default=1.45)
    parser.add_argument("--viewer-azimuth", type=float, default=145.0)
    parser.add_argument("--viewer-elevation", type=float, default=-28.0)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--no-viewer", action="store_true", help="Run without opening a MuJoCo viewer window.")
    parser.add_argument("--dry-run", action="store_true", help="Load MuJoCo and capture observations without socket calls.")
    parser.add_argument("--reset-server", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
