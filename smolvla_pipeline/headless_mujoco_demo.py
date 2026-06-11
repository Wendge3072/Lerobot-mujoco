import argparse
import os
import socket
import sys
from pathlib import Path

# Must be set before importing mujoco when no desktop/display server is available.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smolvla_pipeline.codec import encode_image
from smolvla_pipeline.wire import recv_message, send_message


ROBOT_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["rh_r1", "rh_r2", "rh_l1", "rh_l2"]
JOINT_ACTUATOR_NAMES = [f"actuator_{name}" for name in ROBOT_JOINT_NAMES]
GRIPPER_ACTUATOR_NAMES = ["actuator_rh_r1", "actuator_rh_r2", "actuator_rh_l1", "actuator_rh_l2"]


def name_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise ValueError(f"missing MuJoCo object {name!r} of type {obj_type}")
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
    data.ctrl[actuator_id] = value


def set_robot_action(data: mujoco.MjData, model: mujoco.MjModel, action: np.ndarray) -> None:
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


def reset_scene(data: mujoco.MjData, model: mujoco.MjModel) -> None:
    mujoco.mj_resetData(model, data)

    # This mirrors the object layout used by SimpleEnv2 closely enough for an inference smoke test.
    set_free_body_pose(data, model, "body_obj_plate_11", (0.3, -0.25, 0.82))
    set_free_body_pose(data, model, "body_obj_mug_5", (0.325, 0.01, 0.83))
    set_free_body_pose(data, model, "body_obj_mug_6", (0.295, 0.20, 0.83))

    neutral_action = np.zeros(7, dtype=np.float64)
    set_robot_action(data, model, neutral_action)
    mujoco.mj_forward(model, data)

    for _ in range(100):
        mujoco.mj_step(model, data)


def get_joint_state(data: mujoco.MjData, model: mujoco.MjModel) -> list[float]:
    state = [float(data.qpos[joint_qpos_addr(model, name)]) for name in ROBOT_JOINT_NAMES]
    return state


def render_camera(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera_name: str,
    image_size: int,
) -> np.ndarray:
    renderer.update_scene(data, camera=camera_name)
    rgb = renderer.render()
    # encode_image handles resizing to the model-side expected size. Keep this explicit for predictable payloads.
    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        return rgb
    return rgb


def request_action_chunk(
    host: str,
    port: int,
    state: list[float],
    image: np.ndarray,
    wrist_image: np.ndarray,
    task: str,
    chunk_size: int,
    timeout_s: float,
    image_size: int,
) -> dict:
    payload = {
        "type": "infer",
        "state": state,
        "image": encode_image(image, size=(image_size, image_size)),
        "wrist_image": encode_image(wrist_image, size=(image_size, image_size)),
        "task": task,
        "chunk_size": chunk_size,
    }
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        send_message(sock, payload)
        response = recv_message(sock)
    if response is None:
        raise RuntimeError("server closed connection without a response")
    if response.get("type") == "error":
        raise RuntimeError(response.get("message", "server error"))
    return response


def run(args: argparse.Namespace) -> None:
    model = mujoco.MjModel.from_xml_path(str(Path(args.xml_path).resolve()))
    data = mujoco.MjData(model)
    reset_scene(data, model)

    renderer = mujoco.Renderer(model, height=args.render_height, width=args.render_width)
    try:
        agent_image = render_camera(renderer, data, "agentview", args.image_size)
        wrist_image = render_camera(renderer, data, "egocentric", args.image_size)
        state = get_joint_state(data, model)

        print(f"headless_obs_ok state_dim={len(state)} agent_image={agent_image.shape} wrist_image={wrist_image.shape}")
        if args.dry_run:
            print("dry_run_ok")
            return
        response = request_action_chunk(
            host=args.server_host,
            port=args.server_port,
            state=state,
            image=agent_image,
            wrist_image=wrist_image,
            task=args.task,
            chunk_size=args.chunk_size,
            timeout_s=args.timeout_s,
            image_size=args.image_size,
        )
    finally:
        renderer.close()

    actions = response.get("actions", [])
    action_lengths = [len(action) for action in actions]
    print(f"response_type={response.get('type')}")
    print(f"latency_ms={response.get('latency_ms')}")
    print(f"actions_count={len(actions)}")
    print(f"action_lengths={action_lengths}")
    if actions:
        print(f"first_action={actions[0]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless MuJoCo client demo for the SmolVLA socket server.")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=5555)
    parser.add_argument("--xml-path", default="./asset/example_scene_y2.xml")
    parser.add_argument("--task", default="Place the red mug on the plate.")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
