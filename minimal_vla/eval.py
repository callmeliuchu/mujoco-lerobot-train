from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from minimal_vla.config import load_app_config, maybe_reexec_with_mjpython, parse_device
from minimal_vla.dataset import DATA_ALIGNMENT, to_image_tensor, tokenize_task
from minimal_vla.model import MinimalVLAConfig, MinimalVLAPolicy

try:
    import mujoco.viewer
except Exception:
    pass


HOME_STATE = np.array([0.0, -35.0, 75.0, -40.0, 0.0, 70.0], dtype=np.float64)
TABLE_Z = 0.025
ATTACH_OFFSET = np.array([0.0, 0.0, -0.055], dtype=np.float64)
GRIP_CLOSE_THRESHOLD = 25.0
GRIP_OPEN_THRESHOLD = 40.0
GRASP_DISTANCE_THRESHOLD = 0.045
SUCCESS_XY_THRESHOLD = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run minimal SmolVLA-style evaluation in MuJoCo.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--num-denoise-steps", type=int, default=None)
    parser.add_argument("--show-viewer", action="store_true")
    parser.add_argument("--hide-viewer", action="store_true")
    return parser.parse_args()


def build_xml(base_height: float) -> str:
    return f"""
<mujoco model="mujoco_pickplace_minimal">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.7 0.7 0.7" diffuse="0.7 0.7 0.7" specular="0.1 0.1 0.1"/>
    <global offwidth="1024" offheight="1024"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.28 0.31 0.35" rgb2="0.18 0.20 0.24" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="6 6" reflectance="0.05"/>
    <material name="arm" rgba="0.88 0.66 0.22 1"/>
    <material name="metal" rgba="0.24 0.24 0.28 1"/>
    <material name="finger" rgba="0.75 0.77 0.80 1"/>
    <material name="cube" rgba="0.91 0.32 0.20 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="floor"/>
    <site name="goal_site" pos="0.18 0.18 0.025" size="0.03 0.03 0.003" type="box" rgba="0.2 0.8 0.3 0.55"/>
    <body name="cube" pos="0.22 -0.10 0.025">
      <freejoint name="cube_freejoint"/>
      <geom type="box" size="0.025 0.025 0.025" material="cube" mass="0.05"/>
    </body>
    <body name="base" pos="0 0 {base_height:.3f}">
      <geom type="cylinder" size="0.09 0.05" material="metal"/>
      <body name="shoulder_pan_link" pos="0 0 0.05">
        <joint name="shoulder_pan" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom type="capsule" fromto="0 0 0  0 0 0.10" size="0.035" material="arm"/>
        <body name="shoulder_lift_link" pos="0 0 0.10">
          <joint name="shoulder_lift" type="hinge" axis="0 1 0" range="-2.7 2.7"/>
          <geom type="capsule" fromto="0 0 0  0.18 0 0" size="0.03" material="arm"/>
          <body name="elbow_flex_link" pos="0.18 0 0">
            <joint name="elbow_flex" type="hinge" axis="0 1 0" range="-2.7 2.7"/>
            <geom type="capsule" fromto="0 0 0  0.16 0 0" size="0.026" material="arm"/>
            <body name="wrist_flex_link" pos="0.16 0 0">
              <joint name="wrist_flex" type="hinge" axis="0 1 0" range="-2.7 2.7"/>
              <geom type="capsule" fromto="0 0 0  0.10 0 0" size="0.021" material="arm"/>
              <body name="wrist_roll_link" pos="0.10 0 0">
                <joint name="wrist_roll" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
                <geom type="capsule" fromto="0 0 0  0.06 0 0" size="0.017" material="arm"/>
                <body name="tcp_body" pos="0.06 0 0">
                  <geom type="box" size="0.02 0.014 0.014" material="metal"/>
                  <site name="tcp" pos="0.035 0 0" size="0.008" rgba="0.2 0.85 0.35 1"/>
                  <body name="left_finger" pos="0.012 0.015 0">
                    <joint name="left_finger_slide" type="slide" axis="0 1 0" range="0 0.025"/>
                    <geom type="box" pos="0.025 0.012 0" size="0.025 0.004 0.006" material="finger"/>
                  </body>
                  <body name="right_finger" pos="0.012 -0.015 0">
                    <joint name="right_finger_slide" type="slide" axis="0 -1 0" range="0 0.025"/>
                    <geom type="box" pos="0.025 -0.012 0" size="0.025 0.004 0.006" material="finger"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def prepare_model(base_height: float) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, int]]:
    model = mujoco.MjModel.from_xml_string(build_xml(base_height))
    data = mujoco.MjData(model)
    ids = {
        "tcp": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"),
        "goal_site": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "goal_site"),
        "cube_joint": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint"),
        "shoulder_pan": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan"),
        "shoulder_lift": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_lift"),
        "elbow_flex": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex"),
        "wrist_flex": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex"),
        "wrist_roll": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll"),
        "left_finger": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_finger_slide"),
        "right_finger": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger_slide"),
    }
    return model, data, ids


def configure_viewer_camera(viewer, base_height: float) -> None:
    viewer.cam.lookat[:] = np.array([0.18, 0.0, base_height + 0.10], dtype=np.float64)
    viewer.cam.distance = 1.15
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -32.0


def set_arm_state(model: mujoco.MjModel, data: mujoco.MjData, ids: dict[str, int], joint_state: np.ndarray) -> None:
    qpos = data.qpos
    qpos[model.jnt_qposadr[ids["shoulder_pan"]]] = np.deg2rad(joint_state[0])
    qpos[model.jnt_qposadr[ids["shoulder_lift"]]] = np.deg2rad(joint_state[1])
    qpos[model.jnt_qposadr[ids["elbow_flex"]]] = np.deg2rad(joint_state[2])
    qpos[model.jnt_qposadr[ids["wrist_flex"]]] = np.deg2rad(joint_state[3])
    qpos[model.jnt_qposadr[ids["wrist_roll"]]] = np.deg2rad(joint_state[4])
    finger_slide = 0.003 + 0.022 * float(np.clip(joint_state[5] / 100.0, 0.0, 1.0))
    qpos[model.jnt_qposadr[ids["left_finger"]]] = finger_slide
    qpos[model.jnt_qposadr[ids["right_finger"]]] = finger_slide


def set_cube_pose(model: mujoco.MjModel, data: mujoco.MjData, ids: dict[str, int], pos: np.ndarray) -> None:
    adr = model.jnt_qposadr[ids["cube_joint"]]
    data.qpos[adr : adr + 7] = np.array([pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def render_frame(renderer: mujoco.Renderer, data: mujoco.MjData, base_height: float) -> np.ndarray:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.array([0.18, 0.0, base_height + 0.08], dtype=np.float64)
    camera.distance = 1.0
    camera.azimuth = 140.0
    camera.elevation = -45.0
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def sample_positions(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    while True:
        obj = np.array([rng.uniform(0.18, 0.28), rng.uniform(-0.12, 0.12), TABLE_Z], dtype=np.float64)
        goal = np.array([rng.uniform(0.10, 0.25), rng.uniform(-0.18, 0.18), TABLE_Z], dtype=np.float64)
        if np.linalg.norm(obj[:2] - goal[:2]) >= 0.14:
            return obj, goal


def action_limits(model: mujoco.MjModel, ids: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    lower = []
    upper = []
    for joint_name in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]:
        low, high = model.jnt_range[ids[joint_name]]
        lower.append(np.rad2deg(low))
        upper.append(np.rad2deg(high))
    lower.append(0.0)
    upper.append(100.0)
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def update_cube_attachment(
    attached: bool,
    cube_pos: np.ndarray,
    tcp_pos: np.ndarray,
    action: np.ndarray,
    goal_pos: np.ndarray,
) -> tuple[bool, np.ndarray]:
    grip = float(action[5])
    tcp_to_cube = np.linalg.norm(tcp_pos - (cube_pos - ATTACH_OFFSET))
    if attached:
        if grip > GRIP_OPEN_THRESHOLD:
            released = np.array([tcp_pos[0], tcp_pos[1], TABLE_Z], dtype=np.float64)
            if np.linalg.norm(released[:2] - goal_pos[:2]) < SUCCESS_XY_THRESHOLD:
                released[:2] = goal_pos[:2]
            return False, released
        return True, tcp_pos + ATTACH_OFFSET
    if grip < GRIP_CLOSE_THRESHOLD and tcp_to_cube < GRASP_DISTANCE_THRESHOLD:
        return True, tcp_pos + ATTACH_OFFSET
    return False, cube_pos


def check_success(attached: bool, cube_pos: np.ndarray, goal_pos: np.ndarray) -> bool:
    if attached:
        return False
    return np.linalg.norm(cube_pos[:2] - goal_pos[:2]) < SUCCESS_XY_THRESHOLD and abs(cube_pos[2] - TABLE_Z) < 1e-3


def resolve_checkpoint(path_hint: str | None) -> Path:
    if path_hint:
        return Path(path_hint).expanduser().resolve()
    return (Path("outputs/train/minimal_vla") / "checkpoint.pt").resolve()


def main() -> None:
    args = parse_args()
    app_cfg = load_app_config(args.config)
    show_viewer = app_cfg.eval.show_viewer
    if args.show_viewer:
        show_viewer = True
    if args.hide_viewer:
        show_viewer = False
    maybe_reexec_with_mjpython(show_viewer)

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    device_name = args.device or app_cfg.eval.device
    device = parse_device(device_name)

    dataset_meta = checkpoint["dataset"]
    if dataset_meta.get("data_alignment") != DATA_ALIGNMENT:
        print("warning=checkpoint predates the dataset-alignment adapter; retrain before judging eval behavior")

    cfg_dict = dict(checkpoint["model_config"])
    if args.n_action_steps is not None:
        cfg_dict["n_action_steps"] = args.n_action_steps
    if args.num_denoise_steps is not None:
        cfg_dict["num_denoise_steps"] = args.num_denoise_steps
    policy = MinimalVLAPolicy(MinimalVLAConfig(**cfg_dict)).to(device)
    policy.load_state_dict(checkpoint["model_state"], strict=True)
    policy.eval()

    state_mean = torch.tensor(checkpoint["normalization"]["state_mean"], dtype=torch.float32, device=device)
    state_std = torch.tensor(checkpoint["normalization"]["state_std"], dtype=torch.float32, device=device)
    action_mean = torch.tensor(checkpoint["normalization"]["action_mean"], dtype=torch.float32, device=device)
    action_std = torch.tensor(checkpoint["normalization"]["action_std"], dtype=torch.float32, device=device)
    language_tokens, language_mask = tokenize_task(dataset_meta["task"], cfg_dict["max_language_tokens"])
    language_tokens = language_tokens.unsqueeze(0).to(device)
    language_mask = language_mask.unsqueeze(0).to(device)

    base_height = float(dataset_meta.get("base_height", app_cfg.eval.base_height))
    height = int(dataset_meta["image_height"])
    width = int(dataset_meta["image_width"])
    episodes = args.episodes if args.episodes is not None else app_cfg.eval.episodes
    max_steps = args.max_steps if args.max_steps is not None else app_cfg.eval.max_steps

    model, data, ids = prepare_model(base_height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    lower, upper = action_limits(model, ids)
    rng = np.random.default_rng(app_cfg.eval.seed)
    successes = 0

    if show_viewer:
        viewer_cm = mujoco.viewer.launch_passive(model, data)
    else:
        viewer_cm = None

    try:
        if viewer_cm is not None:
            viewer = viewer_cm.__enter__()
            configure_viewer_camera(viewer, base_height)
        else:
            viewer = None

        for episode_index in range(episodes):
            policy.reset()
            object_pos, goal_pos = sample_positions(rng)
            model.site_pos[ids["goal_site"]] = goal_pos
            current_state = HOME_STATE.copy()
            attached = False
            cube_pos = object_pos.copy()
            success = False

            for _ in range(max_steps):
                set_arm_state(model, data, ids, current_state)
                set_cube_pose(model, data, ids, cube_pos)
                mujoco.mj_forward(model, data)
                image = render_frame(renderer, data, base_height)

                state_tensor = torch.tensor(current_state, dtype=torch.float32, device=device).unsqueeze(0)
                state_tensor = (state_tensor - state_mean) / state_std
                image_tensor = to_image_tensor(image).unsqueeze(0).to(device)
                batch = {
                    "observation.state": state_tensor,
                    "observation.images": [image_tensor],
                    "language_tokens": language_tokens,
                    "language_attention_mask": language_mask,
                }
                with torch.inference_mode():
                    action = policy.select_action(batch)
                action = action * action_std + action_mean
                current_state = action.squeeze(0).detach().cpu().numpy().astype(np.float64)
                current_state = np.clip(current_state, lower, upper)

                set_arm_state(model, data, ids, current_state)
                mujoco.mj_forward(model, data)
                tcp_pos = data.site_xpos[ids["tcp"]].copy()
                attached, cube_pos = update_cube_attachment(attached, cube_pos, tcp_pos, current_state, goal_pos)
                set_cube_pose(model, data, ids, cube_pos)
                mujoco.mj_forward(model, data)

                if viewer is not None:
                    viewer.sync()
                    if not viewer.is_running():
                        viewer = None
                    elif app_cfg.eval.step_sleep > 0:
                        time.sleep(app_cfg.eval.step_sleep)

                if check_success(attached, cube_pos, goal_pos):
                    success = True
                    break

            successes += int(success)
            print(f"episode={episode_index} success={int(success)} cube={cube_pos.round(4).tolist()} goal={goal_pos.round(4).tolist()}")

        print(f"checkpoint={checkpoint_path}")
        print(f"episodes={episodes}")
        print(f"successes={successes}")
        print(f"success_rate={successes / episodes:.3f}")
        print(f"n_action_steps={policy.config.n_action_steps}")
        print(f"num_denoise_steps={policy.config.num_denoise_steps}")
    finally:
        renderer.close()
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()

