from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import imageio
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from config import DEFAULT_PRESET, DEFAULT_WORLD_BRIEF_PATH, TRAINING_PRESETS, VIDEOS_DIR, ensure_artifact_dirs
from env import VLADroneEnv
from semantic_engine import build_world_brief


VIDEO_NAME = "vla_drone_cinematic.mp4"
FPS = 30


def _ensure_world_brief() -> Path:
    if not DEFAULT_WORLD_BRIEF_PATH.exists():
        build_world_brief(DEFAULT_WORLD_BRIEF_PATH.parent)
    return DEFAULT_WORLD_BRIEF_PATH


def _default_model_path() -> Path:
    return VIDEOS_DIR.parent / "models" / "ppo_vla" / "ppo_vla_final.zip"


def render_view(pc: int, target_pos, cam_pos, up=(0, 0, 1), fov: float = 75, width: int = 640, height: int = 360) -> np.ndarray:
    view = p.computeViewMatrix(cam_pos, target_pos, up, physicsClientId=pc)
    proj = p.computeProjectionMatrixFOV(fov, width / height, 0.1, 80, physicsClientId=pc)
    _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=pc)
    return np.array(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]


def compose_frame(env: VLADroneEnv, pc: int, step: int, total_reward: float, collisions: int) -> np.ndarray:
    cp = env._chaser_pos
    lp = env._leader_pos_cur
    yaw = env._chaser_yaw
    dist = float(np.linalg.norm(lp - cp))
    clip_score = float(env._last_clip_score)
    nearest_obs, nearest_cls, _ = env._nearest_obs(cp)

    behind_offset = np.array([-6 * math.cos(yaw), -6 * math.sin(yaw), -1.5])
    cam1_pos = (cp + behind_offset).tolist()
    cam1_look = (cp + np.array([4 * math.cos(yaw), 4 * math.sin(yaw), 0.5])).tolist()
    frame1 = render_view(pc, cam1_look, cam1_pos, fov=85, width=640, height=360)

    mid = ((cp + lp) / 2).tolist()
    span = max(dist * 0.7, 12.0)
    cam2 = [mid[0], mid[1], mid[2] + span]
    frame2 = render_view(pc, mid, cam2, up=(1, 0, 0), fov=70, width=640, height=180)

    fpv_pos = (cp + np.array([0.25 * math.cos(yaw), 0.25 * math.sin(yaw), -0.1])).tolist()
    fpv_look = (cp + np.array([8 * math.cos(yaw), 8 * math.sin(yaw), 0.0])).tolist()
    frame3 = render_view(pc, fpv_look, fpv_pos, fov=100, width=640, height=180)

    frame_wide = np.hstack([frame1, np.vstack([frame2, frame3])])

    img = Image.fromarray(frame_wide)
    draw = ImageDraw.Draw(img)
    width, height = img.size

    if nearest_obs < env.LETHAL_DIST * 2:
        status_color, status = (255, 50, 50), "DANGER"
    elif nearest_obs < env.WARN_DIST:
        status_color, status = (255, 200, 0), "WARNING"
    else:
        status_color, status = (0, 230, 80), "SAFE"

    draw.rectangle([8, 8, 310, 145], fill=(0, 0, 0, 180))
    info_lines = [
        ("CHASE CAM", (0, 200, 255)),
        (f"Step {step:4d}/{env.MAX_STEPS}", (200, 200, 200)),
        (f"Dist to leader: {dist:5.2f} m", (0, 230, 80) if dist < 6 else (255, 180, 0)),
        (f"Nearest obs:   {nearest_obs:5.2f} m  [{nearest_cls[:4]}]", status_color),
        (f"CLIP risk:     {clip_score:.3f}", status_color),
        (f"Status: {status}", status_color),
        (f"Reward:  {total_reward:+8.2f}", (180, 180, 255)),
        (f"Collisions: {collisions}", (255, 80, 80) if collisions > 0 else (0, 230, 80)),
    ]
    for idx, (text, color) in enumerate(info_lines):
        draw.text((14, 12 + idx * 16), text, fill=color)

    draw.line([(640, 0), (640, height)], fill=(60, 60, 60), width=2)
    draw.line([(640, 180), (1280, 180)], fill=(60, 60, 60), width=2)
    draw.rectangle([642, 2, 780, 18], fill=(0, 0, 0, 160))
    draw.text((645, 3), "TOP-DOWN", fill=(180, 180, 180))
    draw.rectangle([642, 182, 750, 198], fill=(0, 0, 0, 160))
    draw.text((645, 183), "FPV CAM", fill=(180, 180, 255))

    def world_to_topdown(wx: float, wy: float) -> tuple[int, int]:
        center_x, center_y = mid[0], mid[1]
        scale = 180 / (span * 2)
        px = int(640 + (wx - center_x) * scale + 320)
        py = int(90 - (wy - center_y) * scale)
        return max(641, min(1279, px)), max(0, min(179, py))

    cx_px, cy_px = world_to_topdown(float(cp[0]), float(cp[1]))
    lx_px, ly_px = world_to_topdown(float(lp[0]), float(lp[1]))
    draw.ellipse([cx_px - 5, cy_px - 5, cx_px + 5, cy_px + 5], fill=(0, 100, 255))
    draw.ellipse([lx_px - 5, ly_px - 5, lx_px + 5, ly_px + 5], fill=(255, 60, 60))
    draw.line([(cx_px, cy_px), (lx_px, ly_px)], fill=(255, 255, 100), width=1)

    bar_width = int(np.clip(dist / 14.0, 0.0, 1.0) * 580)
    draw.rectangle([8, height - 20, 590, height - 8], fill=(30, 30, 30))
    bar_color = (0, 200, 80) if dist < 5 else (255, 200, 0) if dist < 8 else (220, 60, 60)
    draw.rectangle([8, height - 20, 8 + bar_width, height - 8], fill=bar_color)
    draw.text((8, height - 22), f"Leader dist: {dist:.1f}m", fill=(200, 200, 200))
    return np.array(img)


def render_video(model_path: str | Path | None = None, max_steps: int | None = None) -> Path:
    artifact_dirs = ensure_artifact_dirs()
    world_brief_path = _ensure_world_brief()
    model_path = Path(model_path) if model_path is not None else _default_model_path()
    if not model_path.exists():
        raise FileNotFoundError(f"PPO-VLA model not found at {model_path}. Run train_suite.py first.")

    model = PPO.load(str(model_path))
    env = VLADroneEnv(render_mode="rgb_array", world_brief_path=world_brief_path)
    obs, _ = env.reset()
    done = False
    frames = []
    step = 0
    total_reward = 0.0
    collisions = 0
    limit = env.MAX_STEPS if max_steps is None else min(max_steps, env.MAX_STEPS)
    pc = env.physics_client_id
    assert pc is not None

    while not done and step < limit:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        total_reward += float(reward)
        collisions += int(info.get("collision", False))
        step += 1
        frames.append(compose_frame(env, pc, step, total_reward, collisions))

    env.close()
    if not frames:
        raise RuntimeError("No frames were captured for video rendering.")

    output_path = artifact_dirs["videos"] / VIDEO_NAME
    height, width = frames[0].shape[:2]
    width = (width // 16) * 16
    height = (height // 16) * 16
    cropped_frames = [frame[:height, :width] for frame in frames]
    with imageio.get_writer(output_path, fps=FPS, codec="libx264", quality=9, macro_block_size=16) as writer:
        for frame in cropped_frames:
            writer.append_data(frame)

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"Video saved: {output_path}")
    print(f"  Frames: {len(cropped_frames)}  |  Duration: {len(cropped_frames) / FPS:.1f}s")
    print(f"  Resolution: {width}x{height}  |  Size: {size_mb:.1f} MB")
    print(f"  Total reward: {total_reward:.2f}  |  Collisions: {collisions}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the PPO-VLA cinematic pursuit video.")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(TRAINING_PRESETS))
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    max_steps = args.max_steps
    if max_steps is None:
        max_steps = int(TRAINING_PRESETS[args.preset]["video_max_steps"])
    render_video(model_path=args.model_path, max_steps=max_steps)


if __name__ == "__main__":
    main()
