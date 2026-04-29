from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Dict, Iterable, Tuple

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw
from gymnasium import spaces

from config import DEFAULT_WORLD_BRIEF_PATH, PHYSICS_RISK, WORLD_CONFIG

try:
    from pyvirtualdisplay import Display
except Exception:  # pragma: no cover - optional dependency at runtime
    Display = None


_DISPLAY = None


def _ensure_virtual_display() -> None:
    global _DISPLAY
    if _DISPLAY is not None or Display is None:
        return
    try:
        _DISPLAY = Display(visible=False, size=(1280, 720))
        _DISPLAY.start()
    except Exception:
        _DISPLAY = None


def _fallback_world_brief() -> Dict[str, object]:
    obstacle_risk = {}
    for name, score in PHYSICS_RISK.items():
        obstacle_risk[name] = {
            "score": float(score),
            "clip_risk": float(score),
            "physics_risk": float(score),
            "p_danger": float(score),
            "p_safe": float(1.0 - score),
            "recommended_clearance_m": round(max(0.8, score * 5.5), 1),
        }
    return {
        "env_config": WORLD_CONFIG,
        "mission": "Chase and follow the target drone maintaining a safe optimal distance.",
        "obstacle_risk": obstacle_risk,
    }


def load_world_brief(world_brief_path: str | Path | None = None) -> Dict[str, object]:
    path = Path(world_brief_path) if world_brief_path is not None else DEFAULT_WORLD_BRIEF_PATH
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    warnings.warn(
        f"world_brief.json not found at {path}. Falling back to built-in physics prior values.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _fallback_world_brief()


def render_telemetry_hud(frame_rgb: np.ndarray, info: Dict[str, float], episode_step: int, max_steps: int) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    width, height = img.size

    overlay = Image.new("RGBA", (width, 58), (0, 0, 0, 175))
    img.paste(overlay, (0, 0), overlay)
    draw.text(
        (10, 6),
        "RAPTOR-VLA  |  PPO/DDPG/DQN + CLIP Semantic Critic  |  PyBullet",
        fill=(240, 246, 252, 255),
    )

    dist = info.get("dist_to_leader", info.get("distance", 0.0))
    head_dot = info.get("heading_dot", 0.0)
    vel_diff_norm = info.get("vel_diff_norm", 0.0)
    clip_score = info.get("clip_score", 0.5)
    reward_total = info.get("r_total", 0.0)
    collision = bool(info.get("collision", False))

    metrics = [
        (f"Dist  {dist:>5.2f}m", (100, 220, 100) if dist < 6 else (255, 130, 60)),
        (f"Head  {head_dot:>+.3f}", (88, 166, 255) if head_dot > 0.7 else (255, 200, 60)),
        (f"VMatch {1 - vel_diff_norm:>.2f}", (180, 255, 180) if vel_diff_norm < 0.4 else (255, 160, 80)),
        (f"Risk  {clip_score:>.3f}", (180, 140, 255)),
        (f"R_tot {reward_total:>+.3f}", (88, 166, 255)),
    ]
    if collision:
        metrics.append(("!! COLLISION !!", (255, 60, 60)))

    x_pos = 10
    for text, color in metrics:
        draw.text((x_pos, 36), text, fill=(*color, 255))
        x_pos += max(110, len(text) * 8 + 10)

    pct = episode_step / max(1, max_steps)
    x1, y1, x2, y2 = int(width * 0.01), height - 5, int(width * 0.99), height - 1
    draw.rectangle([x1, y1, x2, y2], fill=(48, 54, 61, 220))
    draw.rectangle([x1, y1, x1 + int((x2 - x1) * pct), y2], fill=(88, 166, 255, 255))

    if clip_score >= 0.80:
        critic_text, critic_color = f"L-Critic: Safe tracking   [Risk:{clip_score:.2f}]", (63, 185, 80)
    elif clip_score >= 0.60:
        critic_text, critic_color = f"L-Critic: Good pursuit    [Risk:{clip_score:.2f}]", (200, 210, 60)
    elif clip_score >= 0.40:
        critic_text, critic_color = f"L-Critic: Adjusting...    [Risk:{clip_score:.2f}]", (255, 165, 60)
    elif clip_score >= 0.25:
        critic_text, critic_color = f"L-Critic: Risky manoeuvre [Risk:{clip_score:.2f}]", (255, 100, 30)
    else:
        critic_text, critic_color = f"L-Critic: TARGET LOST!    [Risk:{clip_score:.2f}]", (248, 60, 60)

    critic_width = len(critic_text) * 7 + 18
    left = width - critic_width - 8
    draw.rectangle([left, height - 46, width - 8, height - 14], fill=(15, 15, 15, 200), outline=(*critic_color, 255))
    draw.text((left + 6, height - 40), critic_text, fill=(*critic_color, 255))
    return np.array(img.convert("RGB"))


class DroneEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    OBS_DIM = 20
    ACT_DIM = 4
    MAX_STEPS = 512
    DT = 1.0 / 30.0
    CHASER_SPEED = 6.0
    LEADER_SPEED = 3.5
    TARGET_DIST = 3.5
    LETHAL_DIST = 0.50
    SAFE_DIST = 1.30
    WARN_DIST = 3.0
    WORLD_BOUNDS = 14.0
    REL_SCALE = WORLD_BOUNDS * 2.0
    W_DIST = 0.40
    W_HEAD = 0.20
    W_VEL = 0.15
    W_SEM = 0.25
    COLLISION_PENALTY = -50.0
    NEAR_MISS_SCALE = -5.0
    SEMANTIC_UPDATE_INTERVAL = 4
    CHASSIS_R = 0.18
    CHASSIS_H = 0.04
    ARM_LEN = 0.28
    ARM_R = 0.025
    ROTOR_R = 0.11
    ROTOR_H = 0.015
    ROTOR_SPIN = 12.0
    FPV_W = 224
    FPV_H = 224
    FPV_OFFSET = np.array([CHASSIS_R, 0.0, 0.02])

    def __init__(
        self,
        render_mode: str | None = None,
        world_brief_path: str | Path | None = None,
        use_semantics: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        _ensure_virtual_display()
        self.render_mode = render_mode
        self.use_semantics = use_semantics
        self.world_brief_path = Path(world_brief_path) if world_brief_path is not None else DEFAULT_WORLD_BRIEF_PATH
        self._initial_seed = seed
        self._pc: int | None = None
        self._connected = False
        self._episode = 0
        self._step_n = 0
        self._traj_t = 0.0
        self._chaser_yaw = 0.0
        self._rotor_phase = 0.0
        self._last_clip_score = 0.5
        self._last_info: Dict[str, float] = {}
        self._debug_text_id = -1
        self._intent_line_id = -1
        self._ground_id = -1
        self._obstacle_ids: list[int] = []
        self._obs_data: list[tuple[np.ndarray, float, float, str]] = []
        self.chaser_traj: list[np.ndarray] = []
        self.leader_traj: list[np.ndarray] = []
        self.reward_log = {"dist": [], "head": [], "vel": [], "sem": [], "total": []}
        self.dist_log: list[float] = []
        self.collision_log: list[float] = []
        self._world_brief = load_world_brief(self.world_brief_path)
        self._risk_table = {
            name: float(values["score"])
            for name, values in self._world_brief["obstacle_risk"].items()
        }

        lo = np.full(self.OBS_DIM, -np.inf, dtype=np.float32)
        hi = np.full(self.OBS_DIM, np.inf, dtype=np.float32)
        lo[16], hi[16] = -1.0, 1.0
        lo[17], hi[17] = 0.0, 1.0
        lo[18], hi[18] = 0.0, 1.0
        lo[19], hi[19] = 0.0, 1.0
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.ACT_DIM,), dtype=np.float32)

    @property
    def physics_client_id(self) -> int | None:
        return self._pc

    def _connect(self) -> None:
        if self._connected:
            return
        self._pc = p.connect(p.DIRECT)
        self._connected = True
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self._pc)
        p.setGravity(0, 0, -9.81, physicsClientId=self._pc)
        p.setTimeStep(self.DT, physicsClientId=self._pc)

    def _disconnect(self) -> None:
        if self._pc is None:
            return
        try:
            p.disconnect(physicsClientId=self._pc)
        except Exception:
            pass
        self._pc = None
        self._connected = False

    def _make_drone(self, pos: Iterable[float], color: list[float]) -> tuple[int, list[int]]:
        pc = self._pc
        assert pc is not None
        body_ids: list[int] = []

        chassis_cs = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=self.CHASSIS_R,
            height=self.CHASSIS_H,
            physicsClientId=pc,
        )
        chassis_vs = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=self.CHASSIS_R,
            length=self.CHASSIS_H,
            rgbaColor=color,
            physicsClientId=pc,
        )
        chassis_id = p.createMultiBody(0, chassis_cs, chassis_vs, list(pos), physicsClientId=pc)
        body_ids.append(chassis_id)

        rotor_color = [0.15, 0.15, 0.15, 0.85]
        arm_color = [0.22, 0.22, 0.22, 1.0]
        for ang_deg in [45, 135, 225, 315]:
            ang = math.radians(ang_deg)
            tip_x = pos[0] + self.ARM_LEN * math.cos(ang)
            tip_y = pos[1] + self.ARM_LEN * math.sin(ang)
            arm_x = pos[0] + (self.ARM_LEN / 2.0) * math.cos(ang)
            arm_y = pos[1] + (self.ARM_LEN / 2.0) * math.sin(ang)
            arm_orn = p.getQuaternionFromEuler([0, math.pi / 2, ang])

            arm_vs = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.ARM_R,
                length=self.ARM_LEN,
                rgbaColor=arm_color,
                physicsClientId=pc,
            )
            arm_cs = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.ARM_R,
                height=self.ARM_LEN,
                physicsClientId=pc,
            )
            arm_id = p.createMultiBody(0, arm_cs, arm_vs, [arm_x, arm_y, pos[2]], arm_orn, physicsClientId=pc)
            body_ids.append(arm_id)

            rotor_vs = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=self.ROTOR_R,
                length=self.ROTOR_H,
                rgbaColor=rotor_color,
                physicsClientId=pc,
            )
            rotor_cs = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=self.ROTOR_R * 0.5,
                height=self.ROTOR_H,
                physicsClientId=pc,
            )
            rotor_id = p.createMultiBody(
                0,
                rotor_cs,
                rotor_vs,
                [tip_x, tip_y, pos[2] + self.CHASSIS_H],
                physicsClientId=pc,
            )
            body_ids.append(rotor_id)
        return chassis_id, body_ids

    def _set_pos(self, body_id: int, pos: np.ndarray, yaw: float = 0.0) -> None:
        assert self._pc is not None
        orn = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        p.resetBasePositionAndOrientation(body_id, pos.tolist(), orn, physicsClientId=self._pc)

    def _sync_drone(self, chassis_id: int, all_ids: list[int], pos: np.ndarray, yaw: float) -> None:
        assert self._pc is not None
        self._set_pos(chassis_id, pos, yaw)
        idx = 1
        for ang_deg in [45, 135, 225, 315]:
            ang = math.radians(ang_deg) + yaw
            tip_x = pos[0] + self.ARM_LEN * math.cos(ang)
            tip_y = pos[1] + self.ARM_LEN * math.sin(ang)
            arm_x = pos[0] + (self.ARM_LEN / 2.0) * math.cos(ang)
            arm_y = pos[1] + (self.ARM_LEN / 2.0) * math.sin(ang)
            arm_orn = p.getQuaternionFromEuler([0, math.pi / 2, ang])
            p.resetBasePositionAndOrientation(all_ids[idx], [arm_x, arm_y, pos[2]], arm_orn, physicsClientId=self._pc)
            p.resetBasePositionAndOrientation(
                all_ids[idx + 1],
                [tip_x, tip_y, pos[2] + self.CHASSIS_H],
                p.getQuaternionFromEuler([0, 0, 0]),
                physicsClientId=self._pc,
            )
            idx += 2

    def _build_world(self) -> None:
        assert self.np_random is not None
        assert self._pc is not None
        self._ground_id = p.loadURDF("plane.urdf", physicsClientId=self._pc)
        self._obstacle_ids = []
        self._obs_data = []
        rng = self.np_random

        for _ in range(WORLD_CONFIG["obstacles"]["buildings"]["count"]):
            x, y = rng.uniform(-12.0, 12.0, size=2)
            if np.linalg.norm([x, y]) < 5.0:
                scale = 6.0 / (np.linalg.norm([x, y]) + 1e-8)
                x, y = x * scale, y * scale
            height = float(rng.uniform(4.0, 10.0))
            width = float(rng.uniform(1.5, 3.5))
            cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[width / 2, width / 2, height / 2], physicsClientId=self._pc)
            vs = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[width / 2, width / 2, height / 2],
                rgbaColor=[0.42, 0.44, 0.50, 0.96],
                physicsClientId=self._pc,
            )
            body_id = p.createMultiBody(0, cs, vs, [x, y, height / 2], physicsClientId=self._pc)
            self._obstacle_ids.append(body_id)
            self._obs_data.append((np.array([x, y, height / 2]), max(width / 2, 0.75) + 0.4, height, "buildings"))

        for _ in range(WORLD_CONFIG["obstacles"]["columns"]["count"]):
            x, y = rng.uniform(-13.0, 13.0, size=2)
            if np.linalg.norm([x, y]) < 4.0:
                scale = 5.0 / (np.linalg.norm([x, y]) + 1e-8)
                x, y = x * scale, y * scale
            height = float(rng.uniform(2.0, 6.0))
            radius = float(rng.uniform(0.2, 0.6))
            cs = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=self._pc)
            vs = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=[0.6, 0.5, 0.3, 0.9],
                physicsClientId=self._pc,
            )
            body_id = p.createMultiBody(0, cs, vs, [x, y, height / 2], physicsClientId=self._pc)
            self._obstacle_ids.append(body_id)
            self._obs_data.append((np.array([x, y, height / 2]), radius + 0.4, height, "columns"))

        for _ in range(WORLD_CONFIG["obstacles"]["trees"]["count"]):
            x, y = rng.uniform(-13.0, 13.0, size=2)
            if np.linalg.norm([x, y]) < 4.0:
                scale = 5.0 / (np.linalg.norm([x, y]) + 1e-8)
                x, y = x * scale, y * scale
            trunk_h = float(rng.uniform(1.0, 4.0))
            canopy_r = float(rng.uniform(0.8, 1.8))
            trunk_cs = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.15, height=trunk_h, physicsClientId=self._pc)
            trunk_vs = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=0.15,
                length=trunk_h,
                rgbaColor=[0.35, 0.22, 0.1, 1.0],
                physicsClientId=self._pc,
            )
            trunk_id = p.createMultiBody(0, trunk_cs, trunk_vs, [x, y, trunk_h / 2], physicsClientId=self._pc)
            canopy_cs = p.createCollisionShape(p.GEOM_SPHERE, radius=canopy_r * 0.6, physicsClientId=self._pc)
            canopy_vs = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=canopy_r,
                rgbaColor=[0.18, 0.55, 0.18, 1.0],
                physicsClientId=self._pc,
            )
            canopy_center_z = trunk_h + canopy_r * 0.7
            canopy_id = p.createMultiBody(0, canopy_cs, canopy_vs, [x, y, canopy_center_z], physicsClientId=self._pc)
            self._obstacle_ids.extend([trunk_id, canopy_id])
            self._obs_data.append((np.array([x, y, canopy_center_z]), canopy_r + 0.4, trunk_h + canopy_r, "trees"))

    def _compute_leader_pos(self, t: float) -> np.ndarray:
        assert self.np_random is not None
        noise_xy = self.np_random.normal(0.0, 0.06, size=2)
        noise_z = float(self.np_random.normal(0.0, 0.03))
        x = 8.0 * math.sin(2.0 * t * self.LEADER_SPEED * 0.08 + math.pi / 4.0) + float(noise_xy[0])
        y = 8.0 * math.sin(3.0 * t * self.LEADER_SPEED * 0.08) + float(noise_xy[1])
        z = 4.0 + 3.5 * math.sin(1.0 * t * self.LEADER_SPEED * 0.06) + noise_z
        return np.array(
            [
                float(np.clip(x, -self.WORLD_BOUNDS, self.WORLD_BOUNDS)),
                float(np.clip(y, -self.WORLD_BOUNDS, self.WORLD_BOUNDS)),
                float(np.clip(z, 1.5, 11.0)),
            ],
            dtype=np.float64,
        )

    def _leader_vel(self, t: float, dt: float = 0.01) -> np.ndarray:
        return (self._compute_leader_pos(t + dt) - self._compute_leader_pos(t - dt)) / (2 * dt)

    def _fpv(self) -> np.ndarray:
        assert self._pc is not None
        cp = self._chaser_pos
        fwd_dir = np.array([math.cos(self._chaser_yaw), math.sin(self._chaser_yaw), 0.0])
        cam_pos = cp + self.FPV_OFFSET[0] * fwd_dir + np.array([0.0, 0.0, self.FPV_OFFSET[2]])
        to_leader = self._leader_pos_cur - cam_pos
        norm = np.linalg.norm(to_leader)
        if norm < 0.01:
            look_target = cam_pos + fwd_dir
        else:
            look_target = cam_pos + to_leader / norm * 5.0
        view = p.computeViewMatrix(cam_pos.tolist(), look_target.tolist(), [0, 0, 1], physicsClientId=self._pc)
        proj = p.computeProjectionMatrixFOV(90, 1.0, 0.08, 100.0, physicsClientId=self._pc)
        _, _, rgba, _, _ = p.getCameraImage(
            self.FPV_W,
            self.FPV_H,
            view,
            proj,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self._pc,
        )
        return np.array(rgba, dtype=np.uint8).reshape(self.FPV_H, self.FPV_W, 4)[:, :, :3]

    def _nearest_obs(self, pos: np.ndarray) -> Tuple[float, str, float]:
        best_dist = self.REL_SCALE
        best_cls = "open_sky"
        best_risk = self._risk_table.get("open_sky", 0.02)
        for center, radius, height, cls_name in self._obs_data:
            horiz = max(0.0, np.linalg.norm(pos[:2] - center[:2]) - radius)
            in_height = pos[2] < height + 0.5
            if in_height:
                dist = horiz
            else:
                vert = max(0.0, pos[2] - (height + 0.5))
                dist = math.sqrt(horiz ** 2 + vert ** 2)
            if dist < best_dist:
                best_dist = dist
                best_cls = cls_name
                best_risk = self._risk_table.get(cls_name, 0.5)
        return float(best_dist), best_cls, float(best_risk)

    def _semantic_score(self, pos: np.ndarray) -> float:
        if not self.use_semantics:
            return 0.0
        dist, _, base_risk = self._nearest_obs(pos)
        if dist <= self.LETHAL_DIST:
            prox = 1.0
        elif dist >= self.WARN_DIST:
            prox = 0.0
        else:
            prox = (self.WARN_DIST - dist) / (self.WARN_DIST - self.LETHAL_DIST)
            prox = prox ** 2
        return float(np.clip(base_risk * prox, 0.0, 1.0))

    def _collision_detected(self, analytical_dist: float) -> bool:
        if analytical_dist < self.LETHAL_DIST:
            return True
        if self._pc is None:
            return False
        bodies = self._obstacle_ids + ([self._ground_id] if self._ground_id >= 0 else [])
        for body_id in bodies:
            contacts = p.getContactPoints(bodyA=self._chaser_id, bodyB=body_id, physicsClientId=self._pc)
            if contacts:
                return True
        return False

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=self._initial_seed if seed is None else seed)
        self._disconnect()
        self._connect()
        self._world_brief = load_world_brief(self.world_brief_path)
        self._risk_table = {
            name: float(values["score"])
            for name, values in self._world_brief["obstacle_risk"].items()
        }

        self._episode += 1
        self._step_n = 0
        self._traj_t = 0.0
        self._chaser_yaw = 0.0
        self._rotor_phase = 0.0
        self._last_clip_score = 0.5 if self.use_semantics else 0.0
        self._last_info = {}
        self.chaser_traj.clear()
        self.leader_traj.clear()
        for key in self.reward_log:
            self.reward_log[key].clear()
        self.dist_log.clear()
        self.collision_log.clear()

        self._build_world()
        leader_pos = self._compute_leader_pos(0.0)
        chaser_pos = leader_pos + np.array([-4.0, 0.0, 0.0])
        self._leader_id, self._leader_parts = self._make_drone(leader_pos.tolist(), [1.0, 0.15, 0.15, 1.0])
        self._chaser_id, self._chaser_parts = self._make_drone(chaser_pos.tolist(), [0.15, 0.45, 1.0, 1.0])
        self._leader_pos_cur = leader_pos.copy()
        self._leader_vel_cur = self._leader_vel(0.0)
        self._chaser_pos = chaser_pos.copy()
        self._chaser_vel = np.zeros(3, dtype=np.float64)
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self) -> np.ndarray:
        rel = self._leader_pos_cur - self._chaser_pos
        dist = float(np.linalg.norm(rel))
        forward = np.array([math.cos(self._chaser_yaw), math.sin(self._chaser_yaw), 0.0])
        to_leader = rel / (dist + 1e-8)
        heading_dot = float(np.dot(forward, to_leader))
        vel_diff_norm = float(
            np.clip(
                np.linalg.norm(self._chaser_vel - self._leader_vel_cur) / (self.CHASER_SPEED + self.LEADER_SPEED),
                0.0,
                1.0,
            )
        )
        obs = np.concatenate(
            [
                self._chaser_pos / self.WORLD_BOUNDS,
                self._chaser_vel / self.CHASER_SPEED,
                self._leader_pos_cur / self.WORLD_BOUNDS,
                self._leader_vel_cur / self.LEADER_SPEED,
                rel / self.REL_SCALE,
                [dist / self.REL_SCALE],
                [heading_dot],
                [vel_diff_norm],
                [self._last_clip_score],
                [self._step_n / self.MAX_STEPS],
            ]
        )
        return obs.astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        assert self._pc is not None
        action = np.asarray(action, dtype=np.float32)
        self._step_n += 1

        prev_leader = self._leader_pos_cur.copy()
        self._traj_t += self.DT
        self._leader_pos_cur = self._compute_leader_pos(self._traj_t)
        self._leader_vel_cur = (self._leader_pos_cur - prev_leader) / self.DT

        dyaw = float(action[3]) * 1.5 * self.DT
        self._chaser_yaw = float((self._chaser_yaw + dyaw) % (2 * math.pi))
        wind = self.np_random.normal(0.0, WORLD_CONFIG["wind_noise"], size=3) if self.np_random is not None else 0.0
        dxyz = np.array(action[:3], dtype=np.float64) * self.CHASER_SPEED * self.DT
        new_pos = self._chaser_pos + dxyz + wind
        new_pos = np.clip(new_pos, -self.WORLD_BOUNDS, self.WORLD_BOUNDS)
        new_pos[2] = max(0.3, float(new_pos[2]))
        self._chaser_vel = (new_pos - self._chaser_pos) / self.DT
        self._chaser_pos = new_pos
        self._rotor_phase += self.ROTOR_SPIN * self.DT

        self._sync_drone(self._leader_id, self._leader_parts, self._leader_pos_cur, 0.0)
        self._sync_drone(self._chaser_id, self._chaser_parts, self._chaser_pos, self._chaser_yaw)
        p.stepSimulation(physicsClientId=self._pc)

        nearest_obs, nearest_cls, nearest_risk = self._nearest_obs(self._chaser_pos)
        collided = self._collision_detected(nearest_obs)
        if self._step_n % self.SEMANTIC_UPDATE_INTERVAL == 0:
            self._last_clip_score = self._semantic_score(self._chaser_pos)

        dist = float(np.linalg.norm(self._leader_pos_cur - self._chaser_pos))
        r_distance = math.exp(-0.5 * ((dist - self.TARGET_DIST) / 2.0) ** 2)
        to_leader = self._leader_pos_cur - self._chaser_pos
        to_leader /= np.linalg.norm(to_leader) + 1e-8
        forward = np.array([math.cos(self._chaser_yaw), math.sin(self._chaser_yaw), 0.0])
        heading_dot = float(np.dot(forward, to_leader))
        r_heading = heading_dot
        vel_diff = float(np.linalg.norm(self._chaser_vel - self._leader_vel_cur))
        vel_diff_norm = float(np.clip(vel_diff / (self.CHASER_SPEED + self.LEADER_SPEED), 0.0, 1.0))
        r_velocity = math.exp(-0.3 * vel_diff)
        r_semantic = 1.0 - self._last_clip_score if self.use_semantics else 0.0
        if nearest_obs < self.WARN_DIST and not collided:
            near_miss_penalty = self.NEAR_MISS_SCALE * ((self.WARN_DIST - nearest_obs) / self.WARN_DIST) ** 2
        else:
            near_miss_penalty = 0.0
        collision_penalty = self.COLLISION_PENALTY if collided else 0.0
        reward_total = (
            self.W_DIST * r_distance
            + self.W_HEAD * r_heading
            + self.W_VEL * r_velocity
            + self.W_SEM * r_semantic
            + near_miss_penalty
            + collision_penalty
        )

        self.chaser_traj.append(self._chaser_pos.copy())
        self.leader_traj.append(self._leader_pos_cur.copy())
        for key, value in zip(
            ["dist", "head", "vel", "sem", "total"],
            [r_distance, r_heading, r_velocity, r_semantic, reward_total],
        ):
            self.reward_log[key].append(float(value))
        self.dist_log.append(dist)
        self.collision_log.append(float(collided))

        terminated = bool(collided or dist > self.REL_SCALE)
        truncated = bool(self._step_n >= self.MAX_STEPS)
        info: Dict[str, float] = {
            "distance": dist,
            "dist_to_leader": dist,
            "heading_dot": heading_dot,
            "vel_diff_norm": vel_diff_norm,
            "r_distance": float(r_distance),
            "r_heading": float(r_heading),
            "r_velocity": float(r_velocity),
            "r_semantic": float(r_semantic),
            "r_total": float(reward_total),
            "clip_score": float(self._last_clip_score),
            "collision": bool(collided),
            "nearest_obs": float(nearest_obs),
            "nearest_cls": nearest_cls,
            "nearest_risk": float(nearest_risk),
            "near_miss_penalty": float(near_miss_penalty),
            "step": self._step_n,
        }
        self._last_info = info
        return self._get_obs(), float(reward_total), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array" or self._pc is None:
            return None
        cp = self._chaser_pos
        view = p.computeViewMatrix(
            cameraEyePosition=(cp + np.array([-6.0, 0.0, 4.0])).tolist(),
            cameraTargetPosition=cp.tolist(),
            cameraUpVector=[0, 0, 1],
            physicsClientId=self._pc,
        )
        proj = p.computeProjectionMatrixFOV(75, 16 / 9, 0.1, 200.0, physicsClientId=self._pc)
        _, _, rgba, _, _ = p.getCameraImage(
            960,
            540,
            view,
            proj,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self._pc,
        )
        frame = np.array(rgba, dtype=np.uint8).reshape(540, 960, 4)[:, :, :3]
        return render_telemetry_hud(frame, self._last_info, self._step_n, self.MAX_STEPS)

    def close(self) -> None:
        self._disconnect()


class VLADroneEnv(DroneEnv):
    W_DIST = 0.35
    W_HEAD = 0.15
    W_VEL = 0.10
    W_SEM = 0.35
    COLLISION_PENALTY = -100.0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        obs, reward, terminated, truncated, info = super().step(action)
        nearest_obs = float(info["nearest_obs"])
        extra_penalty = 0.0
        if nearest_obs < self.WARN_DIST:
            extra_penalty = -0.5 * ((self.WARN_DIST - nearest_obs) / self.WARN_DIST) ** 2
            reward += extra_penalty
            info["near_miss_penalty"] = float(info["near_miss_penalty"] + extra_penalty)
            info["r_total"] = float(reward)
            self.reward_log["total"][-1] = float(reward)
        self._last_info = info
        return obs, float(reward), terminated, truncated, info


class BaselineDroneEnv(DroneEnv):
    W_DIST = 1.0
    W_HEAD = 0.0
    W_VEL = 0.0
    W_SEM = 0.0
    COLLISION_PENALTY = -10.0

    def __init__(self, render_mode: str | None = None, world_brief_path: str | Path | None = None, use_semantics: bool = True, seed: int | None = None) -> None:
        super().__init__(render_mode=render_mode, world_brief_path=world_brief_path, use_semantics=False, seed=seed)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        obs, _, terminated, truncated, info = super().step(action)
        dist = float(info["dist_to_leader"])
        reward = math.exp(-0.5 * ((dist - self.TARGET_DIST) / 2.5) ** 2)
        reward += self.COLLISION_PENALTY if info["collision"] else 0.0
        obs = obs.copy()
        obs[18] = 0.0
        info["clip_score"] = 0.0
        info["r_semantic"] = 0.0
        info["r_total"] = float(reward)
        self._last_clip_score = 0.0
        self.reward_log["sem"][-1] = 0.0
        self.reward_log["total"][-1] = float(reward)
        self._last_info = info
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        obs = super()._get_obs()
        obs[18] = 0.0
        return obs


class DiscreteDroneWrapper(gym.Wrapper):
    _acts = np.array(
        [[dx, dy, dz] for dx in [-1.0, 0.0, 1.0] for dy in [-1.0, 0.0, 1.0] for dz in [-1.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Discrete(27)

    def step(self, action: int):
        cont = np.append(self._acts[int(action)], 0.0)
        return self.env.step(cont)

    @property
    def chaser_traj(self):
        return self.env.chaser_traj

    @property
    def leader_traj(self):
        return self.env.leader_traj


def smoke_test_environment(world_brief_path: str | Path | None = None) -> Dict[str, object]:
    env = DroneEnv(render_mode="rgb_array", world_brief_path=world_brief_path, use_semantics=True)
    obs, _ = env.reset()
    last_info = {}
    terminated = truncated = False
    for _ in range(20):
        obs, _, terminated, truncated, last_info = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
    frame = env.render()
    env.close()

    wrapped = DiscreteDroneWrapper(BaselineDroneEnv(world_brief_path=world_brief_path))
    obs_wrapped, _ = wrapped.reset()
    obs_wrapped, _, _, _, wrapped_info = wrapped.step(0)
    wrapped.close()

    return {
        "obs_shape": tuple(obs.shape),
        "action_shape": tuple(env.action_space.shape),
        "terminated_seen": bool(terminated),
        "truncated_seen": bool(truncated),
        "frame_shape": None if frame is None else tuple(frame.shape),
        "info_keys": sorted(last_info.keys()),
        "wrapped_obs_shape": tuple(obs_wrapped.shape),
        "wrapped_action_n": wrapped.action_space.n,
        "wrapped_info_keys": sorted(wrapped_info.keys()),
    }


if __name__ == "__main__":
    result = smoke_test_environment()
    print("Environment smoke test:")
    for key, value in result.items():
        print(f"  {key}: {value}")
