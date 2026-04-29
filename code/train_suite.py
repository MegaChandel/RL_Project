from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from stable_baselines3 import DDPG, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from config import (
    ALGO_HYPERPARAMS,
    DEFAULT_PRESET,
    DEFAULT_WORLD_BRIEF_PATH,
    MODELS_DIR,
    RUN_MATRIX,
    TRAINING_PRESETS,
    ensure_artifact_dirs,
    run_tag,
)
from env import BaselineDroneEnv, DiscreteDroneWrapper, VLADroneEnv
from semantic_engine import build_world_brief


def _ensure_world_brief(world_brief_path: Path | None = None) -> Path:
    path = DEFAULT_WORLD_BRIEF_PATH if world_brief_path is None else Path(world_brief_path)
    if not path.exists():
        build_world_brief(path.parent)
    return path


class TrainingCallback(BaseCallback):
    def __init__(self, tag: str, total_timesteps: int, log_every: int = 2048) -> None:
        super().__init__()
        self.tag = tag
        self.total_timesteps = total_timesteps
        self.log_every = log_every
        self.start_time = time.time()
        self.last_log_step = 0
        self.collision_count = 0
        self.reward_window = deque(maxlen=200)
        self.distance_window = deque(maxlen=200)
        self.clip_window = deque(maxlen=200)
        self.component_windows = {
            "r_distance": deque(maxlen=200),
            "r_heading": deque(maxlen=200),
            "r_velocity": deque(maxlen=200),
            "r_semantic": deque(maxlen=200),
            "near_miss_penalty": deque(maxlen=200),
        }

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "r_total" not in info:
                continue
            self.reward_window.append(float(info["r_total"]))
            self.distance_window.append(float(info.get("dist_to_leader", 0.0)))
            self.clip_window.append(float(info.get("clip_score", 0.0)))
            self.collision_count += int(info.get("collision", False))
            for key, window in self.component_windows.items():
                window.append(float(info.get(key, 0.0)))

        if self.num_timesteps - self.last_log_step < self.log_every or not self.reward_window:
            return True

        self.last_log_step = self.num_timesteps
        elapsed = max(1e-6, time.time() - self.start_time)
        fps = self.num_timesteps / elapsed
        eta = (self.total_timesteps - self.num_timesteps) / max(fps, 1e-6)
        pct = self.num_timesteps / self.total_timesteps * 100.0
        bar = "=" * int(pct / 5) + ">"
        avg_reward = float(np.mean(self.reward_window))
        avg_distance = float(np.mean(self.distance_window))
        avg_clip = float(np.mean(self.clip_window))

        self.logger.record("reward/total", avg_reward)
        self.logger.record("distance/mean", avg_distance)
        self.logger.record("semantic/clip_score", avg_clip)
        self.logger.record("safety/collisions", self.collision_count)
        for key, window in self.component_windows.items():
            if window:
                self.logger.record(f"reward_components/{key}", float(np.mean(window)))

        print(
            f"\r  [{bar:<21s}] {pct:5.1f}%  "
            f"R={avg_reward:+.3f}  Dist={avg_distance:.2f}m  "
            f"CLIP={avg_clip:.3f}  Coll={self.collision_count}  "
            f"FPS={fps:.0f}  ETA={eta:.0f}s",
            end="",
            flush=True,
        )
        return True

    def _on_training_end(self) -> None:
        print()


def _make_env(use_vla: bool, *, dqn: bool, world_brief_path: Path):
    env_cls = VLADroneEnv if use_vla else BaselineDroneEnv

    def _init():
        env = env_cls(render_mode=None, world_brief_path=world_brief_path)
        if dqn:
            env = DiscreteDroneWrapper(env)
        return Monitor(env)

    return _init


def _build_model(algo: str, vec_env, *, seed: int, tensorboard_log: str):
    common_kwargs = {
        "verbose": 0,
        "seed": seed,
        "tensorboard_log": tensorboard_log,
        "device": "auto",
    }
    hp = ALGO_HYPERPARAMS[algo]
    if algo == "ppo":
        policy_kwargs = dict(hp["policy_kwargs"])
        policy_kwargs["activation_fn"] = torch.nn.Tanh
        return PPO("MlpPolicy", vec_env, policy_kwargs=policy_kwargs, **{k: v for k, v in hp.items() if k != "policy_kwargs"}, **common_kwargs)
    if algo == "ddpg":
        n_actions = vec_env.action_space.shape[-1]
        noise = NormalActionNoise(np.zeros(n_actions), 0.15 * np.ones(n_actions))
        return DDPG(
            "MlpPolicy",
            vec_env,
            action_noise=noise,
            **hp,
            **common_kwargs,
        )
    return DQN("MlpPolicy", vec_env, **hp, **common_kwargs)


def train(algo: str, use_vla: bool = True, preset: str = DEFAULT_PRESET, seed: int = 42) -> str:
    if preset not in TRAINING_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {sorted(TRAINING_PRESETS)}")

    artifact_dirs = ensure_artifact_dirs()
    world_brief_path = _ensure_world_brief()
    tag = run_tag(algo, use_vla)
    total_timesteps = int(TRAINING_PRESETS[preset]["total_timesteps"])
    log_dir = artifact_dirs["logs"] / tag
    model_dir = artifact_dirs["models"] / tag
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 68}")
    print(f"  {tag.upper()}  |  preset={preset}  |  steps={total_timesteps:,}  |  seed={seed}")
    print(f"{'=' * 68}")

    dqn_mode = algo == "dqn"
    vec_env = DummyVecEnv([_make_env(use_vla, dqn=dqn_mode, world_brief_path=world_brief_path)])
    vec_env = VecMonitor(vec_env, str(log_dir / "vec_monitor.csv"))
    callback = TrainingCallback(tag=tag, total_timesteps=total_timesteps)
    model = _build_model(algo, vec_env, seed=seed, tensorboard_log=str(log_dir))
    started = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False, reset_num_timesteps=True)
    elapsed = time.time() - started

    save_path = model_dir / f"{tag}_final"
    model.save(str(save_path))
    vec_env.close()

    summary = {
        "tag": tag,
        "algo": algo,
        "use_vla": use_vla,
        "preset": preset,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "elapsed_minutes": elapsed / 60.0,
        "collision_count": callback.collision_count,
        "model_path": f"{save_path}.zip",
    }
    with (model_dir / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"  Saved {save_path}.zip  |  time={elapsed / 60.0:.1f} min  |  collisions={callback.collision_count}")
    return f"{save_path}.zip"


def train_many(tasks: List[tuple[str, bool]], preset: str, seed: int) -> Dict[str, str]:
    model_paths: Dict[str, str] = {}
    for algo, use_vla in tasks:
        tag = run_tag(algo, use_vla)
        model_paths[tag] = train(algo, use_vla=use_vla, preset=preset, seed=seed)
    return model_paths


def _select_tasks(algo: str, vla_mode: str) -> List[tuple[str, bool]]:
    if algo == "all" and vla_mode == "both":
        return list(RUN_MATRIX)
    tasks: List[tuple[str, bool]] = []
    algos = [algo] if algo != "all" else ["ppo", "ddpg", "dqn"]
    for algo_name in algos:
        if vla_mode in {"both", "vla"}:
            tasks.append((algo_name, True))
        if vla_mode in {"both", "baseline"}:
            tasks.append((algo_name, False))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RAPTOR-VLA models.")
    parser.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(TRAINING_PRESETS))
    parser.add_argument("--algo", default="all", choices=["all", "ppo", "ddpg", "dqn"])
    parser.add_argument("--vla", default="both", choices=["both", "vla", "baseline"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = _select_tasks(args.algo, args.vla)
    print(f"Training {len(tasks)} configuration(s)...")
    model_paths = train_many(tasks, preset=args.preset, seed=args.seed)
    print("\nTraining complete.")
    for tag, path in model_paths.items():
        print(f"  {tag}: {path}")


if __name__ == "__main__":
    main()
