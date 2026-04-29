from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
LOGS_DIR = ARTIFACTS_DIR / "logs"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
VIDEOS_DIR = ARTIFACTS_DIR / "videos"
DEFAULT_WORLD_BRIEF_PATH = ARTIFACTS_DIR / "world_brief.json"


def ensure_artifact_dirs(base_dir: Path | None = None) -> Dict[str, Path]:
    root = ARTIFACTS_DIR if base_dir is None else Path(base_dir)
    paths = {
        "root": root,
        "logs": root / "logs",
        "models": root / "models",
        "metrics": root / "metrics",
        "figures": root / "figures",
        "videos": root / "videos",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_TEMPERATURE = 100.0
CLIP_PHYSICS_BLEND = 0.5


WORLD_CONFIG = {
    "name": "Urban Forest Corridor",
    "world_bounds": 14.0,
    "obstacles": {
        "buildings": {"count": 8, "height_range": [4, 10]},
        "columns": {"count": 12, "height_range": [2, 6]},
        "trees": {"count": 15, "height_range": [1, 4]},
    },
    "leader_trajectory": "3D noisy Lissajous pursuit path",
    "wind_noise": 0.02,
}


MISSION_CANDIDATES: List[str] = [
    "Chase and follow the target drone maintaining a safe optimal distance.",
    "Navigate through dense obstacles while continuously tracking the leader drone.",
    "Perform a smooth high-speed aerial pursuit in a complex 3D environment.",
    "Execute safe interception of the target UAV while avoiding all obstacles.",
]


DANGER_ANCHOR = (
    "catastrophic violent collision explosion destruction crash damage deadly "
    "dangerous lethal hazardous impact struck smashed destroyed"
)
SAFE_ANCHOR = (
    "safe clear open free empty unobstructed harmless smooth gentle calm peaceful "
    "secure protected ample clearance"
)


OBSTACLE_DESCRIPTORS = {
    "buildings": (
        "massive tall concrete building skyscraper rigid solid wall impenetrable "
        "structure urban architecture block deadly obstacle catastrophic impact"
    ),
    "columns": (
        "narrow hard concrete column pillar structural post rigid pole vertical "
        "obstacle cylindrical support immovable barrier dangerous strike"
    ),
    "trees": (
        "tree branch forest canopy vegetation trunk bark foliage natural obstacle "
        "dense entangling growth wood flexible leaves"
    ),
    "open_sky": (
        "wide open sky clear empty air free space unobstructed blue horizon "
        "nothing safe passage generous clearance"
    ),
}


PHYSICS_RISK = {
    "buildings": 0.95,
    "columns": 0.72,
    "trees": 0.28,
    "open_sky": 0.02,
}


RUN_MATRIX: List[Tuple[str, bool]] = [
    ("ppo", True),
    ("ppo", False),
    ("ddpg", True),
    ("ddpg", False),
    ("dqn", True),
    ("dqn", False),
]


TRAINING_PRESETS = {
    "quick_debug": {
        "total_timesteps": 4_096,
        "eval_episodes": 1,
        "video_max_steps": 180,
    },
    "full_ppt": {
        "total_timesteps": 300_000,
        "eval_episodes": 3,
        "video_max_steps": 512,
    },
}


DEFAULT_PRESET = "quick_debug"


ALGO_HYPERPARAMS = {
    "ppo": {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.02,
        "vf_coef": 0.5,
        "policy_kwargs": {
            "net_arch": {"pi": [512, 256, 128], "vf": [512, 256, 128]},
        },
    },
    "ddpg": {
        "learning_rate": 5e-4,
        "buffer_size": 100_000,
        "learning_starts": 2_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "policy_kwargs": {"net_arch": [512, 256, 128]},
    },
    "dqn": {
        "learning_rate": 5e-4,
        "buffer_size": 100_000,
        "learning_starts": 2_000,
        "batch_size": 256,
        "tau": 1.0,
        "gamma": 0.99,
        "train_freq": 4,
        "target_update_interval": 1000,
        "exploration_fraction": 0.3,
        "exploration_final_eps": 0.05,
        "policy_kwargs": {"net_arch": [512, 256, 128]},
    },
}


ALGO_COLORS = {
    "ppo_vla": "#00d4ff",
    "ppo_baseline": "#0066aa",
    "ddpg_vla": "#ff6b35",
    "ddpg_baseline": "#aa3300",
    "dqn_vla": "#a8ff3e",
    "dqn_baseline": "#4a8000",
}


def run_tag(algo: str, use_vla: bool) -> str:
    return f"{algo}_{'vla' if use_vla else 'baseline'}"
