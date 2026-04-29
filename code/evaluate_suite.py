from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from stable_baselines3 import DDPG, DQN, PPO

from config import (
    ALGO_COLORS,
    DEFAULT_PRESET,
    DEFAULT_WORLD_BRIEF_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RUN_MATRIX,
    TRAINING_PRESETS,
    ensure_artifact_dirs,
    run_tag,
)
from env import BaselineDroneEnv, DiscreteDroneWrapper, DroneEnv, VLADroneEnv
from semantic_engine import build_world_brief


plt.rcParams.update(
    {
        "figure.facecolor": "#0a0a16",
        "axes.facecolor": "#0f0f1e",
        "axes.edgecolor": "#334",
        "axes.labelcolor": "#dde",
        "text.color": "#dde",
        "xtick.color": "#889",
        "ytick.color": "#889",
        "grid.color": "#222",
        "grid.alpha": 0.5,
    }
)


def _ensure_world_brief() -> Path:
    if not DEFAULT_WORLD_BRIEF_PATH.exists():
        build_world_brief(DEFAULT_WORLD_BRIEF_PATH.parent)
    return DEFAULT_WORLD_BRIEF_PATH


def _expected_model_path(tag: str) -> Path:
    return MODELS_DIR / tag / f"{tag}_final.zip"


def _load_model(model_path: str | Path, algo: str):
    model_path = str(model_path)
    if algo == "ppo":
        return PPO.load(model_path)
    if algo == "ddpg":
        return DDPG.load(model_path)
    return DQN.load(model_path)


def evaluate_model(model_path: str | Path, algo: str, use_vla: bool, episodes: int = 3) -> Dict[str, object]:
    world_brief_path = _ensure_world_brief()
    model = _load_model(model_path, algo)
    env_cls = VLADroneEnv if use_vla else BaselineDroneEnv
    raw_env = env_cls(render_mode=None, world_brief_path=world_brief_path)
    env: gym.Env = DiscreteDroneWrapper(raw_env) if algo == "dqn" else raw_env

    chaser_traj: List[np.ndarray] = []
    leader_traj: List[np.ndarray] = []
    metrics = {"dist": [], "clip": [], "reward": [], "ep_len": [], "collision": 0}

    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0
        episode_length = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            episode_reward += float(reward)
            episode_length += 1
            metrics["dist"].append(float(info.get("dist_to_leader", 0.0)))
            metrics["clip"].append(float(info.get("clip_score", 0.0)))
            metrics["collision"] += int(info.get("collision", False))
        metrics["reward"].append(episode_reward)
        metrics["ep_len"].append(episode_length)
        source_env = env if hasattr(env, "chaser_traj") else env.env
        chaser_traj.extend([pos.copy() for pos in source_env.chaser_traj])
        leader_traj.extend([pos.copy() for pos in source_env.leader_traj])

    env.close()
    return {
        "chaser": chaser_traj,
        "leader": leader_traj,
        "metrics": metrics,
        "algo": algo,
        "use_vla": use_vla,
        "model_path": str(model_path),
    }


def _available_tasks() -> List[tuple[str, str, bool, Path]]:
    tasks = []
    for algo, use_vla in RUN_MATRIX:
        tag = run_tag(algo, use_vla)
        path = _expected_model_path(tag)
        if path.exists():
            tasks.append((tag, algo, use_vla, path))
    return tasks


def _metrics_table(eval_results: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    table: Dict[str, Dict[str, float]] = {}
    for tag, data in eval_results.items():
        metrics = data["metrics"]
        dists = np.array(metrics["dist"], dtype=float)
        clips = np.array(metrics["clip"], dtype=float)
        if len(dists) == 0:
            continue
        table[tag] = {
            "Mean Reward": float(np.mean(metrics["reward"])) if metrics["reward"] else 0.0,
            "Mean Dist (m)": float(np.mean(dists)),
            "Dist Std": float(np.std(dists)),
            "% Ideal Zone": float(np.mean((dists > 2.5) & (dists < 5.0)) * 100.0),
            "Collisions": float(metrics["collision"]),
            "Avg CLIP Risk": float(np.mean(clips)),
            "Ep Length": float(np.mean(metrics["ep_len"])) if metrics["ep_len"] else 0.0,
        }
    return table


def _figure_1(eval_results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    fig = plt.figure(figsize=(18, 8))
    fig.suptitle("Figure 1 — 3D Pursuit Trajectory Validation", fontsize=14, fontweight="bold")
    for idx, (tag, label) in enumerate([("ppo_vla", "PPO + VLA"), ("ppo_baseline", "PPO Baseline")]):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        ax.set_facecolor("#0a0a16")
        data = eval_results.get(tag)
        if data is None:
            ax.set_title(f"{label} (missing)")
            continue
        chaser = np.array(data["chaser"], dtype=float)
        leader = np.array(data["leader"], dtype=float)
        if len(chaser) == 0 or len(leader) == 0:
            ax.set_title(f"{label} (no data)")
            continue
        n = min(len(chaser), len(leader))
        chaser = gaussian_filter1d(chaser[:n], sigma=3, axis=0)
        leader = gaussian_filter1d(leader[:n], sigma=3, axis=0)
        dists = np.linalg.norm(chaser - leader, axis=1)
        for i in range(0, n - 1, 2):
            t = np.clip(dists[i] / 8.0, 0.0, 1.0)
            ax.plot(
                chaser[i : i + 2, 0],
                chaser[i : i + 2, 1],
                chaser[i : i + 2, 2],
                color=plt.cm.RdYlGn(1 - t),
                lw=1.5,
                alpha=0.85,
            )
        ax.plot(leader[:, 0], leader[:, 1], leader[:, 2], color="#ff4444", lw=2, ls="--", label="Leader")
        ax.scatter(*chaser[0], color="#00ff88", s=80, zorder=10, label="Chaser start")
        ax.scatter(*chaser[-1], color="#0088ff", s=80, zorder=10, label="Chaser end")
        for i in range(0, n, 40):
            ax.plot(
                [chaser[i, 0], leader[i, 0]],
                [chaser[i, 1], leader[i, 1]],
                [chaser[i, 2], leader[i, 2]],
                color="white",
                alpha=0.12,
                lw=0.7,
            )
        ax.set_title(f"{label}\nMean={np.mean(dists):.2f}m  Coll={data['metrics']['collision']}", fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def _figure_2(eval_results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Figure 2 — Chaser-to-Leader Distance Over Time", fontsize=13, fontweight="bold")
    for ax, (tag, color) in zip(axes.flatten(), ALGO_COLORS.items()):
        data = eval_results.get(tag)
        if data is None:
            ax.set_visible(False)
            continue
        dists = np.array(data["metrics"]["dist"], dtype=float)
        if len(dists) == 0:
            ax.set_visible(False)
            continue
        smooth = gaussian_filter1d(dists, sigma=10)
        ax.fill_between(range(len(smooth)), 0, smooth, alpha=0.2, color=color)
        ax.plot(smooth, color=color, lw=2)
        ax.axhline(3.5, color="white", ls="--", lw=1.2, alpha=0.6, label="Target 3.5m")
        ax.axhspan(2.5, 5.0, alpha=0.08, color="white")
        pct = np.mean((dists > 2.5) & (dists < 5.0)) * 100
        ax.set_title(f"{tag}\nMean={np.mean(dists):.2f}m  Std={np.std(dists):.2f}  Ideal={pct:.0f}%", fontsize=9)
        ax.set_xlabel("Step")
        ax.set_ylabel("Dist (m)")
        ax.set_ylim(0, 16)
        ax.legend(fontsize=7)
        ax.set_facecolor("#0f0f1e")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def _figure_3(metrics_table: Dict[str, Dict[str, float]], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Figure 3 — Algorithm Comparison: VLA vs Baseline", fontsize=13, fontweight="bold")
    tags = [tag for tag in ALGO_COLORS if tag in metrics_table]
    colors = [ALGO_COLORS[tag] for tag in tags]
    rewards = [metrics_table[tag]["Mean Reward"] for tag in tags]
    ideal = [metrics_table[tag]["% Ideal Zone"] for tag in tags]
    collisions = [metrics_table[tag]["Collisions"] for tag in tags]

    bars = axes[0].bar(range(len(tags)), rewards, color=colors, edgecolor="white", lw=0.8, width=0.65)
    for bar, value in zip(bars, rewards):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.3,
            f"{value:.1f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
    axes[0].set_xticks(range(len(tags)))
    axes[0].set_xticklabels([tag.replace("_", "\n") for tag in tags], fontsize=7, color="white")
    axes[0].set_ylabel("Mean Episode Reward")
    axes[0].set_title("Mean Episode Reward per Algorithm")
    axes[0].set_facecolor("#0f0f1e")

    xs = np.arange(len(tags))
    width = 0.35
    axes[1].bar(xs - width / 2.0, ideal, width, label="% Ideal Zone", color=colors, alpha=0.85)
    axes[1].bar(xs + width / 2.0, collisions, width, label="Collisions", color="red", alpha=0.6)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([tag.replace("_", "\n") for tag in tags], fontsize=7, color="white")
    axes[1].set_ylabel("Value")
    axes[1].set_title("Pursuit Quality vs Safety")
    axes[1].legend(fontsize=9)
    axes[1].set_facecolor("#0f0f1e")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def _figure_4(world_brief_path: Path, output_path: Path) -> None:
    env = DroneEnv(render_mode=None, world_brief_path=world_brief_path, use_semantics=True)
    env.reset()
    grid_size = 40
    xs = np.linspace(-13, 13, grid_size)
    ys = np.linspace(-13, 13, grid_size)
    risk_map = np.zeros((grid_size, grid_size))
    for i, x_val in enumerate(xs):
        for j, y_val in enumerate(ys):
            risk_map[j, i] = env._semantic_score(np.array([x_val, y_val, 4.0]))
    env.close()

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(
        risk_map,
        origin="lower",
        extent=[-13, 13, -13, 13],
        cmap=plt.cm.RdYlGn_r,
        vmin=0,
        vmax=1,
        aspect="equal",
    )
    plt.colorbar(im, ax=ax, label="Semantic Risk (CLIP + physics)")
    ax.set_title("Figure 4 — CLIP Semantic Risk Heatmap (z=4m)", fontsize=12, fontweight="bold")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_facecolor("#0a0a16")
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def _figure_5(metrics_table: Dict[str, Dict[str, float]], output_path: Path) -> None:
    fig = plt.figure(figsize=(11, 9))
    fig.patch.set_facecolor("#0a0a16")
    ax = fig.add_subplot(111, polar=True)
    ax.set_facecolor("#0a0a16")
    categories = ["Reward", "% Ideal Zone", "Safety\n(no-coll)", "Ep Length", "CLIP Safety"]
    total = len(categories)
    angles = [idx / total * 2 * math.pi for idx in range(total)]
    angles += angles[:1]
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color="white", fontsize=10)

    max_reward = max(abs(metrics_table[tag]["Mean Reward"]) for tag in metrics_table) + 1
    min_reward = min(metrics_table[tag]["Mean Reward"] for tag in metrics_table)
    max_length = max(metrics_table[tag]["Ep Length"] for tag in metrics_table) + 1
    max_collisions = max(metrics_table[tag]["Collisions"] for tag in metrics_table) + 1

    for tag, color in ALGO_COLORS.items():
        if tag not in metrics_table:
            continue
        values = metrics_table[tag]
        radar_values = [
            (values["Mean Reward"] - min_reward) / (max_reward - min_reward + 1e-8),
            values["% Ideal Zone"] / 100.0,
            max(0.0, 1.0 - values["Collisions"] / max_collisions),
            values["Ep Length"] / max_length,
            1.0 - values["Avg CLIP Risk"],
        ]
        radar_values += radar_values[:1]
        ax.plot(angles, radar_values, color=color, lw=2, label=tag.replace("_", " "))
        ax.fill(angles, radar_values, color=color, alpha=0.07)

    ax.set_ylim(0, 1)
    ax.set_title("Figure 5 — Multi-Metric Radar Chart", color="white", fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8, framealpha=0.3, labelcolor="white")
    ax.tick_params(colors="white")
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def evaluate_all(episodes: int) -> Dict[str, object]:
    artifact_dirs = ensure_artifact_dirs()
    world_brief_path = _ensure_world_brief()
    tasks = _available_tasks()
    if not tasks:
        raise FileNotFoundError("No trained models found under artifacts/models/. Run train_suite.py first.")

    eval_results: Dict[str, Dict[str, object]] = {}
    for tag, algo, use_vla, model_path in tasks:
        print(f"Evaluating {tag} ...")
        eval_results[tag] = evaluate_model(model_path, algo=algo, use_vla=use_vla, episodes=episodes)

    metrics_table = _metrics_table(eval_results)
    df = pd.DataFrame(metrics_table).T
    df.to_csv(artifact_dirs["metrics"] / "metrics.csv")

    figure_paths = {
        "fig1_3d_trajectory": artifact_dirs["figures"] / "fig1_3d_trajectory.png",
        "fig2_distance_time": artifact_dirs["figures"] / "fig2_distance_time.png",
        "fig3_algo_comparison": artifact_dirs["figures"] / "fig3_algo_comparison.png",
        "fig4_risk_heatmap": artifact_dirs["figures"] / "fig4_risk_heatmap.png",
        "fig5_radar": artifact_dirs["figures"] / "fig5_radar.png",
    }
    _figure_1(eval_results, figure_paths["fig1_3d_trajectory"])
    _figure_2(eval_results, figure_paths["fig2_distance_time"])
    _figure_3(metrics_table, figure_paths["fig3_algo_comparison"])
    _figure_4(world_brief_path, figure_paths["fig4_risk_heatmap"])
    _figure_5(metrics_table, figure_paths["fig5_radar"])

    serializable_results = {
        tag: {
            "algo": result["algo"],
            "use_vla": result["use_vla"],
            "model_path": result["model_path"],
            "metrics": result["metrics"],
        }
        for tag, result in eval_results.items()
    }
    payload = {
        "episodes": episodes,
        "world_brief_path": str(world_brief_path),
        "metrics_table": metrics_table,
        "evaluation_results": serializable_results,
        "figures": {name: str(path) for name, path in figure_paths.items()},
    }
    with (artifact_dirs["metrics"] / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAPTOR-VLA models and export figures.")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(TRAINING_PRESETS))
    args = parser.parse_args()
    episodes = args.episodes if args.episodes is not None else int(TRAINING_PRESETS[args.preset]["eval_episodes"])
    payload = evaluate_all(episodes=episodes)
    print("Evaluation complete.")
    print(f"Metrics JSON: {METRICS_DIR / 'metrics.json'}")
    print(f"Metrics CSV: {METRICS_DIR / 'metrics.csv'}")
    for name, path in payload["figures"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
