from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from config import (
    CLIP_MODEL_NAME,
    CLIP_PHYSICS_BLEND,
    CLIP_TEMPERATURE,
    DANGER_ANCHOR,
    DEFAULT_WORLD_BRIEF_PATH,
    MISSION_CANDIDATES,
    OBSTACLE_DESCRIPTORS,
    PHYSICS_RISK,
    SAFE_ANCHOR,
    WORLD_CONFIG,
    ensure_artifact_dirs,
)


warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _load_clip(model_name: str) -> tuple[CLIPModel, CLIPProcessor, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name, ignore_mismatched_sizes=True).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor, device


def _encode_texts(
    texts: Iterable[str],
    *,
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    device: torch.device,
) -> torch.Tensor:
    inputs = clip_processor(
        text=list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)
    with torch.no_grad():
        outputs = clip_model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        pooled = outputs.pooler_output
        projected = clip_model.text_projection(pooled)
        normed = projected / (projected.norm(dim=-1, keepdim=True) + 1e-8)
    return normed


def _compute_semantic_risk(
    cls_name: str,
    *,
    temperature: float,
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    device: torch.device,
) -> Dict[str, float]:
    texts = [DANGER_ANCHOR, SAFE_ANCHOR, OBSTACLE_DESCRIPTORS[cls_name]]
    feats = _encode_texts(
        texts,
        clip_model=clip_model,
        clip_processor=clip_processor,
        device=device,
    )
    danger_vec, safe_vec, obs_vec = feats[0], feats[1], feats[2]
    logit_danger = float((obs_vec @ danger_vec).item()) * temperature
    logit_safe = float((obs_vec @ safe_vec).item()) * temperature
    logits = torch.tensor([logit_danger, logit_safe], dtype=torch.float32)
    probs = torch.softmax(logits, dim=0).cpu().numpy()
    p_danger = float(probs[0])
    p_safe = float(probs[1])
    physics_risk = float(PHYSICS_RISK[cls_name])
    score = CLIP_PHYSICS_BLEND * p_danger + (1.0 - CLIP_PHYSICS_BLEND) * physics_risk
    score = float(np.clip(score, 0.01, 0.99))
    clearance = round(max(0.8, score * 5.5), 1)
    return {
        "score": score,
        "clip_risk": p_danger,
        "physics_risk": physics_risk,
        "p_danger": p_danger,
        "p_safe": p_safe,
        "recommended_clearance_m": clearance,
    }


def _build_figure(world_brief: Dict[str, object], output_path: Path) -> None:
    obstacle_risk = world_brief["obstacle_risk"]
    classes = list(obstacle_risk.keys())
    clip_vals = [obstacle_risk[c]["clip_risk"] for c in classes]
    phys_vals = [obstacle_risk[c]["physics_risk"] for c in classes]
    blend_vals = [obstacle_risk[c]["score"] for c in classes]
    danger_vals = [obstacle_risk[c]["p_danger"] for c in classes]
    safe_vals = [obstacle_risk[c]["p_safe"] for c in classes]

    fig = plt.figure(figsize=(18, 7))
    fig.patch.set_facecolor("#0a0a16")
    grid = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

    ax1 = fig.add_subplot(grid[0])
    ax1.set_facecolor("#0f0f1e")
    xs = np.arange(len(classes))
    width = 0.25
    ax1.bar(xs - width, clip_vals, width, label="CLIP Risk", color="#4ecdc4", edgecolor="white", lw=0.7)
    ax1.bar(xs, phys_vals, width, label="Physics Risk", color="#ff6b6b", edgecolor="white", lw=0.7)
    ax1.bar(xs + width, blend_vals, width, label="Blended", color="#ffd93d", edgecolor="white", lw=0.7)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(classes, color="white", fontsize=9)
    ax1.set_ylabel("Risk Score [0, 1]", color="white")
    ax1.set_ylim(0, 1.1)
    ax1.set_title("CLIP vs Physics vs Blended Risk", color="white", fontsize=10, fontweight="bold")
    ax1.axhline(0.60, color="#e74c3c", ls="--", lw=1, alpha=0.6)
    ax1.axhline(0.35, color="#f39c12", ls="--", lw=1, alpha=0.6)
    ax1.legend(fontsize=8, labelcolor="white", framealpha=0.3)
    ax1.tick_params(colors="#aaa")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#334")

    ax2 = fig.add_subplot(grid[1])
    ax2.set_facecolor("#0f0f1e")
    colors = [
        "#e74c3c" if val > 0.60 else "#f39c12" if val > 0.35 else "#2ecc71"
        for val in blend_vals
    ]
    bars = ax2.barh(classes, blend_vals, color=colors, edgecolor="white", linewidth=1.2, height=0.55)
    for bar, value in zip(bars, blend_vals):
        ax2.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="white",
        )
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Final Semantic Risk Score", color="white")
    ax2.set_title("Obstacle Risk Map", color="white", fontsize=10, fontweight="bold")
    ax2.axvline(0.60, color="#e74c3c", ls="--", alpha=0.5)
    ax2.axvline(0.35, color="#f39c12", ls="--", alpha=0.5)
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#334")

    ax3 = fig.add_subplot(grid[2])
    ax3.set_facecolor("#0f0f1e")
    xs3 = np.arange(len(classes))
    ax3.bar(xs3, danger_vals, label="P(danger)", color="#e74c3c", alpha=0.85, edgecolor="white", lw=0.7)
    ax3.bar(xs3, safe_vals, bottom=danger_vals, label="P(safe)", color="#2ecc71", alpha=0.85, edgecolor="white", lw=0.7)
    ax3.set_xticks(xs3)
    ax3.set_xticklabels(classes, color="white", fontsize=9)
    ax3.set_ylabel("Probability", color="white")
    ax3.set_ylim(0, 1.05)
    ax3.set_title("CLIP Softmax Probabilities", color="white", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=9, labelcolor="white", framealpha=0.3)
    ax3.tick_params(colors="#aaa")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#334")

    fig.suptitle(
        "CLIP Semantic Risk Engine\n(buildings HIGH, columns HIGH, trees MEDIUM, open sky LOW)",
        fontsize=13,
        fontweight="bold",
        color="white",
        y=1.02,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0a0a16")
    plt.close(fig)


def build_world_brief(
    output_dir: str | os.PathLike[str] | Path,
    model_name: str = CLIP_MODEL_NAME,
    temperature: float = CLIP_TEMPERATURE,
) -> Dict[str, object]:
    output_root = Path(output_dir)
    paths = ensure_artifact_dirs(output_root)
    clip_model, clip_processor, device = _load_clip(model_name)

    mission = MISSION_CANDIDATES[0]
    obstacle_risk = {}
    for cls_name in OBSTACLE_DESCRIPTORS:
        obstacle_risk[cls_name] = _compute_semantic_risk(
            cls_name,
            temperature=temperature,
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=device,
        )

    world_brief = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "temperature": temperature,
        "env_config": WORLD_CONFIG,
        "mission": mission,
        "obstacle_risk": obstacle_risk,
    }

    scores = {key: value["score"] for key, value in obstacle_risk.items()}
    assert scores["buildings"] >= scores["columns"] > scores["trees"] > scores["open_sky"], (
        "Semantic ordering violated: expected buildings >= columns > trees > open_sky"
    )

    world_brief_path = output_root / "world_brief.json"
    with world_brief_path.open("w", encoding="utf-8") as fh:
        json.dump(world_brief, fh, indent=2)

    figure_path = paths["figures"] / "cell2_semantic_risk_fixed.png"
    _build_figure(world_brief, figure_path)
    return world_brief


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RAPTOR-VLA semantic world brief.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_WORLD_BRIEF_PATH.parent),
        help="Artifact root directory where world_brief.json and figures are written.",
    )
    parser.add_argument(
        "--model-name",
        default=CLIP_MODEL_NAME,
        help="CLIP model name to load from Hugging Face.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=CLIP_TEMPERATURE,
        help="Softmax temperature for risk sharpening.",
    )
    args = parser.parse_args()

    print("Loading CLIP semantic engine...")
    world_brief = build_world_brief(args.output_dir, model_name=args.model_name, temperature=args.temperature)
    print(f"Saved world brief to {Path(args.output_dir) / 'world_brief.json'}")
    print(f"Mission: {world_brief['mission']}")
    for cls_name, values in world_brief["obstacle_risk"].items():
        print(
            f"  {cls_name:10s} score={values['score']:.3f} "
            f"clip={values['clip_risk']:.3f} physics={values['physics_risk']:.3f}"
        )


if __name__ == "__main__":
    main()
