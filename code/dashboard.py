from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from config import ALGO_COLORS, FIGURES_DIR, METRICS_DIR, ensure_artifact_dirs


def build_dashboard(metrics_json_path: str | Path | None = None) -> Path:
    ensure_artifact_dirs()
    metrics_path = Path(metrics_json_path) if metrics_json_path is not None else METRICS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found at {metrics_path}. Run evaluate_suite.py first.")

    with metrics_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    metrics_table = payload["metrics_table"]

    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor("#060612")
    grid = gridspec.GridSpec(3, 4, figure=fig, hspace=0.48, wspace=0.38)
    fig.suptitle(
        "VLA-Guided Drone Pursuit - Final Results Dashboard\nPPO | DDPG | DQN  x  VLA vs Baseline",
        fontsize=16,
        fontweight="bold",
        color="white",
        y=1.01,
    )

    tags = [tag for tag in ALGO_COLORS if tag in metrics_table]
    colors = [ALGO_COLORS[tag] for tag in tags]

    def decorate(ax):
        ax.set_facecolor("#0f0f1e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#334")
        ax.tick_params(colors="#aaa")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("#ccc")
        ax.yaxis.label.set_color("#ccc")
        return ax

    ax1 = decorate(fig.add_subplot(grid[0, :2]))
    rewards = [metrics_table[tag]["Mean Reward"] for tag in tags]
    ax1.barh(range(len(tags)), rewards, color=colors, edgecolor="#222")
    ax1.set_yticks(range(len(tags)))
    ax1.set_yticklabels([tag.replace("_", " ") for tag in tags], fontsize=8, color="white")
    ax1.set_title("Mean Episode Reward (higher = better)")
    ax1.set_xlabel("Reward")
    for idx, value in enumerate(rewards):
        ax1.text(max(0, value) + 0.1, idx, f"{value:.1f}", va="center", color="white", fontsize=8)

    ax2 = decorate(fig.add_subplot(grid[0, 2:]))
    collisions = [metrics_table[tag]["Collisions"] for tag in tags]
    ax2.barh(range(len(tags)), collisions, color=["#e74c3c" if value > 0 else "#2ecc71" for value in collisions])
    ax2.set_yticks(range(len(tags)))
    ax2.set_yticklabels([tag.replace("_", " ") for tag in tags], fontsize=8, color="white")
    ax2.set_title("Total Collisions (lower = safer)")
    ax2.set_xlabel("Collisions")

    ax3 = decorate(fig.add_subplot(grid[1, :2]))
    ideal_zone = [metrics_table[tag]["% Ideal Zone"] for tag in tags]
    ax3.bar(range(len(tags)), ideal_zone, color=colors, edgecolor="#222", width=0.6)
    ax3.set_xticks(range(len(tags)))
    ax3.set_xticklabels([tag.replace("_", "\n") for tag in tags], fontsize=7, color="white")
    ax3.set_ylabel("% Steps")
    ax3.set_title("Time in Ideal Pursuit Zone (2.5-5m)")
    ax3.axhline(50, color="white", ls="--", alpha=0.4)

    ax4 = decorate(fig.add_subplot(grid[1, 2:]))
    avg_risk = [metrics_table[tag]["Avg CLIP Risk"] for tag in tags]
    ax4.bar(range(len(tags)), avg_risk, color=["#e74c3c" if value > 0.3 else "#2ecc71" for value in avg_risk])
    ax4.set_xticks(range(len(tags)))
    ax4.set_xticklabels([tag.replace("_", "\n") for tag in tags], fontsize=7, color="white")
    ax4.set_ylabel("CLIP Risk Score")
    ax4.set_title("Avg Semantic Safety Risk (lower = safer)")

    ax5 = fig.add_subplot(grid[2, :])
    ax5.axis("off")
    col_names = ["Algorithm", "Mean Reward", "Dist (m)", "Ideal%", "Collisions", "CLIP Risk", "Ep Len"]
    rows = []
    for tag in tags:
        metrics = metrics_table[tag]
        rows.append(
            [
                tag.replace("_", " "),
                f"{metrics['Mean Reward']:.2f}",
                f"{metrics['Mean Dist (m)']:.2f}",
                f"{metrics['% Ideal Zone']:.1f}%",
                f"{metrics['Collisions']:.0f}",
                f"{metrics['Avg CLIP Risk']:.3f}",
                f"{metrics['Ep Length']:.0f}",
            ]
        )
    table = ax5.table(cellText=rows, colLabels=col_names, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("#1a1a2e" if row > 0 else "#2c3e7a")
        cell.set_text_props(color="white")
        cell.set_edgecolor("#334")
    ax5.set_title("Full Metrics Summary Table", fontsize=11, fontweight="bold", color="white", pad=15)

    output_path = FIGURES_DIR / "fig6_final_dashboard.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#060612")
    plt.close(fig)
    return output_path


def main() -> None:
    output_path = build_dashboard()
    print(f"Final dashboard saved: {output_path}")


if __name__ == "__main__":
    main()
