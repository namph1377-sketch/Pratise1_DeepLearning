"""
Vẽ biểu đồ so sánh Test Accuracy của các thí nghiệm FashionMNIST.

Các giá trị bên dưới được chép từ nhật ký thực nghiệm
Hyperparameter_Tunning_Log.md. Biểu đồ gồm kết quả thử kiến trúc và tuning
Learning Rate, Batch Size, Epoch.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


CHECKPOINT_DIR = Path("checkpoints")
OUTPUT_PATH = CHECKPOINT_DIR / "accuracy_comparison.png"

EXPERIMENT_GROUPS = {
    "Kiến trúc mạng": [
        ("Arch 1", 87.92),
        ("Arch 2", 88.14),
        ("Arch 3", 88.02),
        ("Arch 4", 87.35),
        ("Arch 5 (Baseline)", 88.45),
        ("Arch 6", 88.33),
    ],
    "Learning Rate": [
        ("LR = 0.01", 84.70),
        ("LR = 0.0001", 87.93),
    ],
    "Batch Size": [
        ("Batch = 32", 87.98),
        ("Batch = 128", 88.02),
    ],
    "Số Epoch": [
        ("Epoch = 5", 87.23),
        ("Epoch = 15", 88.20),
    ],
}

GROUP_COLORS = {
    "Kiến trúc mạng": "#4C78A8",
    "Learning Rate": "#F58518",
    "Batch Size": "#54A24B",
    "Số Epoch": "#B279A2",
}


def main() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    labels = []
    accuracies = []
    colors = []
    group_ranges = []
    positions = []
    current_position = 0
    group_gap = 0.8

    for group_name, experiments in EXPERIMENT_GROUPS.items():
        start_index = len(labels)
        for experiment_name, accuracy in experiments:
            labels.append(experiment_name)
            accuracies.append(accuracy)
            colors.append(GROUP_COLORS[group_name])
            positions.append(current_position)
            current_position += 1
        end_index = len(labels) - 1
        group_ranges.append((start_index, end_index, group_name))
        current_position += group_gap

    fig, ax = plt.subplots(figsize=(14, 7.5), layout="constrained")
    bars = ax.bar(
        positions,
        accuracies,
        width=0.72,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax.set_title(
        "FashionMNIST Test Accuracy by Experiment",
        fontsize=16,
        fontweight="bold",
        pad=18,
    )
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_xlabel("Experiment configurations (grouped by experiment type)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.set_xlim(-0.7, positions[-1] + 0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)

    for bar, accuracy in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            accuracy + 1.0,
            f"{accuracy:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="medium",
        )

    for start, end, _group_name in group_ranges[:-1]:
        separator_x = (positions[end] + positions[end + 1]) / 2
        ax.axvline(
            separator_x,
            color="#999999",
            linestyle=":",
            linewidth=1,
            alpha=0.8,
        )

    legend_handles = [
        Patch(facecolor=GROUP_COLORS[group_name], label=group_name)
        for group_name in EXPERIMENT_GROUPS
    ]
    ax.legend(
        handles=legend_handles,
        title="Experiment groups",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=4,
        frameon=True,
        fontsize=9,
        borderaxespad=0.5,
    )

    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
