#!/usr/bin/env python3
"""Plot MeanRadius snapshots for all models from results/total_stat.txt."""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).parent / "results"
TOTAL_STAT_FILE = RESULTS_DIR / "total_stat.txt"


def parse_total_stat(file_path: Path) -> dict[str, dict[int, float]]:
    model_data: dict[str, dict[int, float]] = {}
    current_model: str | None = None
    current_round: int | None = None
    in_final_section = False

    lines = file_path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()

        if line.startswith("=") and set(line) == {"="} and index + 2 < len(lines):
            maybe_name = lines[index + 1].strip()
            next_line = lines[index + 2].strip()
            if maybe_name and set(next_line) == {"="}:
                current_model = maybe_name
                current_round = None
                in_final_section = False
                model_data.setdefault(current_model, {})
                index += 3
                continue

        if current_model is not None:
            snapshot_match = re.match(r"\[Snapshot end round (\d+)\]", line)
            if snapshot_match:
                current_round = int(snapshot_match.group(1))
                in_final_section = False
            elif line.startswith("[Final position") or line.startswith("[Posizione finale"):
                current_round = 50
                in_final_section = True
            elif current_round is not None:
                mean_x_match = re.search(r"MeanX:\s*([0-9.]+)", line)
                mean_y_match = re.search(r"MeanY:\s*([0-9.]+)", line)
                if mean_x_match and mean_y_match:
                    mean_x = float(mean_x_match.group(1))
                    mean_y = float(mean_y_match.group(1))
                    model_data[current_model][current_round] = float(np.sqrt(mean_x**2 + mean_y**2))
                    if in_final_section:
                        current_round = None
                        in_final_section = False

        index += 1

    return model_data


def main() -> None:
    if not TOTAL_STAT_FILE.exists():
        print(f"Error: {TOTAL_STAT_FILE} was not found. Run generate_total_stat.py first.")
        return

    model_data = parse_total_stat(TOTAL_STAT_FILE)
    if not model_data:
        print("No data were parsed from total_stat.txt.")
        return

    all_rounds = sorted({round_number for rounds in model_data.values() for round_number in rounds})
    if not all_rounds:
        print("No rounds were found in the data.")
        return

    plot_rounds = [round_number for round_number in all_rounds if round_number != 50]
    if 50 in all_rounds:
        plot_rounds.append(50)

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(model_data)))) if len(model_data) <= 10 else plt.cm.tab20(np.linspace(0, 1, len(model_data)))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "X", "P"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, (model, round_values) in enumerate(sorted(model_data.items())):
        ax.plot(
            plot_rounds,
            [round_values.get(round_number, np.nan) for round_number in plot_rounds],
            marker=markers[index % len(markers)],
            linewidth=2,
            markersize=8,
            color=colors[index],
            label=model,
        )

    ax.set_xlabel("Rounds", fontsize=12)
    ax.set_ylabel("MeanRadius", fontsize=12)
    ax.set_title("MeanRadius by model (snapshots from total_stat.txt)", fontsize=14)
    ax.set_xticks(plot_rounds)
    ax.set_xticklabels([str(round_number) if round_number != 50 else "Final" for round_number in plot_rounds])
    ax.legend(loc="best", fontsize=9 if len(model_data) > 5 else 10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = RESULTS_DIR / "meanradius_total_plot.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
