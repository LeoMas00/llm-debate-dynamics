#!/usr/bin/env python3
"""Plot StdRadius across selected model-stat files."""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).parent / "results"
FILES = [
    (RESULTS_DIR / "model_stats_turn5.txt", 5),
    (RESULTS_DIR / "model_stats_turn25.txt", 25),
    (RESULTS_DIR / "model_stats.txt", 50),
]


def parse_stdradius(file_path: Path) -> dict[str, float]:
    content = file_path.read_text(encoding="utf-8")
    model_pattern = re.compile(r"Model: (.+?)\n.*?StdRadius: ([\d.]+)", re.DOTALL)
    return {match.group(1).strip(): float(match.group(2)) for match in model_pattern.finditer(content)}


def main() -> None:
    turns = []
    model_data: dict[str, list[float]] = {}

    for file_path, turn in FILES:
        if not file_path.exists():
            print(f"Warning: {file_path} was not found; skipping turn {turn}.")
            continue

        turns.append(turn)
        for model, value in parse_stdradius(file_path).items():
            model_data.setdefault(model, []).append(value)

    if not turns:
        print("No data were found.")
        return

    turns, indices = zip(*sorted(zip(turns, range(len(turns)))))
    turns = list(turns)
    for model in model_data:
        model_data[model] = [model_data[model][index] for index in indices]

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(model_data)))) if len(model_data) <= 10 else plt.cm.tab20(np.linspace(0, 1, len(model_data)))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "X", "P"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, (model, values) in enumerate(model_data.items()):
        ax.plot(turns, values, marker=markers[index % len(markers)], linewidth=2, markersize=10, color=colors[index], label=model)

    ax.set_xlabel("Rounds", fontsize=12)
    ax.set_ylabel("StdRadius", fontsize=12)
    ax.set_title(f"StdRadius by model at {', '.join(map(str, turns))} rounds", fontsize=14)
    ax.legend(loc="best", fontsize=9 if len(model_data) > 5 else 10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(turns)

    plt.tight_layout()
    output_path = RESULTS_DIR / "stradius_plot.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
