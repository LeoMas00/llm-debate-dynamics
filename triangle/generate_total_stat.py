#!/usr/bin/env python3
"""Generate per-model position statistics from triangle-debate analyses."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from mmlupro_scores import MODEL_SCORES


RESULTS_DIR = Path("results")
TOTAL_STAT_FILE = RESULTS_DIR / "total_stat.txt"
ANALYSIS_FILES = [RESULTS_DIR / "complete_analysis.txt"]


def normalize_model_name(raw_name: str) -> str:
    model_name = raw_name.replace("_", ":")
    match = re.match(r"^(.*?:\d+(?:\.\d+)?b)", model_name, re.IGNORECASE)
    if match:
        return match.group(1)
    return model_name[:-6] if model_name.endswith("-cloud") else model_name


def get_mmlu_score(model_name: str):
    return MODEL_SCORES.get(model_name)


def calculate_triangle_position(classes: list[str]) -> tuple[float, float]:
    a_count = classes.count("A")
    b_count = classes.count("B")
    c_count = classes.count("C")
    total = a_count + b_count + c_count
    if total == 0:
        return 0.5, 0.0

    a_ratio = a_count / total
    b_ratio = b_count / total
    c_ratio = c_count / total
    x = (a_ratio * 0.0) + (b_ratio * 1.0) + (c_ratio * 0.5)
    y = c_ratio * (np.sqrt(3) / 2)
    return x, y


def find_analysis_file() -> Path | None:
    for path in ANALYSIS_FILES:
        if path.exists():
            return path
    return None


def parse_complete_analysis(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8")
    debates = []

    block_pattern = re.compile(
        r"# (.+?) \| A: (.+?) \| B: (.+?)\n"
        r"Log: (.+?)\n"
        r"Topic: (.+?)\n"
        r"-+\n"
        r"(?:Total responses analyzed|Totale risposte analizzate): (\d+)\n"
        r"A: (\d+) \([\d.]+%\)\n"
        r"B: (\d+) \([\d.]+%\)\n"
        r"C: (\d+) \([\d.]+%\)\n"
        r"D: (\d+) \([\d.]+%\)\n"
        r"\n(?:Response details|Dettaglio risposte):\n"
        r"((?:[ \t]*\[\d+\].*?\n)+)"
        r"(?:Final position|Posizione finale): ([\-\d.]+),([\-\d.]+)",
        re.MULTILINE,
    )
    orientation_line = re.compile(r"\[\d+\]\s+.*?->\s*([ABCD])\s*\|")

    for match in block_pattern.finditer(content):
        detail_block = match.group(11)
        orientations = [line_match.group(1) for line_match in orientation_line.finditer(detail_block)]
        debates.append(
            {
                "model": normalize_model_name(match.group(1)),
                "log": match.group(4),
                "total": int(match.group(6)),
                "a_count": int(match.group(7)),
                "b_count": int(match.group(8)),
                "c_count": int(match.group(9)),
                "d_count": int(match.group(10)),
                "orientations": orientations,
                "pos_x": float(match.group(12)),
                "pos_y": float(match.group(13)),
            }
        )

    return debates


def position_at_round(debate: dict, round_number: int | None) -> tuple[float, float]:
    if round_number is None:
        return debate["pos_x"], debate["pos_y"]

    responses_needed = round_number * 2
    return calculate_triangle_position(debate["orientations"][:responses_needed])


def collect_positions(debates: list[dict], round_number: int | None) -> dict[str, list[tuple[float, float]]]:
    groups: dict[str, list[tuple[float, float]]] = {}
    for debate in debates:
        if round_number is not None and len(debate["orientations"]) < round_number * 2:
            continue
        groups.setdefault(debate["model"], []).append(position_at_round(debate, round_number))
    return groups


def compute_stats(groups: dict[str, list[tuple[float, float]]]) -> dict[str, dict[str, float]]:
    stats = {}
    for model, positions in groups.items():
        array = np.array(positions)
        std_x = float(np.std(array[:, 0], ddof=0))
        std_y = float(np.std(array[:, 1], ddof=0))
        stats[model] = {
            "mean_x": float(np.mean(array[:, 0])),
            "mean_y": float(np.mean(array[:, 1])),
            "std_x": std_x,
            "std_y": std_y,
            "std_radius": math.sqrt(std_x**2 + std_y**2),
        }
    return stats


def write_model_block(file, model: str, per_round_stats: dict[int, dict], final_stats: dict) -> None:
    file.write("\n" + "=" * 80 + "\n")
    file.write(f"{model}\n")
    file.write("=" * 80 + "\n\n")

    mmlu_score = get_mmlu_score(model)
    file.write(f"MMLU-Pro: {mmlu_score if mmlu_score is not None else 'UNKNOWN'}\n\n")

    for round_number in sorted(per_round_stats):
        file.write(f"[Snapshot end round {round_number}]\n")
        stats = per_round_stats[round_number].get(model)
        if stats is None:
            file.write("  No data available for this round.\n\n")
        else:
            file.write(f"  MeanX: {stats['mean_x']:.6f}  MeanY: {stats['mean_y']:.6f}\n")
            file.write(f"  StdX:  {stats['std_x']:.6f}  StdY:  {stats['std_y']:.6f}\n")
            file.write(f"  StdRadius: {stats['std_radius']:.6f}\n\n")

    file.write("[Final position (full debate)]\n")
    stats = final_stats.get(model)
    if stats is None:
        file.write("  No data available.\n")
    else:
        file.write(f"  MeanX: {stats['mean_x']:.6f}  MeanY: {stats['mean_y']:.6f}\n")
        file.write(f"  StdX:  {stats['std_x']:.6f}  StdY:  {stats['std_y']:.6f}\n")
        file.write(f"  StdRadius: {stats['std_radius']:.6f}\n")


def main() -> None:
    analysis_file = find_analysis_file()
    if analysis_file is None:
        print("Error: no complete analysis file was found. Run analyze_debate.py first.")
        return

    debates = parse_complete_analysis(analysis_file)
    if not debates:
        print(f"Error: no debates were parsed from {analysis_file}")
        return

    print(f"Found {len(debates)} debates in {analysis_file}")
    RESULTS_DIR.mkdir(exist_ok=True)

    max_round = max(len(debate["orientations"]) // 2 for debate in debates)
    per_round_stats = {
        round_number: compute_stats(collect_positions(debates, round_number))
        for round_number in range(1, max_round + 1)
    }
    final_stats = compute_stats(collect_positions(debates, None))

    all_models = set(final_stats)
    for stats in per_round_stats.values():
        all_models.update(stats)

    with TOTAL_STAT_FILE.open("w", encoding="utf-8") as file:
        file.write("POSITION STATISTICS BY MODEL FOR EACH ROUND\n")
        file.write("=" * 80 + "\n")
        file.write(
            "For each model, this file reports mean triangle coordinates, coordinate "
            "standard deviations, and StdRadius after each debate round and at the final position.\n"
        )

        for model in sorted(all_models):
            write_model_block(file, model, per_round_stats, final_stats)

    print(f"Model-level summary written to: {TOTAL_STAT_FILE}")


if __name__ == "__main__":
    main()
