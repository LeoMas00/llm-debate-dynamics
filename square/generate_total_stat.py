#!/usr/bin/env python3
"""Generate per-model position statistics from square-debate analysis files."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from mmlupro_scores import MODEL_SCORES


RESULTS_DIR = Path("results")
ANALYSIS_DIR = Path("analysis")
OUTPUTS_DIR = Path("outputs")
TOTAL_STAT_FILE = RESULTS_DIR / "total_stat.txt"


def normalize_model_name(model_name: str) -> str:
    if not model_name:
        return "unknown"
    cleaned = re.sub(r"(?i)(^|[\s:_-])cloud([\s:_-]|$)", r"\1", model_name)
    cleaned = re.sub(r"[\s:_-]{2,}", "-", cleaned).strip(" -_:")
    return cleaned or model_name


def aggregate_model_key(model_name: str) -> str:
    normalized = normalize_model_name(model_name)
    size_match = re.search(r"(?i)\d+(?:\.\d+)?\s*b(?:illion)?", normalized)
    if size_match:
        return normalized[: size_match.end()].rstrip(" -_:")
    return normalized


def get_mmlu_score(model_name: str):
    exact = MODEL_SCORES.get(model_name)
    if exact is not None:
        return exact

    key = aggregate_model_key(model_name)
    if key in MODEL_SCORES:
        return MODEL_SCORES[key]

    for score_model, score in MODEL_SCORES.items():
        if aggregate_model_key(score_model) == key:
            return score
    return None


def extract_model_from_output(filename: str) -> str:
    output_path = OUTPUTS_DIR / filename
    if not output_path.exists():
        return "unknown"

    content = output_path.read_text(encoding="utf-8")
    for pattern in [r"Model\s*:\s*(.+)", r"Modello\s*:\s*(.+)", r"LLM\s*:\s*(.+)"]:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            return normalize_model_name(match.group(1).strip())
    return "unknown"


def square_position(classes: list[str]) -> tuple[float, float]:
    counts = {key: classes.count(key) for key in ["A", "B", "C", "D"]}
    total = sum(counts.values())
    if total == 0:
        return 0.5, 0.5
    x = (counts["B"] + counts["C"]) / total
    y = (counts["C"] + counts["D"]) / total
    return x, y


def parse_analysis_file(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    rounds: dict[int, list[str]] = {}
    current_round = None

    for raw_line in content.splitlines():
        round_match = re.match(r"---\s*(?:ROUND|TURNO)\s+(\d+)\s*---", raw_line, re.IGNORECASE)
        if round_match:
            current_round = int(round_match.group(1))
            rounds.setdefault(current_round, [])
            continue

        if current_round is not None:
            class_match = re.match(r".+?:\s*([ABCDE])(?:\s|\(|$)", raw_line.strip())
            if class_match:
                rounds[current_round].append(class_match.group(1))

    filename = path.stem.removesuffix("_analysis") + ".txt"
    return {
        "filename": filename,
        "model": extract_model_from_output(filename),
        "rounds": rounds,
    }


def collect_debates() -> list[dict]:
    analysis_files = sorted(ANALYSIS_DIR.glob("debate_output_*_analysis.txt"))
    debates = [parse_analysis_file(path) for path in analysis_files]
    return [debate for debate in debates if debate["rounds"]]


def position_at_round(debate: dict, round_number: int | None) -> tuple[float, float] | None:
    classes: list[str] = []
    available_rounds = sorted(debate["rounds"])
    selected_rounds = available_rounds if round_number is None else [r for r in available_rounds if r <= round_number]

    if round_number is not None and round_number not in available_rounds:
        return None

    for current_round in selected_rounds:
        classes.extend(debate["rounds"][current_round])
    return square_position(classes)


def collect_positions(debates: list[dict], round_number: int | None) -> dict[str, list[tuple[float, float]]]:
    groups: dict[str, list[tuple[float, float]]] = {}
    for debate in debates:
        position = position_at_round(debate, round_number)
        if position is None:
            continue
        model_key = aggregate_model_key(debate["model"])
        groups.setdefault(model_key, []).append(position)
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
    if not ANALYSIS_DIR.exists():
        print("Error: the analysis directory does not exist. Run analyze_debate.py first.")
        return

    debates = collect_debates()
    if not debates:
        print("Error: no analyzed debates were found.")
        return

    print(f"Found {len(debates)} analyzed debates")
    RESULTS_DIR.mkdir(exist_ok=True)

    max_round = max(max(debate["rounds"]) for debate in debates)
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
            "For each model, this file reports mean square coordinates, coordinate "
            "standard deviations, and StdRadius after each debate round and at the final position.\n"
        )

        for model in sorted(all_models):
            write_model_block(file, model, per_round_stats, final_stats)

    print(f"Model-level summary written to: {TOTAL_STAT_FILE}")


if __name__ == "__main__":
    main()
