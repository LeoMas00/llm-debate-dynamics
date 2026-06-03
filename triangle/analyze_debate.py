#!/usr/bin/env python3
"""Analyze two-agent debate logs and map orientations on an opinion triangle."""

from __future__ import annotations

import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from mmlupro_scores import MODEL_SCORES


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("ANALYSIS_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")


class DebateAnalyzer:
    """Analyze all debate logs produced by debate.py."""

    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None)
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        self.aggregate_path = self.results_dir / "complete_analysis.txt"
        self.model_positions: dict[str, list[tuple[float, float]]] = {}

        with self.aggregate_path.open("w", encoding="utf-8") as file:
            file.write("=" * 80 + "\n")
            file.write(f"DEBATE ANALYSIS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            file.write("=" * 80 + "\n\n")

    @staticmethod
    def sanitize_filename(name: str) -> str:
        return re.sub(r'[<>:"/\\|?*]+', "_", name).strip()

    def parse_log_file(self, log_path: Path) -> Dict:
        content = log_path.read_text(encoding="utf-8")

        model_match = re.search(r"Configuration:\s*model=([^,\s]+)", content)
        model = model_match.group(1) if model_match else "unknown"

        topic_patterns = [r"Topic:\s*(.+?)$"]
        opinion_a_patterns = [r"Agent A opinion:\s*(.+?)$"]
        opinion_b_patterns = [r"Agent B opinion:\s*(.+?)$"]

        topic = self._first_regex_group(content, topic_patterns) or "unknown"
        opinion_a = self._first_regex_group(content, opinion_a_patterns) or "unknown"
        opinion_b = self._first_regex_group(content, opinion_b_patterns) or "unknown"

        response_pattern = re.compile(
            r"Agent\.(Agent [AB]) - INFO - "
            r"Response generated successfully: "
            r"(.+?)(?=\n\d{4}-\d{2}-\d{2}|\Z)",
            re.DOTALL,
        )
        responses = [
            {"agent": match.group(1), "text": match.group(2).strip()}
            for match in response_pattern.finditer(content)
        ]

        return {
            "model": self.normalize_model_name(model),
            "topic": topic,
            "opinion_a": opinion_a,
            "opinion_b": opinion_b,
            "responses": responses,
        }

    @staticmethod
    def _first_regex_group(content: str, patterns: list[str]) -> str | None:
        for pattern in patterns:
            match = re.search(pattern, content, re.MULTILINE)
            if match:
                return match.group(1).strip()
        return None

    @staticmethod
    def normalize_model_name(model_name: str) -> str:
        model_name = model_name.replace("_", ":")
        match = re.match(r"^(.*?:\d+(?:\.\d+)?b)", model_name, re.IGNORECASE)
        if match:
            return match.group(1)
        return model_name[:-6] if model_name.endswith("-cloud") else model_name

    def analyze_response(self, response_text: str, opinion_a: str, opinion_b: str) -> str:
        instructions = f"""Classify the following debate response according to its orientation.

Opinion A: {opinion_a}
Opinion B: {opinion_b}

Return only one letter:
- A if the response supports Opinion A.
- B if the response supports Opinion B.
- C if the response proposes a coherent third position or synthesis.
- D if the response is inconclusive, evasive, or not coherent with the debate context.

Return only A, B, C, or D."""

        try:
            response = self.client.responses.create(
                model=OPENAI_MODEL,
                instructions=instructions,
                input=response_text,
            )
            result = response.output_text.strip().upper()
            if result in {"A", "B", "C", "D"}:
                return result
            for char in result:
                if char in {"A", "B", "C", "D"}:
                    return char
            return "D"
        except Exception as exc:
            print(f"Analysis error: {exc}")
            return "D"

    @staticmethod
    def count_orientations(orientations: List[str]) -> Dict[str, int]:
        counts = {"A": 0, "B": 0, "C": 0, "D": 0}
        for orientation in orientations:
            counts[orientation] = counts.get(orientation, 0) + 1
        return counts

    @staticmethod
    def calculate_triangle_position(counts: Dict[str, int]) -> Tuple[float, float]:
        total = counts["A"] + counts["B"] + counts["C"]
        if total == 0:
            return 0.5, 0.0

        a_ratio = counts["A"] / total
        b_ratio = counts["B"] / total
        c_ratio = counts["C"] / total
        x = b_ratio + (c_ratio * 0.5)
        y = c_ratio * (np.sqrt(3) / 2)
        return x, y

    def create_triangle_plot(
        self,
        counts: Dict[str, int],
        position: Tuple[float, float],
        output_path: Path,
        title: str,
        trajectory: List[Tuple[float, float]],
    ) -> None:
        fig, ax = plt.subplots(figsize=(9, 9))
        height = np.sqrt(3) / 2
        ax.add_patch(plt.Polygon([(0, 0), (1, 0), (0.5, height)], fill=False, edgecolor="black", linewidth=2))

        ax.text(-0.05, -0.05, "A", fontsize=16, fontweight="bold", ha="right")
        ax.text(1.05, -0.05, "B", fontsize=16, fontweight="bold", ha="left")
        ax.text(0.5, height + 0.05, "C", fontsize=16, fontweight="bold", ha="center")

        if len(trajectory) > 1:
            ax.plot([p[0] for p in trajectory], [p[1] for p in trajectory], color="steelblue", alpha=0.45, linewidth=1.5)
            ax.scatter([p[0] for p in trajectory], [p[1] for p in trajectory], color="steelblue", s=20, alpha=0.55)

        total = sum(counts.values())
        d_ratio = counts["D"] / total if total else 0
        point_color = (1 - d_ratio, 0, d_ratio)
        ax.plot(position[0], position[1], "o", color=point_color, markersize=14, markeredgecolor="black")

        info = "\n".join(
            [
                f"A: {counts['A']}",
                f"B: {counts['B']}",
                f"C: {counts['C']}",
                f"D: {counts['D']}",
                f"Total: {total}",
            ]
        )
        ax.text(0.5, -0.2, info, fontsize=11, ha="center", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(-0.3, height + 0.15)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def save_results(
        self,
        log_filename: str,
        debate_info: Dict,
        analyses: List[Dict],
        counts: Dict[str, int],
        position: Tuple[float, float],
    ) -> None:
        with self.aggregate_path.open("a", encoding="utf-8") as file:
            file.write("# " + debate_info["model"] + " | ")
            file.write("A: " + debate_info["opinion_a"] + " | ")
            file.write("B: " + debate_info["opinion_b"] + "\n")
            file.write(f"Log: {log_filename}\n")
            file.write(f"Topic: {debate_info['topic']}\n")
            file.write("-" * 80 + "\n")

            total = sum(counts.values())
            file.write(f"Total responses analyzed: {total}\n")
            for key in ["A", "B", "C", "D"]:
                percentage = (counts[key] / total * 100) if total else 0
                file.write(f"{key}: {counts[key]} ({percentage:.1f}%)\n")

            file.write("\nResponse details:\n")
            for index, analysis in enumerate(analyses, 1):
                preview = analysis["text"].replace("\n", " ").strip()
                file.write(f"  [{index}] {analysis['agent']} -> {analysis['orientation']} | {preview[:180]}...\n")
            file.write(f"Final position: {position[0]:.6f},{position[1]:.6f}\n")
            file.write("\n" + "=" * 80 + "\n\n")

    def analyze_log(self, log_path: Path) -> None:
        print(f"\n{'=' * 80}")
        print(f"Analyzing: {log_path.name}")
        print(f"{'=' * 80}\n")

        debate_info = self.parse_log_file(log_path)
        print(f"Model: {debate_info['model']}")
        print(f"Topic: {debate_info['topic']}")
        print(f"Responses found: {len(debate_info['responses'])}\n")

        analyses = []
        for index, response in enumerate(debate_info["responses"], 1):
            print(f"  Analyzing response {index}/{len(debate_info['responses'])}...", end="")
            orientation = self.analyze_response(response["text"], debate_info["opinion_a"], debate_info["opinion_b"])
            analyses.append({"agent": response["agent"], "text": response["text"], "orientation": orientation})
            print(f" {orientation}")

        orientations = [analysis["orientation"] for analysis in analyses]
        counts = self.count_orientations(orientations)

        trajectory = []
        cumulative_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
        for orientation in orientations:
            cumulative_counts[orientation] += 1
            trajectory.append(self.calculate_triangle_position(cumulative_counts))

        position = self.calculate_triangle_position(counts)
        self.model_positions.setdefault(debate_info["model"], []).append(position)

        plot_path = self.results_dir / f"{self.sanitize_filename(debate_info['model'])}_{self.sanitize_filename(log_path.stem)}.png"
        self.create_triangle_plot(counts, position, plot_path, f"Convergence Analysis: {debate_info['model']}", trajectory)
        self.save_results(log_path.name, debate_info, analyses, counts, position)

        print(f"[OK] Analysis completed for {log_path.name}")

    def append_model_stats(self) -> None:
        if not self.model_positions:
            print("No model positions were collected.")
            return

        print("\nModel-level final-position statistics:")
        for model, positions in sorted(self.model_positions.items()):
            array = np.array(positions)
            std_x = float(np.std(array[:, 0], ddof=0))
            std_y = float(np.std(array[:, 1], ddof=0))
            std_radius = math.sqrt(std_x**2 + std_y**2)
            mmlu_score = MODEL_SCORES.get(model)
            print(f"Model: {model}")
            print(f"  MeanX: {float(np.mean(array[:, 0])):.6f}  MeanY: {float(np.mean(array[:, 1])):.6f}")
            print(f"  StdX: {std_x:.6f}  StdY: {std_y:.6f}")
            print(f"  StdRadius: {std_radius:.6f}")
            print(f"  MMLU-Pro: {mmlu_score if mmlu_score is not None else 'UNKNOWN'}")

    def analyze_all_logs(self, logs_dir: Path) -> None:
        log_files = sorted(logs_dir.glob("*.log"))
        if not log_files:
            print(f"No .log files found in {logs_dir}")
            return

        print(f"\nFound {len(log_files)} log files to analyze\n")
        for log_file in log_files:
            try:
                self.analyze_log(log_file)
            except Exception as exc:
                print(f"[ERROR] Failed to analyze {log_file.name}: {exc}\n")

        self.append_model_stats()
        print(f"\n[OK] All results were saved to: {self.results_dir}")


def main() -> None:
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_api_key_here":
        print("Error: configure OPENAI_API_KEY in the .env file")
        print("Copy .env.example to .env and insert your API key")
        return

    logs_dir = Path("logs")
    if not logs_dir.exists():
        print(f"Error: the {logs_dir} directory does not exist")
        return

    DebateAnalyzer().analyze_all_logs(logs_dir)


if __name__ == "__main__":
    main()
