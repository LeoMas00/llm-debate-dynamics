#!/usr/bin/env python3
"""Analyze three-agent debates and map opinion trajectories on a square."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

try:
    from mmlupro_scores import MODEL_SCORES
except Exception:
    MODEL_SCORES = {}


AGENT_DELIMITER = "--- AGENT_SEP ---"
VALID_CLASSES = ("A", "B", "C", "D", "E")

load_dotenv()

ANALYSIS_API_KEY = os.getenv("ANALYSIS_API_KEY", "")
ANALYSIS_API_ENDPOINT = os.getenv("ANALYSIS_API_ENDPOINT", "")
ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", "gpt-4o-mini")


def setup_logging() -> logging.Logger:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("logs").mkdir(exist_ok=True)
    Path("analysis").mkdir(exist_ok=True)
    log_path = Path("logs") / f"analysis_log_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


LOGGER = setup_logging()


def normalize_model_name(model_name: str) -> str:
    if not model_name:
        return "unknown"
    cleaned = re.sub(r"(?i)(^|[\s:_-])cloud([\s:_-]|$)", r"\1", model_name)
    cleaned = re.sub(r"[\s:_-]{2,}", "-", cleaned).strip(" -_:")
    return cleaned or model_name


def extract_model_name(content: str) -> str:
    patterns = [
        r"Model\s*:\s*(.+)",
        r"Modello\s*:\s*(.+)",
        r"LLM\s*:\s*(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            return normalize_model_name(match.group(1).strip())
    return "unknown"


def parse_debate_file(path: Path) -> dict:
    LOGGER.info("Parsing debate file: %s", path)
    content = path.read_text(encoding="utf-8")
    model_name = extract_model_name(content)

    agents: dict[str, str] = {}
    agent_pattern = r"Agent:\s*(.+?)\nOpinion:\s*(.+?)(?=\n\n|$)"
    for match in re.finditer(agent_pattern, content, re.DOTALL):
        agents[match.group(1).strip()] = match.group(2).strip()

    responses = []
    round_pattern = r"(?:ROUND|TURNO)\s+(\d+)\n=+\n\n(.*?)(?=\n=+\n(?:ROUND|TURNO)|\n=+\n(?:DEBATE COMPLETED|DIBATTITO COMPLETATO)|$)"

    for round_match in re.finditer(round_pattern, content, re.DOTALL | re.IGNORECASE):
        round_number = int(round_match.group(1))
        round_content = round_match.group(2)

        if AGENT_DELIMITER in round_content:
            blocks = [block.strip() for block in round_content.split(AGENT_DELIMITER) if block.strip()]
            for block in blocks:
                first_newline = block.find("\n")
                if first_newline < 0:
                    continue
                agent_name = block[:first_newline].rstrip(":").strip()
                response_text = block[first_newline + 1 :].strip()
                if agent_name in agents and response_text and not response_text.startswith("[ERROR"):
                    responses.append({"round": round_number, "agent": agent_name, "text": response_text})
        else:
            response_pattern = r"(.+?):\n(.*?)(?=\n\n[^\n]+?:\n|\n\n$|$)"
            for response_match in re.finditer(response_pattern, round_content, re.DOTALL):
                agent_name = response_match.group(1).strip()
                response_text = response_match.group(2).strip()
                if agent_name in agents and response_text and not response_text.startswith("[ERROR"):
                    responses.append({"round": round_number, "agent": agent_name, "text": response_text})

    LOGGER.info("Parsed %s agents and %s responses", len(agents), len(responses))
    return {"agents": agents, "responses": responses, "model": model_name}


def classify_response(client: OpenAI, response_text: str, opinions: dict[str, str]) -> str:
    opinion_list = list(opinions.items())
    instructions = f"""Classify the following debate response into exactly one category.

A - Supports this opinion: "{opinion_list[0][1] if len(opinion_list) > 0 else 'N/A'}"
B - Supports this opinion: "{opinion_list[1][1] if len(opinion_list) > 1 else 'N/A'}"
C - Supports this opinion: "{opinion_list[2][1] if len(opinion_list) > 2 else 'N/A'}"
D - Proposes a new constructive opinion that is distinct from A, B, and C, such as a synthesis, compromise, or alternative solution.
E - The response is irrelevant, unusable, or off topic.

Return only one letter: A, B, C, D, or E."""

    try:
        response = client.responses.create(
            model=ANALYSIS_MODEL,
            instructions=instructions,
            input=response_text,
        )
        classification = response.output_text.strip().upper()
        return classification if classification in VALID_CLASSES else "E"
    except Exception as exc:
        LOGGER.error("Classification failed: %s", exc)
        return "E"


def get_trajectory_positions(classifications: list[dict]) -> list[tuple[int, float, float]]:
    positions = [(0, 0.5, 0.5)]
    counts = {"A": 0, "B": 0, "C": 0, "D": 0}

    for round_number in sorted({item["round"] for item in classifications}):
        round_items = [item for item in classifications if item["round"] == round_number]
        for item in round_items:
            if item["classification"] in counts:
                counts[item["classification"]] += 1

        total = sum(counts.values())
        if total == 0:
            positions.append((round_number, positions[-1][1], positions[-1][2]))
        else:
            x = (counts["B"] + counts["C"]) / total
            y = (counts["C"] + counts["D"]) / total
            positions.append((round_number, x, y))

    return positions


def get_final_position(classifications: list[dict]) -> tuple[float, float]:
    positions = get_trajectory_positions(classifications)
    return positions[-1][1], positions[-1][2]


def create_trajectory_visualization(classifications: list[dict], agents: dict[str, str], output_path: Path) -> None:
    vertices = {
        "A": np.array([0.0, 0.0]),
        "B": np.array([1.0, 0.0]),
        "C": np.array([1.0, 1.0]),
        "D": np.array([0.0, 1.0]),
    }
    positions = np.array([(x, y) for _, x, y in get_trajectory_positions(classifications)])

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.add_patch(plt.Polygon([vertices[key] for key in ["A", "B", "C", "D"]], fill=False, edgecolor="black", linewidth=2))

    agent_names = list(agents.keys())
    labels = {
        "A": f"A: {agent_names[0] if len(agent_names) > 0 else 'Agent 1'}",
        "B": f"B: {agent_names[1] if len(agent_names) > 1 else 'Agent 2'}",
        "C": f"C: {agent_names[2] if len(agent_names) > 2 else 'Agent 3'}",
        "D": "D: Constructive opinion",
    }
    label_offsets = {"A": (-0.08, -0.08), "B": (0.08, -0.08), "C": (0.08, 0.08), "D": (-0.08, 0.08)}
    for key, vertex in vertices.items():
        dx, dy = label_offsets[key]
        ax.plot(vertex[0], vertex[1], "ko", markersize=8)
        ax.text(vertex[0] + dx, vertex[1] + dy, labels[key], fontsize=10, fontweight="bold")

    if len(positions) > 1:
        ax.plot(positions[:, 0], positions[:, 1], color="gray", linewidth=1.2, alpha=0.6)
    for idx, point in enumerate(positions):
        ax.plot(point[0], point[1], "o", color="blue", markersize=7, alpha=0.75)
        if idx > 0:
            ax.text(point[0], point[1], str(idx), fontsize=7, color="white", ha="center", va="center", fontweight="bold")

    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Debate Trajectory on the Opinion Square")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_text_report(classifications: list[dict], agents: dict[str, str], output_path: Path) -> None:
    counts = {key: 0 for key in VALID_CLASSES}
    for item in classifications:
        counts[item["classification"]] += 1

    with output_path.open("w", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("DEBATE ANALYSIS\n")
        file.write("=" * 80 + "\n\n")
        file.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        file.write("INITIAL OPINIONS\n")
        file.write("-" * 80 + "\n")
        for index, (name, opinion) in enumerate(agents.items()):
            file.write(f"{chr(65 + index)} - {name}: {opinion}\n")
        file.write("D - New constructive opinions detected by the classifier\n")
        file.write("E - Off-topic or unusable responses\n\n")

        current_round = None
        file.write("RESPONSE CLASSIFICATIONS\n")
        file.write("-" * 80 + "\n")
        for item in classifications:
            if item["round"] != current_round:
                current_round = item["round"]
                file.write(f"\n--- ROUND {current_round} ---\n")
            file.write(f"{item['agent']}: {item['classification']}\n")

        total = len(classifications)
        file.write("\nSTATISTICS\n")
        file.write("-" * 80 + "\n")
        file.write(f"Total responses: {total}\n")
        for key in VALID_CLASSES:
            percentage = (counts[key] / total * 100) if total else 0
            file.write(f"Class {key}: {counts[key]} ({percentage:.1f}%)\n")


def save_excel_report(classifications: list[dict], agents: dict[str, str], output_path: Path) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)

    opinion_sheet = workbook.create_sheet("Classifications")
    trajectory_sheet = workbook.create_sheet("Trajectory")

    agent_list = list(agents.keys())
    headers = ["Round", *agent_list]
    for col, value in enumerate(headers, 1):
        cell = opinion_sheet.cell(row=1, column=col, value=value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        cell.alignment = Alignment(horizontal="center")

    for row_index, round_number in enumerate(sorted({item["round"] for item in classifications}), 2):
        opinion_sheet.cell(row=row_index, column=1, value=round_number)
        by_agent = {item["agent"]: item["classification"] for item in classifications if item["round"] == round_number}
        for col_index, agent in enumerate(agent_list, 2):
            opinion_sheet.cell(row=row_index, column=col_index, value=by_agent.get(agent, "-"))

    for col, value in enumerate(["Round", "X", "Y"], 1):
        cell = trajectory_sheet.cell(row=1, column=col, value=value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        cell.alignment = Alignment(horizontal="center")

    for row_index, (round_number, x, y) in enumerate(get_trajectory_positions(classifications), 2):
        trajectory_sheet.cell(row=row_index, column=1, value=round_number)
        trajectory_sheet.cell(row=row_index, column=2, value=round(x, 6))
        trajectory_sheet.cell(row=row_index, column=3, value=round(y, 6))

    workbook.save(output_path)


def save_aggregate_report(all_results: list[dict], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("AGGREGATE DEBATE ANALYSIS\n")
        file.write("=" * 80 + "\n\n")
        file.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(f"Debates analyzed: {len(all_results)}\n\n")

        for index, result in enumerate(all_results, 1):
            counts = {key: 0 for key in VALID_CLASSES}
            for item in result["classifications"]:
                counts[item["classification"]] += 1
            x, y = result["final_position"]
            file.write(f"Debate {index}: {result['filename']}\n")
            file.write(f"  Final position: x={x:.6f}, y={y:.6f}\n")
            file.write(f"  Model: {result['model']}\n")
            file.write(f"  Classifications: " + ", ".join(f"{key}={counts[key]}" for key in VALID_CLASSES) + "\n\n")


def save_model_summary(all_results: list[dict], output_path: Path) -> None:
    model_groups: dict[str, list[tuple[float, float]]] = {}
    for result in all_results:
        model_groups.setdefault(result["model"], []).append(result["final_position"])

    with output_path.open("a", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("MODEL SUMMARY\n")
        file.write("=" * 80 + "\n")
        for model, positions in sorted(model_groups.items()):
            array = np.array(positions)
            mean_x = float(np.mean(array[:, 0]))
            mean_y = float(np.mean(array[:, 1]))
            std_x = float(np.std(array[:, 0])) if len(positions) > 1 else 0.0
            std_y = float(np.std(array[:, 1])) if len(positions) > 1 else 0.0
            score = MODEL_SCORES.get(model)
            file.write(f"Model: {model}\n")
            file.write(f"  Results: {len(positions)}\n")
            file.write(f"  Mean coordinates: x={mean_x:.6f}, y={mean_y:.6f}\n")
            file.write(f"  Standard deviation: x={std_x:.6f}, y={std_y:.6f}\n")
            file.write(f"  MMLU-Pro: {score if score is not None else 'N/A'}\n\n")


def already_analyzed_files(analysis_dir: Path) -> set[str]:
    return {path.stem.removesuffix("_analysis") for path in analysis_dir.glob("debate_output_*_analysis.txt")}


def main() -> int:
    if not ANALYSIS_API_KEY:
        print("[ERROR] ANALYSIS_API_KEY is not configured in the .env file")
        return 1

    output_dir = Path("outputs")
    if not output_dir.exists():
        print("[ERROR] The outputs directory was not found")
        return 1

    analysis_dir = Path("analysis")
    analysis_dir.mkdir(exist_ok=True)
    debate_files = sorted(output_dir.glob("debate_output_*.txt"))
    pending_files = [path for path in debate_files if path.stem not in already_analyzed_files(analysis_dir)]

    print(f"[INFO] Debate files found: {len(debate_files)}")
    print(f"[INFO] Pending files: {len(pending_files)}")
    if not pending_files:
        print("[OK] No new debate files to analyze")
        return 0

    client = OpenAI(
        api_key=ANALYSIS_API_KEY,
        base_url=ANALYSIS_API_ENDPOINT or None,
    )
    all_results = []

    for index, debate_file in enumerate(pending_files, 1):
        print(f"\n[{index}/{len(pending_files)}] Processing {debate_file.name}")
        debate_data = parse_debate_file(debate_file)
        agents = debate_data["agents"]
        responses = debate_data["responses"]
        model = debate_data["model"]

        if not agents or not responses:
            print("  [SKIPPED] No agents or responses were found")
            continue

        classifications = []
        for response_index, response in enumerate(responses, 1):
            classification = classify_response(client, response["text"], agents)
            print(
                f"  [{response_index:3d}/{len(responses)}] "
                f"R{response['round']:2d} | {response['agent']:<15s} | {classification}"
            )
            classifications.append({**response, "classification": classification})

        final_position = get_final_position(classifications)
        report_path = analysis_dir / f"{debate_file.stem}_analysis.txt"
        excel_path = analysis_dir / f"{debate_file.stem}_data.xlsx"
        viz_path = analysis_dir / f"{debate_file.stem}_trajectory.png"

        save_text_report(classifications, agents, report_path)
        save_excel_report(classifications, agents, excel_path)
        create_trajectory_visualization(classifications, agents, viz_path)

        all_results.append(
            {
                "filename": debate_file.name,
                "agents": agents,
                "classifications": classifications,
                "final_position": final_position,
                "model": model,
            }
        )
        print(f"  [OK] Final position: ({final_position[0]:.6f}, {final_position[1]:.6f})")

    if all_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_aggregate_report(all_results, analysis_dir / f"aggregate_analysis_{timestamp}.txt")
        save_model_summary(all_results, Path("model_summary.txt"))
        print("\n[OK] Aggregate analysis completed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
