#!/usr/bin/env python3
"""Fit a second-order ODE to StdRadius trajectories from total_stat.txt."""

from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


INPUT_FILE = os.path.join("results", "total_stat.txt")
OUTPUT_EXCEL = os.path.join("results", "ode_fit_parameters_refit.xlsx")
OUTPUT_CSV = os.path.join("results", "ode_fit_parameters_refit.csv")
PLOT_TIME_STEP = 0.1
FIT_START_TURN = 2
FIT_END_TURN = 40

OBSERVED_COLOR = "#2D6A8A"
FIT_COLOR = "#BC5A45"
GRID_COLOR = "#C9D6DF"
ANNOTATION_BORDER_COLOR = "#9FB3C8"
LEGEND_BORDER_COLOR = "#B8C4CC"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.edgecolor": LEGEND_BORDER_COLOR,
        "axes.labelcolor": "#2F3E46",
        "xtick.color": "#2F3E46",
        "ytick.color": "#2F3E46",
    }
)


def save_figure_with_latex_fallback(fig, path: str) -> None:
    try:
        fig.savefig(path, dpi=300)
    except RuntimeError as exc:
        if plt.rcParams.get("text.usetex"):
            print(f"Warning: LaTeX rendering is unavailable ({exc}). Falling back to Matplotlib text rendering.")
            plt.rcParams["text.usetex"] = False
            fig.savefig(path, dpi=300)
        else:
            raise


def extract_snapshot_radii(stats_text: str) -> list[float]:
    radii = []
    current_round = None

    for raw_line in stats_text.splitlines():
        line = raw_line.strip()
        match = re.match(r"^\[Snapshot end round\s+(\d+)\]$", line)
        if match:
            current_round = int(match.group(1))
            continue

        if current_round is not None and line.startswith("StdRadius:"):
            radii.append(float(line.split(":", 1)[1].strip()))
            current_round = None

    return radii


def parse_models(text: str) -> dict[str, list[float]]:
    chunks = re.split(r"={80}", text)
    models = {}

    for index in range(2, len(chunks), 2):
        if index + 1 >= len(chunks):
            continue

        model_name = chunks[index].strip()
        radii = extract_snapshot_radii(chunks[index + 1])
        if len(radii) >= FIT_START_TURN:
            models[model_name] = radii

    return models


def ode_system(t, y, a, b, c):
    x, v = y
    return [v, c - (a * v) - (b * x)]


def fit_model(model_name: str, y_data_all: list[float]) -> dict | None:
    start_turn = FIT_START_TURN
    end_turn = min(FIT_END_TURN, len(y_data_all))
    t_data = np.arange(start_turn, end_turn + 1)
    y_data = np.array(y_data_all[start_turn - 1 : end_turn])

    if len(y_data) < 5:
        print(f"[{model_name}] Too few points from turn {start_turn} to {end_turn}. Model skipped.")
        return None

    def residuals(params):
        a, b, c, x0, v0 = params
        solution = solve_ivp(
            ode_system,
            [start_turn, end_turn],
            [x0, v0],
            args=(a, b, c),
            t_eval=t_data,
            max_step=0.5,
        )
        if not solution.success or len(solution.y[0]) != len(y_data):
            return np.ones_like(y_data) * 1e6
        return solution.y[0] - y_data

    best_result = None
    best_cost = np.inf
    np.random.seed(42)

    for _ in range(25):
        initial_params = [
            np.random.uniform(0, 5),
            np.random.uniform(0, 5),
            np.random.uniform(0, 1),
            np.random.uniform(y_data[0] - 0.2, y_data[0] + 0.2),
            np.random.uniform(-1, 1),
        ]
        result = least_squares(residuals, initial_params, bounds=([0, 0, -5, -2, -10], [20, 20, 10, 2, 10]))
        if result.cost < best_cost:
            best_cost = result.cost
            best_result = result

    if best_result is None:
        return None

    a, b, c, x0, v0 = best_result.x
    solution_data = solve_ivp(ode_system, [start_turn, end_turn], [x0, v0], args=(a, b, c), t_eval=t_data)
    y_fit = solution_data.y[0]
    ss_res = float(np.sum((y_data - y_fit) ** 2))
    ss_tot = float(np.sum((y_data - np.mean(y_data)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    safe_name = model_name.replace(":", "_").replace(".", "_")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(t_data, y_data, color=OBSERVED_COLOR, edgecolors="white", linewidth=0.8, label="Observed data", zorder=5)

    t_plot = np.arange(start_turn, end_turn + PLOT_TIME_STEP, PLOT_TIME_STEP)
    t_plot = t_plot[t_plot <= end_turn]
    solution_plot = solve_ivp(ode_system, [start_turn, end_turn], [x0, v0], args=(a, b, c), t_eval=t_plot)
    ax.plot(t_plot, solution_plot.y[0], color=FIT_COLOR, linewidth=2.5, label="ODE fit", zorder=4)

    info_text = "\n".join(
        [
            f"a = {a:.4f}",
            f"b = {b:.4f}",
            f"c = {c:.4f}",
            f"x({start_turn}) = {x0:.4f}",
            f"v({start_turn}) = {v0:.4f}",
            f"MSE = {best_cost / len(y_data):.6f}",
            f"R2 = {r_squared:.4f}",
        ]
    )
    ax.text(
        0.98,
        0.98,
        info_text,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor=ANNOTATION_BORDER_COLOR, linewidth=1.2, alpha=0.9),
    )

    ax.set_xlabel("t", fontsize=12)
    ax.set_ylabel("Sr", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.8, color=GRID_COLOR, alpha=0.9)
    legend = ax.legend(frameon=True)
    legend.get_frame().set_edgecolor(LEGEND_BORDER_COLOR)
    legend.get_frame().set_linewidth(1.2)
    legend.get_frame().set_alpha(0.95)
    fig.tight_layout()
    save_figure_with_latex_fallback(fig, os.path.join("results", f"{safe_name}_refit.png"))
    plt.close(fig)

    print(f"[{model_name}] Fit completed. MSE: {best_cost / len(y_data):.6f}")
    return {
        "Model": model_name,
        "Start Turn": start_turn,
        "End Turn": end_turn,
        "a": a,
        "b": b,
        "c": c,
        f"x({start_turn})": x0,
        f"v({start_turn})": v0,
        "Cost (MSE)": best_cost / len(y_data),
        "R2": r_squared,
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)

    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as file:
            text = file.read()
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} was not found.")
        return

    models = parse_models(text)
    print(f"Models extracted successfully: {list(models.keys())}")
    if not models:
        print("Error: no models were extracted. Check the format of total_stat.txt.")
        return

    results = []
    for model_name, y_data_all in models.items():
        print(f"\nStarting fit for: {model_name}")
        result = fit_model(model_name, y_data_all)
        if result is not None:
            results.append(result)

    results_df = pd.DataFrame(results)
    results_df.to_excel(OUTPUT_EXCEL, index=False)
    results_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nExcel saved to: {OUTPUT_EXCEL}")
    print(f"CSV saved to: {OUTPUT_CSV}")
    print("Plots exported to the results directory.")


if __name__ == "__main__":
    main()
