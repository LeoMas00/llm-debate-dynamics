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
MAX_FIT_TURN = 40
FIT_START_TURN = 2

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
}

OBSERVED_COLOR = "#2D6A8A"
FIT_COLOR = "#BC5A45"
GRID_COLOR = "#C9D6DF"


def choose_annotation_position(ax, x_values, y_values, box_width=0.30, box_height=0.28, padding=0.03):
    x_limits = ax.get_xlim()
    y_limits = ax.get_ylim()
    x_span = x_limits[1] - x_limits[0]
    y_span = y_limits[1] - y_limits[0]
    if x_span == 0 or y_span == 0:
        return 0.98, 0.98, "right", "top"

    x_norm = (np.asarray(x_values) - x_limits[0]) / x_span
    y_norm = (np.asarray(y_values) - y_limits[0]) / y_span
    candidates = [
        (1 - padding - box_width, 1 - padding, "right", "top"),
        (padding, 1 - padding, "left", "top"),
        (1 - padding - box_width, padding + box_height, "right", "bottom"),
        (padding, padding + box_height, "left", "bottom"),
    ]

    best_candidate = candidates[0]
    best_overlap = None
    for x_anchor, y_anchor, horizontalalignment, verticalalignment in candidates:
        inside_box = (
            (x_norm >= x_anchor)
            & (x_norm <= x_anchor + box_width)
            & (y_norm <= y_anchor)
            & (y_norm >= y_anchor - box_height)
        )
        overlap_count = int(np.count_nonzero(inside_box))
        if best_overlap is None or overlap_count < best_overlap:
            best_overlap = overlap_count
            best_candidate = (x_anchor, y_anchor, horizontalalignment, verticalalignment)
            if overlap_count == 0:
                break
    return best_candidate


def extract_snapshot_radii(text: str) -> dict[str, list[float]]:
    chunks = re.split(r"={80}", text)
    models = {}

    for index in range(2, len(chunks), 2):
        if index + 1 >= len(chunks):
            continue

        model_name = chunks[index].strip()
        stats = chunks[index + 1]
        radii = []

        for raw_line in stats.splitlines():
            line = raw_line.strip()
            if line.startswith("[Final position") or line.startswith("[Posizione finale"):
                break
            if line.startswith("StdRadius:"):
                radii.append(float(line.split(":", 1)[1].strip()))

        if len(radii) >= FIT_START_TURN:
            models[model_name] = radii

    return models


def ode_system(t, y, a, b, c):
    x, v = y
    return [v, c - (a * v) - (b * x)]


def fit_model(model_name: str, y_data_all: list[float]) -> dict | None:
    end_turn = min(len(y_data_all), MAX_FIT_TURN)
    start_turn = FIT_START_TURN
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
        result = least_squares(residuals, initial_params, bounds=([-10, -10, -5, -2, -10], [20, 20, 10, 2, 10]))
        if result.cost < best_cost:
            best_cost = result.cost
            best_result = result

    if best_result is None:
        return None

    a, b, c, x0, v0 = best_result.x
    solution_data = solve_ivp(ode_system, [start_turn, end_turn], [x0, v0], args=(a, b, c), t_eval=t_data)
    y_fit_data = solution_data.y[0]
    ss_res = float(np.sum((y_data - y_fit_data) ** 2))
    ss_tot = float(np.sum((y_data - np.mean(y_data)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    safe_name = model_name.replace(":", "_").replace(".", "_")
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(t_data, y_data, color=OBSERVED_COLOR, edgecolors="white", linewidths=0.7, s=42, label="Observed data", zorder=5)

        t_smooth = np.linspace(start_turn, end_turn, max(400, len(t_data) * 20))
        solution_smooth = solve_ivp(ode_system, [start_turn, end_turn], [x0, v0], args=(a, b, c), t_eval=t_smooth)
        y_fit_smooth = solution_smooth.y[0]
        ax.plot(t_smooth, y_fit_smooth, color=FIT_COLOR, linewidth=2.6, label="ODE fit", zorder=4)

        info_text = (
            f"a = {a:.4f}\n"
            f"b = {b:.4f}\n"
            f"c = {c:.4f}\n"
            f"x({start_turn}) = {x0:.4f}\n"
            f"v({start_turn}) = {v0:.4f}\n"
            f"MSE = {best_cost / len(y_data):.6f}\n"
            f"R2 = {r_squared:.4f}"
        )
        x_anchor, y_anchor, horizontalalignment, verticalalignment = choose_annotation_position(ax, t_smooth, y_fit_smooth)
        ax.text(
            x_anchor,
            y_anchor,
            info_text,
            transform=ax.transAxes,
            verticalalignment=verticalalignment,
            horizontalalignment=horizontalalignment,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#9FB3C8", alpha=0.90),
        )

        ax.set_xlabel("t", fontsize=14)
        ax.set_ylabel("Sr", fontsize=14)
        ax.grid(True, linestyle="--", linewidth=0.8, color=GRID_COLOR, alpha=0.75)
        ax.legend(frameon=True, facecolor="white", edgecolor="#B8C4CC")
        fig.tight_layout()
        fig.savefig(os.path.join("results", f"{safe_name}_refit.png"), dpi=300)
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

    models = extract_snapshot_radii(text)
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
