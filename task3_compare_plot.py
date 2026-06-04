"""
Task 3 – Algorithm Comparison Plot
===================================
Compares FedAvg, FedProx, and SCAFFOLD by plotting mean training loss
(average_MSE) over communication rounds, averaged across all clients.

Directory convention
--------------------
After each experiment run, copy the per-client output directories into a
labelled subfolder under Output/:

    Output/
        fedavg/
            flclient-1/runtime_analysis_history.json
            flclient-2/runtime_analysis_history.json
            flclient-3/runtime_analysis_history.json
        fedprox/
            flclient-1/runtime_analysis_history.json
            ...
        scaffold/
            ...

Run this script once all three folders are populated.

Quick-save helper
-----------------
Call `save_current_run("fedavg")` (or "fedprox" / "scaffold") right after a
run completes to copy the live Output/flclient-* data into the right folder
automatically, e.g.:

    python3 task3_compare_plot.py --save fedavg
"""

import json
import os
import shutil
import sys
import argparse
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUTPUT_ROOT = os.path.join(os.path.dirname(__file__), "Output")
CLIENT_DIRS = ["flclient-1", "flclient-2", "flclient-3"]
HISTORY_FILE = "runtime_analysis_history.json"

ALGO_STYLES = {
    "fedavg":  {"color": "#1f77b4", "linestyle": "-",  "marker": "o", "label": "FedAvg"},
    "fedprox": {"color": "#ff7f0e", "linestyle": "--", "marker": "s", "label": "FedProx"},
    "scaffold": {"color": "#2ca02c", "linestyle": "-.", "marker": "^", "label": "SCAFFOLD"},
}


# Data loading
# ---------------------------------------------------------------------------

def load_algo_results(algo: str) -> dict[int, list[float]]:
    """Return {round_no: [mse_client1, mse_client2, ...]} for one algorithm."""
    algo_dir = os.path.join(OUTPUT_ROOT, algo)
    if not os.path.isdir(algo_dir):
        return {}

    round_mses: dict[int, list[float]] = {}
    for client in CLIENT_DIRS:
        path = os.path.join(algo_dir, client, HISTORY_FILE)
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        for rec in records:
            r = int(rec.get("round_no", 0))
            mse = rec.get("average_MSE")
            if mse is not None:
                round_mses.setdefault(r, []).append(float(mse))

    return round_mses


def rounds_and_mean(round_mses: dict[int, list[float]]) -> tuple[list[int], list[float]]:
    """Sort rounds and compute mean MSE per round."""
    sorted_rounds = sorted(round_mses.keys())
    means = [float(np.mean(round_mses[r])) for r in sorted_rounds]
    return sorted_rounds, means


# Plotting
# ---------------------------------------------------------------------------

def plot_comparison(save_path: str | None = None):
    available = {
        algo: load_algo_results(algo)
        for algo in ALGO_STYLES
    }
    available = {a: d for a, d in available.items() if d}

    if not available:
        print(
            "No results found. Populate Output/<algo>/flclient-*/runtime_analysis_history.json\n"
            "or run:  python3 task3_compare_plot.py --save <fedavg|fedprox|scaffold>"
        )
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for algo, round_mses in available.items():
        rounds, means = rounds_and_mean(round_mses)
        style = ALGO_STYLES[algo]
        ax.plot(
            rounds, means,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5,
            linewidth=2,
            label=style["label"],
        )

    ax.set_xlabel("Communication Round", fontsize=13)
    ax.set_ylabel("Mean Training Loss (MSE)", fontsize=13)
    ax.set_title("Task 3 – FedAvg vs FedProx vs SCAFFOLD\nTraining Loss over Communication Rounds", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.4f"))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

    _print_summary_table(available)


def _print_summary_table(available: dict):
    print("\n" + "=" * 60)
    print(f"{'Algorithm':<12} {'Final MSE':>12} {'Min MSE':>12} {'Rounds':>8}")
    print("-" * 60)
    for algo, round_mses in available.items():
        rounds, means = rounds_and_mean(round_mses)
        print(
            f"{ALGO_STYLES[algo]['label']:<12}"
            f"{means[-1]:>12.6f}"
            f"{min(means):>12.6f}"
            f"{len(rounds):>8}"
        )
    print("=" * 60)


# Quick-save helper
# ---------------------------------------------------------------------------

def save_current_run(algo: str):
    """Copy Output/flclient-* into Output/<algo>/flclient-*."""
    dest_root = os.path.join(OUTPUT_ROOT, algo)
    copied = 0
    for client in CLIENT_DIRS:
        src = os.path.join(OUTPUT_ROOT, client)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(dest_root, client)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        copied += 1
    if copied:
        print(f"Saved {copied} client output(s) to Output/{algo}/")
    else:
        print(f"Nothing to save – no flclient-* directories found in {OUTPUT_ROOT}")


# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3 algorithm comparison plot")
    parser.add_argument(
        "--save", metavar="ALGO",
        help="Copy current Output/flclient-* results to Output/<ALGO>/ instead of plotting",
    )
    parser.add_argument(
        "--out", metavar="FILE",
        help="Save the plot to a file instead of displaying it (e.g. task3_plot.png)",
    )
    args = parser.parse_args()

    if args.save:
        algo = args.save.lower()
        if algo not in ALGO_STYLES:
            print(f"Unknown algorithm '{algo}'. Choose from: {', '.join(ALGO_STYLES)}")
            sys.exit(1)
        save_current_run(algo)
    else:
        plot_comparison(save_path=args.out)
