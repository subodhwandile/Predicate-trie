import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


WORKLOADS = [
    ("diverse", "Diverse"),
    ("clustered", "Clustered"),
    ("mixed", "Mixed"),
]
SIZES = [1_000, 10_000, 50_000]
METHODS = [
    ("canonical-freq", "canonical-freq", "#d1495b", "-", 2.4),
    ("canonical-sel", "canonical-sel", "#606c38", "-.", 1.5),
    ("canonical", "canonical", "#30638e", "-", 1.5),
    ("canonical-rev", "canonical-rev", "#7768ae", "--", 1.5),
    ("gryphon-best", "gryphon-best", "#edae49", "-", 1.5),
    ("k-index", "k-index", "#2a9d8f", "-", 1.5),
]


def plot_results(results_path: Path) -> tuple[Path, Path]:
    with results_path.open(encoding="utf-8") as source:
        results = json.load(source)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=False)
    for ax, (workload, title) in zip(axes, WORKLOADS):
        for method, label, color, linestyle, linewidth in METHODS:
            speedups = [
                results["workloads"][workload][str(size)]["methods"][method]["speedup"]
                for size in SIZES
            ]
            ax.plot(
                SIZES,
                speedups,
                marker="o",
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                markersize=4,
            )
        ax.set_xscale("log")
        ax.set_xticks(SIZES, ["1k", "10k", "50k"])
        ax.set_title(title)
        ax.set_xlabel("Number of predicates (N)")
        ax.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_ylim(bottom=0)

    axes[0].set_ylabel("Speedup over brute force")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.18, 1, 1))

    pdf_path = results_path.parent / "speedup_chart.pdf"
    png_path = results_path.parent / "speedup_chart.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot speedups from unified benchmark results")
    parser.add_argument(
        "results_json",
        nargs="?",
        default="benchmarks/results/results.json",
        help="path to results.json (default: benchmarks/results/results.json)",
    )
    args = parser.parse_args()
    pdf_path, png_path = plot_results(Path(args.results_json))
    print(f"Wrote {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
