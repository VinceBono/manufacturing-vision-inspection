"""Create a compact research figure from measured inspection metrics."""

from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def save_comparison(report: dict[str, Any], output: Path) -> None:
    figure = Figure(figsize=(11, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    comparisons = [
        ("average_precision", "Average precision"),
        ("defect_recall", "Defects caught"),
        ("false_reject_rate", "Clean units flagged"),
    ]
    display = {
        "test_control": "Control camera",
        "test_shift": "Shifted camera",
        "official_test": "Official test",
    }
    variants = [
        ("texture_logistic", "Texture logistic", "#356b7b", -0.18),
        ("surface_cnn", "Surface CNN", "#cc6b40", 0.18),
    ]
    splits = list(report["models"]["surface_cnn"]["test"])
    x = range(len(splits))
    for axis, (key, title) in zip(axes, comparisons):
        for model, label, color, offset in variants:
            values = [report["models"][model]["test"][split][key] for split in splits]
            heights = [value if value is not None else float("nan") for value in values]
            bars = axis.bar([i + offset for i in x], heights, width=0.32, label=label, color=color)
            axis.bar_label(
                bars,
                labels=[f"{value:.1%}" if value is not None else "" for value in values],
                padding=3,
                fontsize=8,
            )
        if key == "false_reject_rate":
            budget = report["validation_false_reject_budget"]
            axis.axhline(
                budget, color="#415063", linestyle="--", linewidth=1, label="Validation budget"
            )
            axis.legend(loc="upper left", frameon=False, fontsize=8)
        axis.set_title(title, fontsize=11)
        axis.set_xticks(list(x), [display[split] for split in splits], fontsize=9)
        axis.set_ylim(0, 1.08)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    title = (
        "KolektorSDD2 image-level benchmark"
        if report["source"] == "KolektorSDD2"
        else ("Synthetic inspection on held-out production lots")
    )
    figure.suptitle(title, fontsize=15, fontweight="bold")
    figure.savefig(output, dpi=180)
