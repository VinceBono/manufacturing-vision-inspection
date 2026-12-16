"""Plot clean-part workload and defect recall at the control-camera cutoffs."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

DISPLAY = {
    "control": "Control camera",
    "shift": "Darker, blurred camera",
    "glare": "Glare and corner falloff",
}
MODELS = {
    "reference": ("Reference CNN", "#385f83"),
    "normalize": ("Normalize", "#277869"),
    "augment": ("Augment", "#a24f28"),
    "both": ("Both", "#745789"),
}


def save_robustness(report: dict, output: Path) -> None:
    cases = report["pooled"]
    figure = Figure(figsize=(10.1, 1.95 * len(cases) + 1), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(cases), 2, sharex=True, squeeze=False)
    labels, colors = zip(*MODELS.values(), strict=True)
    comparisons = (
        ("false_reject_rate", "Clean units flagged"),
        ("defect_recall", "Defects caught"),
    )
    for row, (camera, variants) in enumerate(cases.items()):
        for column, (key, label) in enumerate(comparisons):
            axis = axes[row, column]
            values = [variants[name]["control_cutoff"][key] for name in MODELS]
            bars = axis.bar(
                range(len(values)),
                [value if value is not None else float("nan") for value in values],
                color=colors,
                width=0.58,
            )
            axis.bar_label(
                bars,
                labels=[f"{value:.1%}" if value is not None else "" for value in values],
                fontsize=8,
                padding=3,
            )
            if column == 0:
                axis.axhline(
                    report["calibration_false_reject_budget"],
                    color="#4b5a64",
                    linestyle="--",
                    alpha=0.72,
                    linewidth=1,
                )
                axis.set_ylabel(DISPLAY[camera], fontsize=9, fontweight="bold")
            if row == 0:
                axis.set_title(label, fontsize=11)
            axis.set_ylim(0, 1.13)
            axis.set_yticks([0.0, 0.5, 1.0])
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.grid(axis="y", alpha=0.19)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[-1]:
        axis.set_xticks(range(len(MODELS)), labels, fontsize=9)
    source = "Simulated held-out lots" if report["source"] == "synthetic" else "KolektorSDD2 images"
    figure.suptitle(
        f"{source} under camera changes",
        fontsize=15,
        fontweight="bold",
        color="#183046",
    )
    budget = report["calibration_false_reject_budget"]
    figure.supxlabel(
        f"Cutoffs fixed on control calibration · dashed line marks the {budget:.0%} calibration budget",
        fontsize=9,
        color="#405064",
    )
    figure.savefig(output, dpi=180, facecolor="white")
