"""Plot our scores and Bonnici (2025), Aalto University, Tables 4.10-4.12.

https://aaltodoc.aalto.fi/bitstreams/6ba33f3d-a88f-4526-8002-190054600ccc/download
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PANELS = (
    ("AI roles (our study)", "Pooled macro F1", 3, (
        ("Majority baseline", 0.104),
        ("Titles + abstracts", 0.539),
        ("With claim snippets", 0.696),
    )),
    ("H.264 (Bonnici, 2025)", "Binary F1", 2, (
        ("Tuned SVM", 0.87),
        ("Multimodal BERT", 0.89),
        ("GPT-4o (few-shot)", 0.78),
    )),
    ("H.265 (Bonnici, 2025)", "Binary F1", 2, (
        ("Tuned XGBoost", 0.85),
        ("BERT for Patents", 0.85),
        ("GPT-4o (few-shot)", 0.68),
    )),
    ("H.266 (Bonnici, 2025)", "Binary F1", 2, (
        ("Tuned logistic regression", 0.77),
        ("BERT for Patents", 0.76),
        ("GPT-4o (few-shot)", 0.69),
    )),
)


def main():
    """Write the four task panels to a single vector PDF"""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.8), layout="constrained")
    for ax, (title, metric, decimals, rows) in zip(axes.flat, PANELS):
        labels, scores = zip(*rows)
        bars = ax.barh(
            labels, scores, height=0.58,
            color="#0072b2" if decimals == 3 else "#d55e00",
        )
        ax.bar_label(bars, fmt=f"%.{decimals}f", padding=3)
        ax.set(xlim=(0, 1), xticks=(0, 0.25, 0.5, 0.75, 1), xlabel=metric)
        ax.set_title(title, fontsize=9, loc="left")
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="0.88", linewidth=0.5)
        ax.set_axisbelow(True)

    output = Path(__file__).resolve().parent / "output" / "figures" / "literature.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
