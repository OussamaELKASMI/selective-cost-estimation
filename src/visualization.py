"""Recreate distribution and latency figures from observed values."""

import matplotlib.pyplot as plt

from .config import MAX_PRICE


def plot(prices, output):
    """Plot the prices observed in the pilot tables."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, (label, values), color in zip(
        axes, prices.items(), ("steelblue", "orange", "crimson")
    ):
        ax.hist(values, bins=50, range=(0, MAX_PRICE), color=color, edgecolor="white")
        ax.set(title=label, xlabel="Price")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Number of jackets")
    fig.suptitle(
        "Impact of Data Skew on Price Distribution", fontsize=16, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(output / "data_skew.png", dpi=300, bbox_inches="tight")
    print(f"\nSaved trials.csv, summary.csv and data_skew.png in {output.resolve()}")
    plt.close(fig)


def plot_latency(summary, output):
    """Compare total and tail latency across policies in a single live run."""
    labels = ["PostgreSQL", "Cost Only", "Always ML", "Selective ML"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for axis, key, title in zip(
        axes,
        ["wall_sum_ms", "p95_ms"],
        ["Sum of case medians", "95th percentile of case medians"],
    ):
        bars = axis.barh(
            labels,
            [float(row[key]) for row in summary],
            color=["#28566b", "#97adb5", "#e3a04f", "#39816d"],
        )
        axis.invert_yaxis()
        axis.bar_label(bars, fmt="%.2f", padding=3)
        axis.margins(x=0.22)
        axis.set(title=title, xlabel="Latency (ms)")
    fig.savefig(output / "live_latency.pdf")
    plt.close(fig)
