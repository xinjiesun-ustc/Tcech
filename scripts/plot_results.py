"""Plot a single dataset/run from tcech.metrics.evaluate, without loading torch."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BLUE, TEAL, PURPLE, GRAY = "#2C5DB5", "#147663", "#7545A5", "#667585"


def calibration(report):
    fig, (ax, hist) = plt.subplots(
        2, 1, figsize=(5, 5), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    bins = [b for b in report["calibration"] if b and b.get("n")]
    ax.plot([0, 1], [0, 1], "--", color=GRAY, label="Ideal calibration")
    if bins:
        ax.scatter(
            [b["mean_p_pass"] for b in bins],
            [b["pass_rate"] for b in bins],
            color=BLUE,
            label="Occupied bins",
            zorder=3,
            clip_on=False,
        )
        hist.bar(
            [b["lower"] for b in bins],
            [b["n"] / report["n"] for b in bins],
            width=[b["upper"] - b["lower"] for b in bins],
            align="edge",
            color=BLUE,
            edgecolor="white",
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="Observed pass rate")
    ax.legend()
    hist.set(xlabel="Predicted pass probability", ylabel="Frequency")
    hist.yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def ambiguity(expert):
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    groups = [expert["ambiguity_groups"].get(g) or {} for g in ("low", "medium", "high")]
    curves = (
        ("top1", "Top-1 agreement", BLUE, "o"),
        ("top3", "Top-3 coverage", TEAL, "s"),
        ("mass", "Expert-supported mass", PURPLE, "D"),
    )
    for shift, (name, label, color, marker) in enumerate(curves, -1):
        xs = [i + shift * 0.05 for i in range(3)]
        ys = [g.get(name) if g.get("n") else None for g in groups]
        ax.plot(xs, ys, color=color, marker=marker, label=label)
        for x, group in zip(xs, groups, strict=False):
            interval = (group.get("bootstrap_95") or {}).get(name)
            if group.get("n") and interval:
                ax.vlines(x, *interval, color=color, lw=1)
                ax.plot([x, x], interval, "_", color=color)
    labels = [
        f"{label}\n(n={group.get('n', 0)})"
        for label, group in zip(("Low", "Medium", "High"), groups, strict=False)
    ]
    ax.set_xticks(range(3), labels)
    ax.set(xlim=(-0.25, 2.25), xlabel="Expert ambiguity", ylabel="Pre-update metric")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=8)
    return fig


def validation(expert):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4), width_ratios=[1, 1.38], layout="constrained"
    )
    left.set_title("(a) Entropy reduction", loc="left")
    left.set(
        xlabel=r"Mean expected gain $D_t$ (nats)",
        ylabel=r"Mean observed reduction $\Delta H_t$ (nats)",
    )
    points = []
    for i, (marker, color) in enumerate(
        zip("osD^", (BLUE, TEAL, PURPLE, "#AB5729"), strict=False), 1
    ):
        q = expert["gain_quartiles"].get(f"Q{i}")
        if q and q.get("n"):
            x, y = q["expected_gain"], q["observed_reduction"]
            points.append((x, y))
            left.scatter(
                x, y, color=color, marker=marker, s=46, zorder=3, label=f"Q{i} (n={q['n']})"
            )
    if points:
        upper = max(max(x, y) for x, y in points)
        left.plot([0, upper], [0, upper], "--", color=GRAY, label="Equal means")
        left.legend(fontsize=8)
    else:
        left.text(0.5, 0.5, "No populated quartiles", ha="center")
    right.set_title("(b) Agreement with expert endorsements", loc="left")
    right.set(xlim=(0, 1), ylim=(0, 1))
    right.axis("off")
    right.text(0, 0.91, f"{expert['n']} paired cases", color=GRAY)
    right.text(1, 0.91, "Before → After", ha="right", color=GRAY)
    changes = (("improved", TEAL), ("unchanged", "#CFD7DF"), ("worsened", "#AE5932"))
    for y, key, label, fmt in (
        (0.64, "top1", "Top-1 agreement", ".1%"),
        (0.23, "mass", "Expert-supported mass", ".3f"),
    ):
        before, after = (expert[stage][key] for stage in ("before", "after"))
        right.text(0, y + 0.1, label, weight="bold")
        right.text(1, y + 0.1, f"{before:{fmt}} → {after:{fmt}}", ha="right", weight="bold")
        offset = 0
        for i, (change, color) in enumerate(changes):
            rate = expert["paired"][key]["rates"][change]
            right.barh(y, rate, left=offset, height=0.095, color=color)
            offset += rate
            right.text(
                i / 2,
                y - 0.14,
                f"{rate:.1%} {change}",
                ha=("left", "center", "right")[i],
                fontsize=8.5,
            )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    if "calibration" not in report:
        parser.error("Expected a single run's metrics.json with calibration bins")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose a new or empty output directory")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )
    plots = [(calibration, report)]
    if report.get("expert"):
        plots.extend([(ambiguity, report["expert"]), (validation, report["expert"])])
    title = args.label
    if report.get("includes_synthetic_demo") is True:
        title = "Includes synthetic demo data" + (f" — {title}" if title else "")
    for draw, data in plots:
        fig = draw(data)
        if title:
            fig.suptitle(title, fontweight="bold")
        output = args.out / f"{draw.__name__}.pdf"
        fig.savefig(output, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
