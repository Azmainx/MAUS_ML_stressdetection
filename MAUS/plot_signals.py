from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib


def _configure_backend(show: bool) -> None:
    if not show:
        matplotlib.use("Agg")


_configure_backend(show="--show" in sys.argv)

import matplotlib.pyplot as plt
import pandas as pd


SIGNALS = {
    "ecg": "inf_ecg.csv",
    "ppg": "inf_ppg.csv",
    "gsr": "inf_gsr.csv",
}


def load_signal(csv_path: Path, max_points: int | None = None) -> pd.DataFrame:
    """Load a MAUS signal CSV where each column is one trial."""
    df = pd.read_csv(csv_path)
    if max_points is not None:
        df = df.iloc[:max_points].copy()
    return df


def plot_signal(ax, df: pd.DataFrame, title: str) -> None:
    x = range(len(df))
    for column in df.columns:
        ax.plot(x, df[column], linewidth=0.8, alpha=0.85, label=column)

    ax.set_title(title)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)


def make_plots(subject_dir: Path, output_dir: Path, max_points: int | None = None, show: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = {}
    for signal_name, filename in SIGNALS.items():
        csv_path = subject_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing file: {csv_path}")

        df = load_signal(csv_path, max_points=max_points)
        figures[signal_name] = df

    # Combined overview figure.
    fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(15, 10), sharex=True)
    if len(SIGNALS) == 1:
        axes = [axes]

    for ax, (signal_name, df) in zip(axes, figures.items()):
        plot_signal(ax, df, signal_name.upper())
        ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)

    fig.suptitle(f"MAUS signals for subject {subject_dir.name}", fontsize=14, y=0.995)
    fig.tight_layout()
    combined_path = output_dir / f"{subject_dir.name}_ecg_ppg_gsr.png"
    fig.savefig(combined_path, dpi=200, bbox_inches="tight")

    # Individual signal figures for easier inspection.
    for signal_name, df in figures.items():
        fig, ax = plt.subplots(figsize=(15, 4))
        plot_signal(ax, df, signal_name.upper())
        ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        individual_path = output_dir / f"{subject_dir.name}_{signal_name}.png"
        fig.savefig(individual_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    if show:
        plt.show()
    else:
        plt.close("all")

    print(f"Saved plots to: {output_dir}")
    print(f"Combined plot: {combined_path}")


def resolve_subject_dir(data_root: Path, subject: str | None) -> Path:
    raw_root = data_root / "Data" / "Raw_data"
    if subject is None or subject.lower() == "first":
        subject_dir = sorted([p for p in raw_root.iterdir() if p.is_dir()])[0]
        return subject_dir

    subject_dir = raw_root / subject
    if not subject_dir.exists():
        available = ", ".join(p.name for p in sorted(raw_root.iterdir()) if p.is_dir())
        raise FileNotFoundError(
            f"Subject folder '{subject}' was not found under {raw_root}.\n"
            f"Available subjects: {available}"
        )
    return subject_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MAUS ECG, PPG, and GSR CSV signals."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the MAUS folder. Defaults to the folder containing this script.",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default="first",
        help="Subject folder name under Data/Raw_data (for example 002). Use 'first' to plot the first available subject.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where plots will be saved. Defaults to MAUS/plots/<subject>.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional cap on the number of rows plotted from each CSV.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the plots in a window after saving them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subject_dir = resolve_subject_dir(args.data_root, args.subject)
    output_dir = args.output_dir or (args.data_root / "plots" / subject_dir.name)
    make_plots(subject_dir, output_dir, max_points=args.max_points, show=args.show)


if __name__ == "__main__":
    main()
