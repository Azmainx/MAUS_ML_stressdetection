from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib


if "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FS = 256  # MAUS documentation: Procomp Infiniti sampled ECG, PPG, and GSR at 256 Hz.

SIGNALS = {
    "ecg": "inf_ecg.csv",
    "ppg": "inf_ppg.csv",
    "gsr": "inf_gsr.csv",
}

# Reasonable default bands for physiological cleaning.
# These can be adjusted if you want to match a specific paper more closely.
FILTER_BANDS = {
    "ecg": {"lowcut": 0.5, "highcut": 40.0, "method": "butterworth"},
    "ppg": {"lowcut": 0.1, "highcut": 5.0, "method": "butterworth"},
    "gsr": {"lowcut": 0.05, "highcut": 5.0, "method": "butterworth"},
}


def load_signal(csv_path: Path, max_points: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if max_points is not None:
        df = df.iloc[:max_points].copy()
    return df


def filter_and_scale_signal(df: pd.DataFrame, signal_name: str) -> pd.DataFrame:
    """Apply NeuroKit2 filtering column by column, then standardize each trial."""
    band = FILTER_BANDS[signal_name]
    processed = {}

    for column in df.columns:
        signal = df[column].to_numpy(dtype=float)
        filtered = nk.signal_filter(
            signal,
            sampling_rate=FS,
            lowcut=band["lowcut"],
            highcut=band["highcut"],
            method=band["method"],
            order=5,
        )
        scaled = StandardScaler().fit_transform(np.asarray(filtered).reshape(-1, 1)).ravel()
        processed[column] = scaled

    return pd.DataFrame(processed)


def save_processed_csvs(processed_data: dict[str, pd.DataFrame], output_dir: Path, subject_name: str) -> None:
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for signal_name, df in processed_data.items():
        df.to_csv(csv_dir / f"{subject_name}_{signal_name}_filtered_standardized.csv", index=False)


def plot_trials(ax, df: pd.DataFrame, title: str, time_axis: np.ndarray, ylabel: str) -> None:
    for column in df.columns:
        ax.plot(time_axis, df[column], linewidth=0.8, alpha=0.85, label=column)

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def make_plots(subject_dir: Path, output_dir: Path, max_points: int | None = None, show: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_data: dict[str, pd.DataFrame] = {}
    processed_data: dict[str, pd.DataFrame] = {}

    for signal_name, filename in SIGNALS.items():
        csv_path = subject_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing file: {csv_path}")

        raw_df = load_signal(csv_path, max_points=max_points)
        raw_data[signal_name] = raw_df
        processed_data[signal_name] = filter_and_scale_signal(raw_df, signal_name)

    save_processed_csvs(processed_data, output_dir, subject_dir.name)

    combined_path = output_dir / f"{subject_dir.name}_filtered_comparison.png"
    fig, axes = plt.subplots(len(SIGNALS), 2, figsize=(18, 10), sharex="col")
    if len(SIGNALS) == 1:
        axes = np.array([axes])

    for row_idx, (signal_name, raw_df) in enumerate(raw_data.items()):
        processed_df = processed_data[signal_name]
        time_axis = np.arange(len(raw_df)) / FS

        plot_trials(axes[row_idx, 0], raw_df, f"{signal_name.upper()} raw", time_axis, "Amplitude")
        plot_trials(
            axes[row_idx, 1],
            processed_df,
            f"{signal_name.upper()} filtered + standardized",
            time_axis,
            "Standardized amplitude",
        )

        axes[row_idx, 0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
        axes[row_idx, 1].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)

    fig.suptitle(f"MAUS filtered signals for subject {subject_dir.name}", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(combined_path, dpi=200, bbox_inches="tight")

    for signal_name, raw_df in raw_data.items():
        processed_df = processed_data[signal_name]
        time_axis = np.arange(len(raw_df)) / FS

        fig, axes = plt.subplots(2, 1, figsize=(18, 7), sharex=True)
        plot_trials(axes[0], raw_df, f"{signal_name.upper()} raw", time_axis, "Amplitude")
        plot_trials(
            axes[1],
            processed_df,
            f"{signal_name.upper()} filtered + standardized",
            time_axis,
            "Standardized amplitude",
        )
        axes[0].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
        axes[1].legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        fig_path = output_dir / f"{subject_dir.name}_{signal_name}_filtered.png"
        fig.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    if show:
        plt.show()
    else:
        plt.close("all")

    print(f"Saved filtered plots to: {output_dir}")
    print(f"Combined comparison plot: {combined_path}")


def resolve_subject_dirs(data_root: Path, subject: str | None, all_subjects: bool) -> list[Path]:
    raw_root = data_root / "Data" / "Raw_data"
    subject_dirs = sorted([p for p in raw_root.iterdir() if p.is_dir()])
    if all_subjects or subject is None or subject.lower() == "all":
        return subject_dirs
    if subject.lower() == "first":
        return [subject_dirs[0]]

    subject_dir = raw_root / subject
    if not subject_dir.exists():
        available = ", ".join(p.name for p in subject_dirs)
        raise FileNotFoundError(
            f"Subject folder '{subject}' was not found under {raw_root}.\n"
            f"Available subjects: {available}"
        )
    return [subject_dir]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter and standardize MAUS ECG, PPG, and GSR CSV signals with NeuroKit2."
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
        default="all",
        help="Subject folder name under Data/Raw_data (for example 002). Use 'all' to process every subject or 'first' for the first available subject.",
    )
    parser.add_argument(
        "--all-subjects",
        action="store_true",
        help="Process every subject folder under Data/Raw_data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where plots will be saved. Defaults to MAUS/plots_filtered_all or MAUS/plots_filtered/<subject>.",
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
    subject_dirs = resolve_subject_dirs(args.data_root, args.subject, args.all_subjects)

    if len(subject_dirs) > 1:
        output_root = args.output_dir or (args.data_root / "plots_filtered_all")
    else:
        output_root = args.output_dir or (args.data_root / "plots_filtered" / subject_dirs[0].name)

    for subject_dir in subject_dirs:
        subject_output_dir = output_root if len(subject_dirs) == 1 else output_root / subject_dir.name
        make_plots(subject_dir, subject_output_dir, max_points=args.max_points, show=args.show)


if __name__ == "__main__":
    main()
