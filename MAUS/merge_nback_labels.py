from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


LOW_TRIALS = {"Trial 1:0back", "Trial 6:0back"}
HIGH_TRIALS = {"Trial 3:3back", "Trial 5:3back"}
MEDIUM_TRIALS = {"Trial 2:2back", "Trial 4:2back"}


def label_trial(trial: str) -> tuple[str, int]:
    if trial in LOW_TRIALS:
        return "low", 0
    if trial in HIGH_TRIALS:
        return "high", 1
    if trial in MEDIUM_TRIALS:
        return "medium", 2
    raise ValueError(f"Unrecognized trial label: {trial}")


def load_features(features_csv: Path) -> pd.DataFrame:
    if not features_csv.exists():
        raise FileNotFoundError(f"Missing features file: {features_csv}")
    return pd.read_csv(features_csv)


def add_labels(df: pd.DataFrame, keep_medium: bool) -> pd.DataFrame:
    labeled = df.copy()
    labels = labeled["trial"].apply(label_trial)
    labeled["mw_label"] = labels.apply(lambda x: x[0])
    labeled["mw_class"] = labels.apply(lambda x: x[1])

    if not keep_medium:
        labeled = labeled[labeled["mw_label"].isin(["low", "high"])].copy()

    labeled["mw_label"] = pd.Categorical(
        labeled["mw_label"],
        categories=["low", "medium", "high"],
        ordered=True,
    )
    return labeled


def save_labeled_outputs(df: pd.DataFrame, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)

    master_csv = output_root / "all_subjects_labeled_features.csv"
    df.to_csv(master_csv, index=False)

    for subject, subject_df in df.groupby("subject", sort=True):
        subject_dir = output_root / f"{int(subject):03d}"
        subject_dir.mkdir(parents=True, exist_ok=True)
        subject_csv = subject_dir / f"{int(subject):03d}_labeled_features.csv"
        subject_df.to_csv(subject_csv, index=False)

    print(f"Saved labeled master table to: {master_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge N-back labels into MAUS feature tables."
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "features_all" / "all_subjects_features.csv",
        help="Path to the extracted feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "labeled_features",
        help="Directory where labeled outputs will be saved.",
    )
    parser.add_argument(
        "--keep-medium",
        action="store_true",
        help="Keep 2-back trials as a separate medium class instead of dropping them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_features(args.features_csv)
    labeled = add_labels(df, keep_medium=args.keep_medium)
    save_labeled_outputs(labeled, args.output_dir)


if __name__ == "__main__":
    main()
