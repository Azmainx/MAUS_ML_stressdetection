from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib


if "--show" not in sys.argv:
    matplotlib.use("Agg")

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch
from scipy.stats import entropy, kurtosis, skew
from sklearn.preprocessing import StandardScaler


FS = 256  # MAUS documentation: ECG, PPG, and GSR were recorded at 256 Hz.

SIGNALS = {
    "ecg": "inf_ecg.csv",
    "ppg": "inf_ppg.csv",
    "gsr": "inf_gsr.csv",
}

FILTER_BANDS = {
    "ecg": {"lowcut": 0.5, "highcut": 40.0, "method": "butterworth"},
    "ppg": {"lowcut": 0.1, "highcut": 5.0, "method": "butterworth"},
    "gsr": {"lowcut": 0.05, "highcut": 5.0, "method": "butterworth"},
}

FALLBACK_PROCESSED_ROOT = "plots_filtered_all"


def load_processed_signal(data_root: Path, subject_dir: Path, signal_name: str) -> pd.DataFrame:
    processed_csv = (
        data_root
        / FALLBACK_PROCESSED_ROOT
        / subject_dir.name
        / "csv"
        / f"{subject_dir.name}_{signal_name}_filtered_standardized.csv"
    )
    if processed_csv.exists():
        return pd.read_csv(processed_csv)

    raw_csv = subject_dir / SIGNALS[signal_name]
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing file: {raw_csv}")

    df = pd.read_csv(raw_csv)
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


def basic_signal_features(signal: np.ndarray) -> dict[str, float]:
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}

    dx = np.diff(x) if x.size > 1 else np.array([0.0])
    abs_x = np.abs(x)

    features: dict[str, float] = {
        "n_samples": float(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "var": float(np.var(x, ddof=1)) if x.size > 1 else 0.0,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "q25": float(np.quantile(x, 0.25)),
        "q75": float(np.quantile(x, 0.75)),
        "iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
        "mad": float(np.mean(np.abs(x - np.mean(x)))),
        "rms": float(np.sqrt(np.mean(np.square(x)))),
        "energy": float(np.sum(np.square(x))),
        "abs_mean": float(np.mean(abs_x)),
        "skewness": float(skew(x, bias=False)) if x.size > 2 else 0.0,
        "kurtosis": float(kurtosis(x, bias=False)) if x.size > 3 else 0.0,
        "zero_crossings": float(np.sum(np.diff(np.signbit(x)) != 0)),
        "line_length": float(np.sum(np.abs(dx))),
        "diff_mean": float(np.mean(dx)),
        "diff_std": float(np.std(dx, ddof=1)) if dx.size > 1 else 0.0,
    }
    return features


def spectral_features(signal: np.ndarray, signal_name: str) -> dict[str, float]:
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return {}

    nperseg = min(len(x), 4096)
    freqs, power = welch(x, fs=FS, nperseg=nperseg)
    power = np.asarray(power, dtype=float)
    power_sum = float(np.sum(power))
    norm_power = power / power_sum if power_sum > 0 else np.zeros_like(power)

    band_map = {
        "ecg": [(0.5, 3.0), (3.0, 10.0), (10.0, 40.0)],
        "ppg": [(0.1, 0.5), (0.5, 3.0), (3.0, 5.0)],
        "gsr": [(0.01, 0.05), (0.05, 0.5), (0.5, 2.0)],
    }

    features: dict[str, float] = {
        "dominant_freq": float(freqs[np.argmax(power)]) if power.size else float("nan"),
        "spectral_entropy": float(entropy(norm_power + 1e-12)),
        "total_power": power_sum,
        "spectral_centroid": float(np.sum(freqs * power) / power_sum) if power_sum > 0 else float("nan"),
    }

    for idx, (low, high) in enumerate(band_map[signal_name], start=1):
        mask = (freqs >= low) & (freqs < high)
        band_power = float(trapezoid(power[mask], freqs[mask])) if np.any(mask) else 0.0
        features[f"band_{idx}_power"] = band_power
        features[f"band_{idx}_rel_power"] = band_power / power_sum if power_sum > 0 else float("nan")

    return features


def peak_features(signal: np.ndarray, signal_name: str) -> dict[str, float]:
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return {}

    features: dict[str, float] = {}

    if signal_name == "ecg":
        signals, info = nk.ecg_process(x, sampling_rate=FS)
        summary = nk.ecg_analyze(signals, sampling_rate=FS).iloc[0].to_dict()
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
        features.update({f"ecg_{k}": v for k, v in summary.items()})
        features["ecg_peak_count"] = float(peaks.size)
        features["ecg_peak_rate_per_min"] = float(peaks.size * 60.0 / (x.size / FS)) if x.size else float("nan")
        if peaks.size > 1:
            intervals = np.diff(peaks) / FS
            features["ecg_rr_mean"] = float(np.mean(intervals))
            features["ecg_rr_std"] = float(np.std(intervals, ddof=1)) if intervals.size > 1 else 0.0
            features["ecg_rr_min"] = float(np.min(intervals))
            features["ecg_rr_max"] = float(np.max(intervals))
        if peaks.size > 0:
            amplitudes = x[peaks]
            features["ecg_peak_amp_mean"] = float(np.mean(amplitudes))
            features["ecg_peak_amp_std"] = float(np.std(amplitudes, ddof=1)) if amplitudes.size > 1 else 0.0
            features["ecg_peak_amp_min"] = float(np.min(amplitudes))
            features["ecg_peak_amp_max"] = float(np.max(amplitudes))
        return features

    if signal_name == "ppg":
        signals, info = nk.ppg_process(x, sampling_rate=FS)
        summary = nk.ppg_analyze(signals, sampling_rate=FS).iloc[0].to_dict()
        peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)
        features.update({f"ppg_{k}": v for k, v in summary.items()})
        features["ppg_peak_count"] = float(peaks.size)
        features["ppg_peak_rate_per_min"] = float(peaks.size * 60.0 / (x.size / FS)) if x.size else float("nan")
        if peaks.size > 1:
            intervals = np.diff(peaks) / FS
            features["ppg_ppi_mean"] = float(np.mean(intervals))
            features["ppg_ppi_std"] = float(np.std(intervals, ddof=1)) if intervals.size > 1 else 0.0
            features["ppg_ppi_min"] = float(np.min(intervals))
            features["ppg_ppi_max"] = float(np.max(intervals))
        if peaks.size > 0:
            amplitudes = x[peaks]
            features["ppg_peak_amp_mean"] = float(np.mean(amplitudes))
            features["ppg_peak_amp_std"] = float(np.std(amplitudes, ddof=1)) if amplitudes.size > 1 else 0.0
            features["ppg_peak_amp_min"] = float(np.min(amplitudes))
            features["ppg_peak_amp_max"] = float(np.max(amplitudes))
        return features

    if signal_name == "gsr":
        signals, info = nk.eda_process(x, sampling_rate=FS)
        summary = nk.eda_analyze(signals, sampling_rate=FS).iloc[0].to_dict()
        features.update({f"gsr_{k}": v for k, v in summary.items()})
        for key in ["SCR_Onsets", "SCR_Peaks", "SCR_Height", "SCR_Amplitude", "SCR_RiseTime", "SCR_Recovery", "SCR_RecoveryTime"]:
            values = np.asarray(info.get(key, []), dtype=float)
            values = values[np.isfinite(values)]
            prefix = f"gsr_{key.lower()}"
            features[f"{prefix}_count"] = float(values.size)
            if values.size > 0:
                features[f"{prefix}_mean"] = float(np.mean(values))
                features[f"{prefix}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                features[f"{prefix}_min"] = float(np.min(values))
                features[f"{prefix}_max"] = float(np.max(values))
        return features

    return features


def extract_trial_features(signal: np.ndarray, signal_name: str) -> dict[str, float]:
    features: dict[str, float] = {}
    features.update({f"basic_{k}": v for k, v in basic_signal_features(signal).items()})
    features.update({f"spec_{k}": v for k, v in spectral_features(signal, signal_name).items()})
    features.update(peak_features(signal, signal_name))
    return features


def subject_feature_rows(data_root: Path, subject_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for signal_name in SIGNALS:
        df = load_processed_signal(data_root, subject_dir, signal_name)
        for column in df.columns:
            signal = df[column].to_numpy(dtype=float)
            row = {
                "subject": subject_dir.name,
                "signal": signal_name,
                "trial": column,
                "n_samples": int(signal.size),
                "duration_sec": float(signal.size / FS),
            }
            row.update(extract_trial_features(signal, signal_name))
            rows.append(row)
    return rows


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
        description="Extract NeuroKit2-based features for all MAUS ECG, PPG, and GSR samples."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the MAUS folder.",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default="all",
        help="Subject folder name under Data/Raw_data, or 'all'.",
    )
    parser.add_argument(
        "--all-subjects",
        action="store_true",
        help="Extract features for every subject folder under Data/Raw_data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to save extracted features. Defaults to MAUS/features_all.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subject_dirs = resolve_subject_dirs(args.data_root, args.subject, args.all_subjects)
    output_root = args.output_dir or (args.data_root / "features_all")
    output_root.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, object]] = []
    for subject_dir in subject_dirs:
        subject_output_dir = output_root / subject_dir.name
        subject_output_dir.mkdir(parents=True, exist_ok=True)

        rows = subject_feature_rows(args.data_root, subject_dir)
        subject_df = pd.DataFrame(rows)
        subject_csv = subject_output_dir / f"{subject_dir.name}_features.csv"
        subject_df.to_csv(subject_csv, index=False)
        all_rows.extend(rows)
        print(f"Saved features to: {subject_csv}")

    master_df = pd.DataFrame(all_rows)
    master_csv = output_root / "all_subjects_features.csv"
    master_df.to_csv(master_csv, index=False)
    print(f"Saved master feature table to: {master_csv}")


if __name__ == "__main__":
    main()
