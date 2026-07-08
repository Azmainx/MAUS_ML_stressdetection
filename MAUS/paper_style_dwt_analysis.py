from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (
    GroupKFold,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
SIGNALS = ["ecg", "ppg", "gsr"]
SIGNAL_FILES = {
    "ecg": "inf_ecg.csv",
    "ppg": "inf_ppg.csv",
    "gsr": "inf_gsr.csv",
}
METADATA_COLUMNS = ["subject", "signal", "trial", "mw_label", "mw_class"]


def load_labeled_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing labeled features file: {path}")
    return pd.read_csv(path)


def label_trial(trial: str) -> tuple[str, int] | None:
    if trial in {"Trial 1:0back", "Trial 6:0back"}:
        return "low", 0
    if trial in {"Trial 3:3back", "Trial 5:3back"}:
        return "high", 1
    return None


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    derived = df.copy()
    if {"basic_max", "basic_min"}.issubset(derived.columns):
        derived["basic_range"] = derived["basic_max"] - derived["basic_min"]
    return derived


def make_fused_table(df: pd.DataFrame) -> pd.DataFrame:
    data = add_derived_features(df)
    data = data[data["mw_class"].isin([0, 1])].copy()
    feature_cols = [c for c in data.columns if c not in METADATA_COLUMNS]

    parts = []
    for signal_name, signal_df in data.groupby("signal", sort=True):
        signal_features = signal_df[["subject", "trial", *feature_cols]].copy()
        signal_features = signal_features.rename(columns={col: f"{signal_name}__{col}" for col in feature_cols})
        parts.append(signal_features)

    fused = parts[0]
    for part in parts[1:]:
        fused = fused.merge(part, on=["subject", "trial"], how="inner")

    labels = data[["subject", "trial", "mw_label", "mw_class"]].drop_duplicates()
    fused = fused.merge(labels, on=["subject", "trial"], how="inner")
    return fused.sort_values(["subject", "trial"]).reset_index(drop=True)


def coefficient_features(values: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}

    abs_x = np.abs(x)
    energy = float(np.sum(np.square(x)))
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_range": float(np.max(x) - np.min(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
        f"{prefix}_rms": float(np.sqrt(np.mean(np.square(x)))),
        f"{prefix}_energy": energy,
        f"{prefix}_abs_mean": float(np.mean(abs_x)),
        f"{prefix}_skewness": float(skew(x, bias=False)) if x.size > 2 else 0.0,
        f"{prefix}_kurtosis": float(kurtosis(x, bias=False)) if x.size > 3 else 0.0,
    }


def dwt_features(signal: np.ndarray, wavelet: str = "db4", level: int = 5) -> dict[str, float]:
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 32:
        return {}

    max_level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level)
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)

    features: dict[str, float] = {}
    energies = []
    names = [f"a{level}", *[f"d{i}" for i in range(level, 0, -1)]]
    for name, coeff in zip(names, coeffs):
        coeff_energy = float(np.sum(np.square(coeff)))
        energies.append(coeff_energy)
        features.update(coefficient_features(coeff, f"dwt_{name}"))

    total_energy = float(np.sum(energies))
    for name, energy in zip(names, energies):
        features[f"dwt_{name}_rel_energy"] = energy / total_energy if total_energy > 0 else 0.0
    features["dwt_total_energy"] = total_energy
    return features


def load_processed_signal(data_root: Path, subject: str, signal_name: str) -> pd.DataFrame:
    processed_csv = (
        data_root
        / "plots_filtered_all"
        / subject
        / "csv"
        / f"{subject}_{signal_name}_filtered_standardized.csv"
    )
    if processed_csv.exists():
        return pd.read_csv(processed_csv)

    raw_csv = data_root / "Data" / "Raw_data" / subject / SIGNAL_FILES[signal_name]
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing filtered and raw signal file for {subject} {signal_name}")
    return pd.read_csv(raw_csv)


def build_dwt_table(data_root: Path, labeled_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_csv = output_dir / "dwt_features_by_signal.csv"
    if output_csv.exists():
        return pd.read_csv(output_csv)

    rows: list[dict[str, object]] = []
    subjects = sorted(f"{int(s):03d}" for s in labeled_df["subject"].unique())
    target_trials = sorted(labeled_df["trial"].unique())

    for subject in subjects:
        for signal_name in SIGNALS:
            signal_df = load_processed_signal(data_root, subject, signal_name)
            for trial in target_trials:
                label = label_trial(trial)
                if label is None or trial not in signal_df.columns:
                    continue
                signal = signal_df[trial].to_numpy(dtype=float)
                row: dict[str, object] = {
                    "subject": int(subject),
                    "signal": signal_name,
                    "trial": trial,
                    "mw_label": label[0],
                    "mw_class": label[1],
                }
                row.update(dwt_features(signal))
                rows.append(row)

    dwt_df = pd.DataFrame(rows)
    dwt_df.to_csv(output_csv, index=False)
    return dwt_df


def fuse_signal_rows(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    parts = []
    for signal_name, signal_df in df.groupby("signal", sort=True):
        part = signal_df[["subject", "trial", *feature_cols]].copy()
        part = part.rename(columns={col: f"{signal_name}__{col}" for col in feature_cols})
        parts.append(part)

    fused = parts[0]
    for part in parts[1:]:
        fused = fused.merge(part, on=["subject", "trial"], how="inner")

    labels = df[["subject", "trial", "mw_label", "mw_class"]].drop_duplicates()
    return fused.merge(labels, on=["subject", "trial"], how="inner").sort_values(["subject", "trial"]).reset_index(drop=True)


def clean_xy(fused: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    feature_cols = [c for c in fused.columns if c not in ["subject", "trial", "mw_label", "mw_class"]]
    X = fused[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    usable = [col for col in X.columns if X[col].notna().any() and X[col].nunique(dropna=True) > 1]
    X = X[usable]
    y = fused["mw_class"].astype(int)
    groups = fused["subject"].astype(int)
    return X, y, groups


def pipeline(model: object, selector: object = "passthrough") -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
    ]
    if selector != "passthrough":
        steps.append(("selector", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def mutual_info_score_func(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


def model_spaces() -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "model__n_estimators": [200, 400, 700, 1000],
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.35, 0.5, None],
                "model__bootstrap": [True, False],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "model__n_estimators": [200, 400, 700, 1000],
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_split": [2, 4, 6],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.35, 0.5, None],
                "model__bootstrap": [True, False],
            },
        ),
        "svm_rbf": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            {
                "model__C": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
                "model__gamma": ["scale", 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],
            },
        ),
        "logreg": (
            LogisticRegression(max_iter=10000, class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200, 400, 700],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_depth": [1, 2, 3],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
    }


def selectors(k: int) -> dict[str, object]:
    return {
        "all_features": "passthrough",
        "anova_top": SelectKBest(score_func=f_classif, k=min(k, 80)),
        "mutual_info_top": SelectKBest(score_func=mutual_info_score_func, k=min(k, 80)),
        "extra_trees_importance": SelectFromModel(
            ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced"),
            threshold="median",
        ),
    }


def evaluate_group_and_random(X: pd.DataFrame, y: pd.Series, groups: pd.Series, output_dir: Path) -> tuple[Pipeline, pd.DataFrame]:
    rows = []
    best_score = -np.inf
    best_model: Pipeline | None = None
    group_cv = GroupKFold(n_splits=min(5, groups.nunique()))
    row_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=RANDOM_STATE)
    selector_map = selectors(max(20, min(80, X.shape[1] // 3)))

    for selector_name, selector in selector_map.items():
        for model_name, (model, params) in model_spaces().items():
            clf = pipeline(model, selector)
            group_scores = cross_validate(
                clf,
                X,
                y,
                groups=groups,
                cv=group_cv,
                scoring={"accuracy": "accuracy", "f1": "f1"},
                n_jobs=-1,
            )
            row_scores = cross_validate(
                clf,
                X,
                y,
                cv=row_cv,
                scoring={"accuracy": "accuracy", "f1": "f1"},
                n_jobs=-1,
            )
            rows.append(
                {
                    "selector": selector_name,
                    "model": model_name,
                    "group_accuracy_mean": float(np.mean(group_scores["test_accuracy"])),
                    "group_f1_mean": float(np.mean(group_scores["test_f1"])),
                    "rowwise_accuracy_mean": float(np.mean(row_scores["test_accuracy"])),
                    "rowwise_f1_mean": float(np.mean(row_scores["test_f1"])),
                }
            )

    baseline = pd.DataFrame(rows).sort_values(["group_f1_mean", "group_accuracy_mean"], ascending=False)
    baseline.to_csv(output_dir / "dwt_baseline_group_and_rowwise_results.csv", index=False)

    top_candidates = baseline.head(8)[["selector", "model"]]
    tuned_rows = []
    for _, candidate in top_candidates.iterrows():
        selector_name = candidate["selector"]
        model_name = candidate["model"]
        model, params = model_spaces()[model_name]
        clf = pipeline(model, selector_map[selector_name])
        search = RandomizedSearchCV(
            clf,
            params,
            n_iter=min(25, int(np.prod([len(v) for v in params.values()]))),
            scoring="f1",
            cv=group_cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X, y, groups=groups)

        tuned_rows.append(
            {
                "selector": selector_name,
                "model": model_name,
                "best_group_f1": float(search.best_score_),
                "best_params": json.dumps(search.best_params_),
            }
        )
        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_model = search.best_estimator_
            joblib.dump(best_model, output_dir / "best_dwt_group_model.joblib")

    tuned = pd.DataFrame(tuned_rows).sort_values("best_group_f1", ascending=False)
    tuned.to_csv(output_dir / "dwt_aggressive_tuning_results.csv", index=False)
    if best_model is None:
        raise RuntimeError("No tuned model was produced.")
    return best_model, baseline


def random_holdout_report(model: Pipeline, X: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    rows = []
    for seed in range(50):
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append(
            {
                "seed": seed,
                "accuracy": accuracy_score(y_test, pred),
                "f1": f1_score(y_test, pred),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "random_holdout_50_runs.csv", index=False)


def save_group_oof_report(model: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series, output_dir: Path) -> None:
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=-1)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "best_dwt_group_oof_metrics.csv", index=False)
    report = classification_report(y, pred, target_names=["low", "high"], digits=4)
    (output_dir / "best_dwt_group_classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["low", "high"])
    ax.set_yticks([0, 1], labels=["low", "high"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("DWT best model group-CV confusion matrix")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "best_dwt_group_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rank_features(X: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    filled = X.fillna(0.0)
    forest = ExtraTreesClassifier(n_estimators=700, random_state=RANDOM_STATE, class_weight="balanced")
    forest.fit(filled, y)
    importances = pd.DataFrame({"feature": X.columns, "importance": forest.feature_importances_})
    importances = importances.sort_values("importance", ascending=False)
    importances.to_csv(output_dir / "dwt_extra_trees_feature_importances.csv", index=False)
    importances.head(40).to_csv(output_dir / "dwt_research_ready_top40_features.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper-style DWT feature analysis for MAUS.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the MAUS folder.",
    )
    parser.add_argument(
        "--labeled-features",
        type=Path,
        default=Path(__file__).resolve().parent / "labeled_features" / "all_subjects_labeled_features.csv",
        help="Path to labeled feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models_dwt_paper_comparison",
        help="Directory for DWT analysis outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labeled = load_labeled_features(args.labeled_features)
    base_fused = make_fused_table(labeled)
    dwt_by_signal = build_dwt_table(args.data_root, labeled, args.output_dir)
    dwt_fused = fuse_signal_rows(dwt_by_signal)
    combined = base_fused.merge(
        dwt_fused.drop(columns=["mw_label", "mw_class"]),
        on=["subject", "trial"],
        how="inner",
    )
    combined.to_csv(args.output_dir / "combined_multimodal_dwt_features.csv", index=False)

    X, y, groups = clean_xy(combined)
    rank_features(X, y, args.output_dir)
    best_model, baseline = evaluate_group_and_random(X, y, groups, args.output_dir)
    save_group_oof_report(best_model, X, y, groups, args.output_dir)
    random_holdout_report(best_model, X, y, args.output_dir)

    best_model.fit(X, y)
    joblib.dump(best_model, args.output_dir / "best_dwt_model_refit_all_data.joblib")

    print(f"Combined rows: {len(combined)}")
    print(f"Usable combined features: {X.shape[1]}")
    print("Best baseline comparisons:")
    print(baseline.head(8).to_string(index=False))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
