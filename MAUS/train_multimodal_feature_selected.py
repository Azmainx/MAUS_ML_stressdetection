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
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
METADATA_COLUMNS = ["subject", "signal", "trial", "mw_label", "mw_class"]
PAPER_FEATURE_KEYWORDS = [
    "basic_mean",
    "basic_std",
    "basic_range",
    "basic_iqr",
    "basic_skewness",
    "basic_kurtosis",
    "basic_diff_mean",
    "basic_rms",
    "basic_energy",
    "rate_mean",
    "peak_count",
    "peak_amp_mean",
    "hrv_rmssd",
    "hrv_sdnn",
    "hrv_sdsd",
    "hrv_cvnn",
    "hrv_lf",
    "hrv_hf",
    "hrv_vlf",
    "hrv_tp",
    "hrv_lfhf",
    "scr_peaks_count",
    "scr_amplitude_mean",
    "spec_total_power",
    "spec_band",
]


def load_labeled_features(features_csv: Path) -> pd.DataFrame:
    if not features_csv.exists():
        raise FileNotFoundError(f"Missing labeled feature file: {features_csv}")
    return pd.read_csv(features_csv)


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
        signal_features = signal_df[["subject", "trial", "mw_label", "mw_class", *feature_cols]].copy()
        signal_features = signal_features.drop(columns=["mw_label", "mw_class"])
        rename_map = {col: f"{signal_name}__{col}" for col in feature_cols}
        signal_features = signal_features.rename(columns=rename_map)
        parts.append(signal_features)

    fused = parts[0]
    for part in parts[1:]:
        fused = fused.merge(part, on=["subject", "trial"], how="inner")

    labels = data[["subject", "trial", "mw_label", "mw_class"]].drop_duplicates()
    fused = fused.merge(labels, on=["subject", "trial"], how="inner")
    return fused.sort_values(["subject", "trial"]).reset_index(drop=True)


def split_xy(fused: pd.DataFrame, feature_cols: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    cols = feature_cols or [c for c in fused.columns if c not in ["subject", "trial", "mw_label", "mw_class"]]
    X = fused[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    usable_cols = [col for col in X.columns if X[col].notna().any() and X[col].nunique(dropna=True) > 1]
    X = X[usable_cols]
    y = fused["mw_class"].astype(int)
    groups = fused["subject"].astype(int)
    return X, y, groups


def paper_subset_columns(columns: list[str]) -> list[str]:
    selected = []
    for column in columns:
        normalized = column.lower()
        if any(keyword in normalized for keyword in PAPER_FEATURE_KEYWORDS):
            selected.append(column)
    return selected


def save_feature_list(columns: list[str], output_path: Path) -> None:
    pd.DataFrame({"feature": columns}).to_csv(output_path, index=False)


def save_ranked_feature_tables(X: pd.DataFrame, y: pd.Series, output_dir: Path) -> list[str]:
    filled = X.fillna(0.0)

    f_scores, p_values = f_classif(filled, y)
    anova = pd.DataFrame(
        {
            "feature": X.columns,
            "f_score": np.nan_to_num(f_scores, nan=0.0),
            "p_value": np.nan_to_num(p_values, nan=1.0),
        }
    ).sort_values("f_score", ascending=False)
    anova.to_csv(output_dir / "anova_feature_scores.csv", index=False)

    mi_scores = mutual_info_classif(filled, y, random_state=RANDOM_STATE)
    mutual_info = pd.DataFrame(
        {
            "feature": X.columns,
            "mutual_info": mi_scores,
        }
    ).sort_values("mutual_info", ascending=False)
    mutual_info.to_csv(output_dir / "mutual_info_feature_scores.csv", index=False)

    forest = ExtraTreesClassifier(n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced")
    forest.fit(filled, y)
    importances = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": forest.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv(output_dir / "extra_trees_feature_importances.csv", index=False)

    # A compact subset that must be supported by at least two different ranking views.
    top_anova = set(anova.head(35)["feature"])
    top_mi = set(mutual_info.head(35)["feature"])
    top_tree = set(importances.head(35)["feature"])
    voted = []
    for feature in X.columns:
        votes = int(feature in top_anova) + int(feature in top_mi) + int(feature in top_tree)
        if votes >= 2:
            voted.append((feature, votes))

    selected = [feature for feature, _ in sorted(voted, key=lambda item: (-item[1], item[0]))]
    if len(selected) < 20:
        selected = importances.head(30)["feature"].tolist()
    save_feature_list(selected, output_dir / "final_research_ready_selected_features.csv")
    return selected


def selector_candidates() -> dict[str, object]:
    return {
        "all_features": "passthrough",
        "anova_top_25": SelectKBest(score_func=f_classif, k=25),
        "mutual_info_top_25": SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=RANDOM_STATE), k=25),
        "extra_trees_importance": SelectFromModel(
            ExtraTreesClassifier(n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced"),
            threshold="median",
        ),
    }


def model_search_spaces() -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 4, 8, 12],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, None],
                "model__bootstrap": [True, False],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 4, 8, 12],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, None],
                "model__bootstrap": [True, False],
            },
        ),
        "svm_rbf": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            {
                "model__C": [0.03, 0.1, 0.3, 1, 3, 10, 30],
                "model__gamma": ["scale", 0.001, 0.003, 0.01, 0.03, 0.1],
            },
        ),
        "logreg": (
            LogisticRegression(max_iter=10000, class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                "model__penalty": ["l2"],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200, 400],
                "model__learning_rate": [0.01, 0.03, 0.1],
                "model__max_depth": [1, 2, 3],
                "model__subsample": [0.8, 1.0],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
    }


def make_pipeline(selector: object, model: object) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
    ]
    if selector != "passthrough":
        steps.append(("selector", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def evaluate_baselines(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    rows = []
    group_cv = GroupKFold(n_splits=min(5, groups.nunique()))
    scoring = {"accuracy": "accuracy", "f1": "f1", "precision": "precision", "recall": "recall"}

    for selector_name, selector in selector_candidates().items():
        for model_name, (model, _) in model_search_spaces().items():
            pipe = make_pipeline(selector, model)
            scores = cross_validate(pipe, X, y, groups=groups, cv=group_cv, scoring=scoring, n_jobs=-1)
            rows.append(
                {
                    "selector": selector_name,
                    "model": model_name,
                    "accuracy_mean_group_cv": float(np.mean(scores["test_accuracy"])),
                    "accuracy_std_group_cv": float(np.std(scores["test_accuracy"])),
                    "f1_mean_group_cv": float(np.mean(scores["test_f1"])),
                    "precision_mean_group_cv": float(np.mean(scores["test_precision"])),
                    "recall_mean_group_cv": float(np.mean(scores["test_recall"])),
                }
            )
    return pd.DataFrame(rows).sort_values(["f1_mean_group_cv", "accuracy_mean_group_cv"], ascending=False)


def tune_models(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    output_dir: Path,
    candidate_pairs: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame]:
    group_cv = GroupKFold(n_splits=min(5, groups.nunique()))
    rows = []
    best_score = -np.inf
    best_estimator: Pipeline | None = None

    selectors = selector_candidates()
    models = model_search_spaces()

    for _, candidate in candidate_pairs.iterrows():
        selector_name = candidate["selector"]
        model_name = candidate["model"]
        selector = selectors[selector_name]
        model, params = models[model_name]
        pipe = make_pipeline(selector, model)
        search = RandomizedSearchCV(
            pipe,
            params,
            n_iter=min(20, int(np.prod([len(v) for v in params.values()]))),
            scoring="f1",
            cv=group_cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X, y, groups=groups)

        row = {
            "selector": selector_name,
            "model": model_name,
            "best_f1_group_cv": float(search.best_score_),
            "best_params": json.dumps(search.best_params_),
        }
        rows.append(row)
        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_estimator = search.best_estimator_
            joblib.dump(best_estimator, output_dir / "best_model.joblib")

    if best_estimator is None:
        raise RuntimeError("No estimator was trained.")
    return best_estimator, pd.DataFrame(rows).sort_values("best_f1_group_cv", ascending=False)


def rowwise_reference_score(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=cv, scoring={"accuracy": "accuracy", "f1": "f1"}, n_jobs=-1)
    return {
        "accuracy_mean_rowwise_cv": float(np.mean(scores["test_accuracy"])),
        "accuracy_std_rowwise_cv": float(np.std(scores["test_accuracy"])),
        "f1_mean_rowwise_cv": float(np.mean(scores["test_f1"])),
        "f1_std_rowwise_cv": float(np.std(scores["test_f1"])),
    }


def save_oof_outputs(model: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series, output_dir: Path) -> None:
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=-1)
    metrics = {
        "accuracy_group_oof": accuracy_score(y, pred),
        "f1_group_oof": f1_score(y, pred),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "best_model_group_oof_metrics.csv", index=False)
    report = classification_report(y, pred, target_names=["low", "high"], digits=4)
    (output_dir / "best_model_group_classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["low", "high"])
    ax.set_yticks([0, 1], labels=["low", "high"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Best model group-CV confusion matrix")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "best_model_group_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train tuned multimodal MAUS classifiers with feature selection."
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "labeled_features" / "all_subjects_labeled_features.csv",
        help="Path to the labeled feature CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models_feature_selected",
        help="Directory where fused features, reports, and models will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_labeled_features(args.features_csv)
    fused = make_fused_table(df)
    fused.to_csv(output_dir / "multimodal_fused_features.csv", index=False)

    all_feature_cols = [c for c in fused.columns if c not in ["subject", "trial", "mw_label", "mw_class"]]
    paper_cols = paper_subset_columns(all_feature_cols)
    paper_fused = fused[["subject", "trial", "mw_label", "mw_class", *paper_cols]]
    paper_fused.to_csv(output_dir / "paper_inspired_feature_subset.csv", index=False)
    save_feature_list(paper_cols, output_dir / "paper_inspired_selected_features.csv")

    X, y, groups = split_xy(fused)
    X_paper, _, _ = split_xy(fused, paper_cols)
    final_selected_cols = save_ranked_feature_tables(X, y, output_dir)
    reduced_fused = fused[["subject", "trial", "mw_label", "mw_class", *final_selected_cols]]
    reduced_fused.to_csv(output_dir / "final_research_ready_feature_subset.csv", index=False)
    print(f"Fused rows: {len(fused)}")
    print(f"Full fused usable features: {X.shape[1]}")
    print(f"Paper-inspired usable features: {X_paper.shape[1]}")
    print(f"Final selected research-ready features: {len(final_selected_cols)}")

    baseline_results = evaluate_baselines(X, y, groups)
    baseline_results.to_csv(output_dir / "feature_selector_baseline_results.csv", index=False)
    print("Best baseline combinations:")
    print(baseline_results.head(8).to_string(index=False))

    tuning_candidates = baseline_results.head(6)[["selector", "model"]]
    best_model, tuned_results = tune_models(X, y, groups, output_dir, tuning_candidates)
    tuned_results.to_csv(output_dir / "aggressive_tuning_results.csv", index=False)
    save_oof_outputs(best_model, X, y, groups, output_dir)
    best_model.fit(X, y)
    joblib.dump(best_model, output_dir / "best_model_refit_all_data.joblib")

    rowwise = rowwise_reference_score(best_model, X, y)
    pd.DataFrame([rowwise]).to_csv(output_dir / "rowwise_reference_cv_metrics.csv", index=False)

    print("Best tuned combinations:")
    print(tuned_results.head(8).to_string(index=False))
    print("Row-wise reference CV:")
    print(pd.DataFrame([rowwise]).to_string(index=False))
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
