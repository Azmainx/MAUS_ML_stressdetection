from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
METADATA_COLUMNS = ["subject", "signal", "trial", "mw_label", "mw_class"]


def load_labeled_features(features_csv: Path) -> pd.DataFrame:
    if not features_csv.exists():
        raise FileNotFoundError(f"Missing labeled feature file: {features_csv}")
    return pd.read_csv(features_csv)


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    data = df.copy()
    if "mw_class" not in data.columns:
        raise ValueError("Expected an mw_class column in the labeled features table.")

    data = data[data["mw_class"].isin([0, 1])].copy()
    y = data["mw_class"].astype(int)
    groups = data["subject"].astype(int)
    feature_cols = [c for c in data.columns if c not in METADATA_COLUMNS]
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_feature_cols = X.columns[X.notna().any()].tolist()
    X = X[valid_feature_cols]
    return X, y, groups


def make_models() -> dict[str, Pipeline]:
    return {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
    }


def evaluate_models(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    rows = []
    models = make_models()

    for name, model in models.items():
        scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "accuracy_mean": float(np.mean(scores["test_accuracy"])),
                "accuracy_std": float(np.std(scores["test_accuracy"])),
                "precision_mean": float(np.mean(scores["test_precision"])),
                "recall_mean": float(np.mean(scores["test_recall"])),
                "f1_mean": float(np.mean(scores["test_f1"])),
            }
        )

    return pd.DataFrame(rows).sort_values(by="f1_mean", ascending=False).reset_index(drop=True)


def tune_random_forest(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> GridSearchCV:
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    param_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt", "log2"],
    }
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    return search


def save_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["low", "high"])
    ax.set_yticks([0, 1], labels=["low", "high"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Out-of-fold confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_oof_report(model: Pipeline, X: pd.DataFrame, y: pd.Series, groups: pd.Series, output_dir: Path, prefix: str) -> None:
    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=-1)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / f"{prefix}_oof_metrics.csv", index=False)
    report = classification_report(y, y_pred, target_names=["low", "high"], digits=4)
    (output_dir / f"{prefix}_classification_report.txt").write_text(report, encoding="utf-8")
    save_confusion_matrix(y, y_pred, output_dir / f"{prefix}_confusion_matrix.png")
    print(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train classifiers on the labeled MAUS feature set."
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
        default=Path(__file__).resolve().parent / "models",
        help="Directory where models and reports will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_labeled_features(args.features_csv)
    X, y, groups = prepare_xy(df)
    print(f"Training rows: {len(X)}")
    print(f"Training features after dropping all-missing columns: {X.shape[1]}")

    results = evaluate_models(X, y, groups)
    results_csv = output_dir / "classifier_results.csv"
    results.to_csv(results_csv, index=False)

    best_model_name = results.iloc[0]["model"]
    print(f"Best baseline model: {best_model_name}")
    print(results.to_string(index=False))

    if best_model_name == "random_forest":
        search = tune_random_forest(X, y, groups)
        best_estimator = search.best_estimator_
        best_params = search.best_params_
        pd.DataFrame([best_params]).to_csv(output_dir / "random_forest_best_params.csv", index=False)
        joblib.dump(best_estimator, output_dir / "random_forest_best_model.joblib")
        save_oof_report(best_estimator, X, y, groups, output_dir, "random_forest")
        print("Random forest tuning complete.")
        print(best_params)
    else:
        model = make_models()[best_model_name]
        model.fit(X, y)
        joblib.dump(model, output_dir / f"{best_model_name}_model.joblib")
        save_oof_report(model, X, y, groups, output_dir, best_model_name)

    print(f"Saved results to: {output_dir}")
    print(f"Summary CSV: {results_csv}")


if __name__ == "__main__":
    main()
