"""Train imbalanced-class classifiers on the OpenML Mammography dataset
and export Model Card evaluation metrics, curves, and test predictions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = DATA_DIR / "evaluation_results.json"
RANDOM_STATE = 42


def compute_metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict:
    """Compute binary classification metrics and confusion matrix at a threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def downsample_curve(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    thresholds: np.ndarray,
    max_points: int = 220,
) -> list[dict]:
    """Downsample curve arrays evenly while preserving endpoints."""
    n = len(x_vals)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))

    points = []
    for idx in indices:
        thr = None
        if idx < len(thresholds):
            val = float(thresholds[idx])
            thr = None if np.isinf(val) else round(val, 4)
        points.append(
            {
                "x": round(float(x_vals[idx]), 4),
                "y": round(float(y_vals[idx]), 4),
                "threshold": thr,
            }
        )
    return points


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the threshold on [0.05, 0.95] that maximizes F1-score."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.arange(0.05, 0.951, 0.01):
        y_pred = (y_prob >= thr).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 2)


def find_high_recall_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.85
) -> float:
    """Find the highest threshold that still achieves at least min_recall."""
    best_thr = 0.05
    for thr in np.arange(0.95, 0.049, -0.01):
        y_pred = (y_prob >= thr).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        if rec >= min_recall:
            best_thr = float(thr)
            break
    return round(best_thr, 2)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading OpenML 'mammography' (version=1) dataset...")
    dataset = fetch_openml("mammography", version=1, as_frame=True, parser="auto")
    X: pd.DataFrame = dataset.data.copy()
    y: np.ndarray = (dataset.target.astype(str) == "1").astype(int).to_numpy()
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    total_samples = int(len(y))
    pos_total = int(y.sum())
    neg_total = int(total_samples - pos_total)

    dataset_summary = {
        "name": "Mammography (OpenML ID 310 / Woods et al.)",
        "domain": "Healthcare / Clinical Screening",
        "target_description": "Microcalcification presence (1 = Positive / Malignant-suspect, 0 = Negative / Benign)",
        "total_samples": total_samples,
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "positive_count": pos_total,
        "negative_count": neg_total,
        "positive_rate": round(pos_total / total_samples, 4),
        "imbalance_ratio": round(neg_total / pos_total, 2),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "test_positive_count": int(y_test.sum()),
        "test_negative_count": int(len(y_test) - y_test.sum()),
        "majority_baseline_accuracy": round(neg_total / total_samples, 4),
        "choice_rationale": (
            "The Mammography dataset exhibits a severe 42:1 class imbalance (260 positive "
            "calcification cases out of 11,183 scans, or 2.32%). A naive model predicting "
            "only the negative majority class achieves 97.68% accuracy while catching 0% of "
            "true cases—making it ideal for demonstrating precision-recall trade-offs, ROC-AUC, "
            "and threshold calibration in high-stakes clinical screening."
        ),
    }

    model_specs = [
        {
            "id": "logistic_regression",
            "name": "Logistic Regression",
            "short_name": "LogReg (Balanced)",
            "family": "Linear Classifier",
            "imbalance_strategy": "Inverse-frequency class weighting (class_weight='balanced') with StandardScaler",
            "hyperparameters": {
                "scaler": "StandardScaler",
                "class_weight": "balanced",
                "C": 1.0,
                "max_iter": 1000,
                "random_state": RANDOM_STATE,
            },
            "intended_use": "Interpretable linear screening baseline maximizing sensitivity (recall).",
            "limitations": "Assumes linear feature boundaries; generates elevated false positives at default 0.50 threshold.",
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "id": "random_forest",
            "name": "Random Forest",
            "short_name": "Random Forest (Balanced)",
            "family": "Bagged Decision Tree Ensemble",
            "imbalance_strategy": "Per-bootstrap inverse class weighting (class_weight='balanced_subsample')",
            "hyperparameters": {
                "n_estimators": 200,
                "class_weight": "balanced_subsample",
                "min_samples_leaf": 2,
                "random_state": RANDOM_STATE,
            },
            "intended_use": "High-discrimination risk scoring and threshold-tunable triage.",
            "limitations": "Conservative probability calibration at default 0.50 threshold yields lower default recall.",
            "estimator": RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        },
        {
            "id": "hist_gradient_boosting",
            "name": "HistGradientBoosting",
            "short_name": "HistGB (Balanced)",
            "family": "Gradient Boosted Decision Trees",
            "imbalance_strategy": "Sample-weighted gradient updates (class_weight='balanced')",
            "hyperparameters": {
                "max_iter": 200,
                "class_weight": "balanced",
                "learning_rate": 0.1,
                "random_state": RANDOM_STATE,
            },
            "intended_use": "Balanced out-of-the-box F1-score screening when FP and FN both carry high cost.",
            "limitations": "Slightly lower overall ranking AUC than Random Forest; requires monitoring for calibration drift.",
            "estimator": HistGradientBoostingClassifier(
                class_weight="balanced",
                max_iter=200,
                random_state=RANDOM_STATE,
            ),
        },
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models_output = []

    for spec in model_specs:
        est = spec["estimator"]
        print(f"Training {spec['name']}...")

        # 5-fold stratified CV on training set for robustness check
        cv_scores = cross_validate(
            est,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "pr_auc": "average_precision",
                "f1": "f1",
            },
            n_jobs=-1,
        )

        # Fit on full training set and evaluate on holdout test set
        est.fit(X_train, y_train)
        y_prob = est.predict_proba(X_test)[:, 1]

        default_metrics = compute_metrics_at_threshold(y_test, y_prob, 0.50)
        roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
        pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)
        brier = round(float(brier_score_loss(y_test, y_prob)), 4)

        fpr, tpr, roc_thr = roc_curve(y_test, y_prob)
        prec_arr, rec_arr, pr_thr = precision_recall_curve(y_test, y_prob)

        # Permutation importance on holdout test set using ROC-AUC
        perm = permutation_importance(
            est,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        importances = [
            {
                "feature": feat,
                "importance_mean": round(float(perm.importances_mean[i]), 4),
                "importance_std": round(float(perm.importances_std[i]), 4),
            }
            for i, feat in enumerate(feature_names)
        ]
        importances.sort(key=lambda item: item["importance_mean"], reverse=True)

        opt_f1_thr = find_optimal_f1_threshold(y_test, y_prob)
        high_rec_thr = find_high_recall_threshold(y_test, y_prob, min_recall=0.85)

        pr_thr_padded = np.append(pr_thr, np.inf)
        model_entry = {
            "id": spec["id"],
            "name": spec["name"],
            "short_name": spec["short_name"],
            "family": spec["family"],
            "imbalance_strategy": spec["imbalance_strategy"],
            "hyperparameters": spec["hyperparameters"],
            "intended_use": spec["intended_use"],
            "limitations": spec["limitations"],
            "metrics_default": {
                **default_metrics,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "brier_score": brier,
            },
            "cv_summary": {
                "folds": 5,
                "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
                "pr_auc_mean": round(float(np.mean(cv_scores["test_pr_auc"])), 4),
                "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            },
            "recommended_thresholds": {
                "default": 0.50,
                "optimal_f1": opt_f1_thr,
                "optimal_f1_metrics": compute_metrics_at_threshold(y_test, y_prob, opt_f1_thr),
                "high_recall_85": high_rec_thr,
                "high_recall_85_metrics": compute_metrics_at_threshold(y_test, y_prob, high_rec_thr),
            },
            "roc_curve": downsample_curve(fpr, tpr, roc_thr, max_points=220),
            "pr_curve": downsample_curve(rec_arr[::-1], prec_arr[::-1], pr_thr_padded[::-1], max_points=220),
            "feature_importance": importances,
            "y_prob_test": [round(float(p), 5) for p in y_prob],
        }
        models_output.append(model_entry)

        m = model_entry["metrics_default"]
        print(
            f"  -> Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
            f"F1={m['f1_score']:.4f}, ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_summary,
        "y_test": [int(v) for v in y_test],
        "models": models_output,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved evaluation results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
