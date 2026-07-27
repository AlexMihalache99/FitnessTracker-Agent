"""
Does "time-respecting recall beats shuffled recall" hold across independently
generated datasets, or was it a property of one specific random draw?

Every check so far (02_plateau_diagnostics.py, 03_cv_stability_check.py) used
the *same* underlying dataset (generate_synthetic.py's default seed=42) and
only randomized the CV split. That can't distinguish "TimeSeriesSplit
genuinely evaluates this classifier more favorably" from "this one simulated
lifter's history happens to have an easy-to-predict late-period plateau
cluster, purely by chance of the random walk."

The only way to tell the difference: regenerate the *entire* dataset with
several different seeds — a fresh simulated lifter each time — and see
whether the "time-respecting > shuffled" direction is consistent, or whether
it flips around depending on the random draw.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import recall_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.generate_synthetic import generate_workout_log, add_engineered_features
from src.models.plateau_classifier import build_pipeline, FEATURES, TARGET
from src.models.cv_utils import time_series_cv_with_burn_in

N_DATASET_SEEDS = 15


def evaluate_one_dataset(seed: int):
    df = generate_workout_log(seed=seed)
    df = add_engineered_features(df)
    df = df.dropna(subset=[TARGET])

    X = df[FEATURES]
    y = df[TARGET]

    shuffled_pipeline = build_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    )
    shuffled_scores = cross_validate(
        shuffled_pipeline, X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring=["recall"],
    )
    shuffled_recall = shuffled_scores["test_recall"].mean()

    df_sorted = df.sort_values(["week", "lift"]).reset_index(drop=True)
    X_sorted = df_sorted[FEATURES]
    y_sorted = df_sorted[TARGET]

    def score_fold(pipeline, X_test, y_test):
        preds = pipeline.predict(X_test)
        return {"recall": recall_score(y_test, preds, zero_division=0)}

    def build_forest():
        return build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        )

    time_avg, _, _ = time_series_cv_with_burn_in(
        build_forest, X_sorted, y_sorted, score_fold,
        n_splits=5, min_train_fraction=0.3, verbose=False,
    )
    time_recall = time_avg["recall"]

    return shuffled_recall, time_recall


def main():
    print(f"Regenerating the dataset {N_DATASET_SEEDS} times with different "
          f"seeds (a fresh simulated lifter each time), evaluating both "
          f"split strategies on each one.\n")

    results = []
    for seed in range(N_DATASET_SEEDS):
        shuffled_recall, time_recall = evaluate_one_dataset(seed)
        diff = time_recall - shuffled_recall
        results.append((seed, shuffled_recall, time_recall, diff))
        direction = "time-respecting higher" if diff > 0 else "shuffled higher"
        print(f"  dataset seed={seed:>2d}: shuffled={shuffled_recall:.3f}  "
              f"time-respecting={time_recall:.3f}  diff={diff:+.3f}  ({direction})")

    diffs = np.array([r[3] for r in results])
    n_time_higher = (diffs > 0).sum()

    print(f"\nAcross {N_DATASET_SEEDS} independently generated datasets:")
    print(f"  time-respecting was higher in {n_time_higher}/{N_DATASET_SEEDS} cases")
    print(f"  mean diff (time-respecting - shuffled) = {diffs.mean():+.3f}")
    print(f"  std of diff                            = {diffs.std():.3f}")

    if n_time_higher >= N_DATASET_SEEDS * 0.8:
        print("\n-> Consistently higher across most datasets: this looks like "
              "a real, generalizable property of this classifier/problem, "
              "not a one-dataset fluke.")
    elif n_time_higher <= N_DATASET_SEEDS * 0.2:
        print("\n-> Consistently lower across most datasets: the original "
              "single-dataset result was likely misleading in direction.")
    else:
        print("\n-> Direction is inconsistent across datasets — the original "
              "finding was very likely specific to that one random draw, "
              "not a real property of time-respecting vs. shuffled "
              "evaluation for this problem.")


if __name__ == "__main__":
    main()