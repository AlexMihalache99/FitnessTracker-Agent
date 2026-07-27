"""
Is the shuffled-vs-time-respecting recall gap in plateau_classifier.py a real
effect, or just noise from small per-fold positive counts?

The diagnostic in 02_plateau_diagnostics.py ruled out the two hypotheses that
would explain a *systematic* difference (fatigue drift, fold-size imbalance).
What's left standing is "maybe it's just noise" — so test that directly:
run the shuffled StratifiedKFold comparison many times with different random
splits, and see whether the single time-respecting number falls comfortably
inside that spread (= consistent with noise) or clearly outside it
(= a real, split-strategy-driven difference after all).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import precision_score, recall_score, f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.plateau_classifier import build_pipeline, FEATURES, TARGET, DATA_PATH
from src.models.cv_utils import time_series_cv_with_burn_in

N_TRIALS = 30


def main():
    df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET])
    X = df[FEATURES]
    y = df[TARGET]

    # Repeat the "true shuffled StratifiedKFold" evaluation N_TRIALS times,
    # each with a different random_state, so the split itself varies.
    recalls = []
    for seed in range(N_TRIALS):
        pipeline = build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        )
        scores = cross_validate(
            pipeline, X, y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            scoring=["recall"],
        )
        recalls.append(scores["test_recall"].mean())

    recalls = np.array(recalls)
    print(f"Shuffled StratifiedKFold recall across {N_TRIALS} different random splits:")
    print(f"  mean = {recalls.mean():.3f}")
    print(f"  std  = {recalls.std():.3f}")
    print(f"  min  = {recalls.min():.3f}")
    print(f"  max  = {recalls.max():.3f}")

    # The single, deterministic time-respecting number for comparison — now
    # using the burn-in guard so any degenerate small-training-set fold is
    # excluded rather than skewing the average (see cv_utils.py).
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

    print("\nTime-respecting TimeSeriesSplit, with burn-in guard:")
    time_avg, kept_scores, dropped = time_series_cv_with_burn_in(
        build_forest, X_sorted, y_sorted, score_fold,
        n_splits=5, min_train_fraction=0.3,
    )
    time_recall = time_avg["recall"]
    print(f"-> average recall over kept folds: {time_recall:.3f}")

    z = (time_recall - recalls.mean()) / recalls.std() if recalls.std() > 0 else float("nan")
    percentile = (recalls < time_recall).mean() * 100

    print(f"\nTime-respecting recall is {z:+.2f} standard deviations from the "
          f"shuffled mean.")
    print(f"It's higher than {percentile:.0f}% of the {N_TRIALS} shuffled trials.")
    if abs(z) < 1.0:
        print("-> Within ~1 std of the shuffled distribution: consistent with "
              "noise. Not strong evidence of a real, systematic effect.")
    else:
        print(f"-> {abs(z):.1f} std out — but note this only reshuffles CV "
              "folds on ONE fixed dataset (same generate_synthetic.py seed). "
              "It can rule out per-split sampling noise, but it CANNOT rule "
              "out this specific dataset instance just happening to be easy "
              "or hard to predict in its later weeks. See "
              "notebooks/04_multiseed_check.py, which regenerates the whole "
              "dataset across many seeds — the only way to actually test "
              "that. Turns out that's exactly what was going on here: this "
              "large a z-score, and the effect still didn't replicate across "
              "independently generated datasets.")


if __name__ == "__main__":
    main()