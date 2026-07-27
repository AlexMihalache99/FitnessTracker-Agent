"""
Diagnostic: does plateau prevalence and fatigue trend upward over time?

This tests the hypothesis raised while investigating why TimeSeriesSplit
scored *higher* recall than a true shuffle on plateau_classifier.py — the
opposite direction from pr_predictor.py's leakage story. The hypothesis:
fatigue accumulates gradually over the simulated training history, so later
weeks may have systematically more (and more clearly fatigue-driven)
plateaus, making them an easier target for TimeSeriesSplit's always-later
test folds.

If true: plateau rate and mean fatigue_index should both rise across week
quartiles. If mostly flat: the hypothesis is wrong and the recall difference
comes from something else (fold size differences are also a candidate —
TimeSeriesSplit folds aren't equal-sized, worth ruling out too).

Spoiler, confirmed by later investigation (see notebooks/04_multiseed_check.py):
this hypothesis turned out to be wrong, and so did the fold-size one. The
real answer was dataset-instance randomness, not anything systematic. Kept
here as-is because a rejected hypothesis, cleanly tested, is still a useful
part of the record.
"""

import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "workout_log.csv"


def main():
    df = pd.read_csv(DATA_PATH).dropna(subset=["plateau_risk_next_period"])

    # Split weeks into quartiles (Q1 = earliest weeks, Q4 = latest)
    df["week_quartile"] = pd.qcut(df["week"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

    print("Plateau rate and fatigue by week quartile (all lifts combined):")
    summary = df.groupby("week_quartile", observed=True).agg(
        plateau_rate=("plateau_risk_next_period", "mean"),
        mean_fatigue=("fatigue_index", "mean"),
        n_rows=("plateau_risk_next_period", "size"),
    )
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nSame breakdown, per lift:")
    per_lift = df.groupby(["lift", "week_quartile"], observed=True).agg(
        plateau_rate=("plateau_risk_next_period", "mean"),
        mean_fatigue=("fatigue_index", "mean"),
        n_rows=("plateau_risk_next_period", "size"),
    )
    print(per_lift.to_string(float_format=lambda x: f"{x:.3f}"))

    # Quick correlation check: does fatigue_index correlate with plateau risk
    # at all, regardless of week? If weakly correlated, fatigue isn't really
    # driving plateaus in this synthetic data and the hypothesis is dead on
    # arrival.
    corr = df["fatigue_index"].corr(df["plateau_risk_next_period"])
    print(f"\nCorrelation(fatigue_index, plateau_risk_next_period) = {corr:.3f}")

    # Also check fold-size imbalance as an alternative explanation:
    # TimeSeriesSplit(n_splits=5) on ~150 rows sorted by week produces
    # unequal train/test sizes per fold (expanding window), unlike
    # StratifiedKFold's roughly-equal folds. A smaller/easier test fold
    # could inflate average recall independent of any real distribution
    # shift.
    from sklearn.model_selection import TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=5)
    print("\nTimeSeriesSplit fold sizes (train_size, test_size):")
    df_sorted = df.sort_values(["week", "lift"]).reset_index(drop=True)
    for i, (train_idx, test_idx) in enumerate(tscv.split(df_sorted)):
        test_plateau_rate = df_sorted.iloc[test_idx]["plateau_risk_next_period"].mean()
        print(f"  fold {i}: train={len(train_idx)}  test={len(test_idx)}  "
              f"test_plateau_rate={test_plateau_rate:.3f}")


if __name__ == "__main__":
    main()