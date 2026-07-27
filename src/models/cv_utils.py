"""
Shared CV utility: TimeSeriesSplit with a minimum-training-size "burn-in".

The investigation in notebooks/03_cv_stability_check.py found that plain
TimeSeriesSplit's earliest folds — trained on a small slice of an
expanding window — can produce degenerate models (e.g. a classifier that
just predicts the majority class most of the time because it hasn't seen
enough data to learn a real boundary). Averaging those unreliable folds in
with the reliable ones skews the reported metric in a way that has nothing
to do with genuine time-respecting evaluation.

This is a standard, real-world concept: exclude a "burn-in" period from
time-series backtests until there's enough history for the model to be
trustworthy, and say explicitly how much was excluded and why — rather than
quietly averaging over folds of wildly different reliability.
"""

from sklearn.model_selection import TimeSeriesSplit


def time_series_cv_with_burn_in(
    build_pipeline_fn,
    X_sorted,
    y_sorted,
    score_fold_fn,
    n_splits: int = 5,
    min_train_fraction: float = 0.3,
    verbose: bool = True,
):
    """
    Run TimeSeriesSplit, dropping any fold whose training set is smaller
    than `min_train_fraction` of the full dataset.

    Args:
        build_pipeline_fn: zero-arg callable returning a fresh, unfitted
            sklearn Pipeline (so each fold trains its own independent model).
        X_sorted, y_sorted: features/target, already sorted by time.
        score_fold_fn: callable(fitted_pipeline, X_test, y_test) -> dict of
            metric_name -> float for that fold. Lets the caller decide
            whether it wants MAE/R^2 (regression) or precision/recall/f1
            (classification).
        n_splits: number of TimeSeriesSplit folds to generate before filtering.
        min_train_fraction: folds with train_size < this fraction of the
            total dataset are dropped as unreliable "burn-in" folds.
        verbose: print a line per fold (kept or dropped, and why).

    Returns:
        (avg_scores, kept_fold_scores, dropped_folds) where avg_scores is a
        dict of metric_name -> mean over kept folds, kept_fold_scores is the
        per-fold list of score dicts, and dropped_folds is a list of
        (fold_index, train_size) for folds that were excluded.
    """
    n_total = len(X_sorted)
    min_train_size = int(min_train_fraction * n_total)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    kept_scores = []
    dropped_folds = []

    for i, (train_idx, test_idx) in enumerate(tscv.split(X_sorted)):
        train_size = len(train_idx)

        if train_size < min_train_size:
            dropped_folds.append((i, train_size))
            if verbose:
                print(f"  fold {i}: train_size={train_size:>4d}  DROPPED "
                      f"(below min_train_size={min_train_size}, "
                      f"{min_train_fraction:.0%} of {n_total} total rows)")
            continue

        pipeline = build_pipeline_fn()
        X_train, y_train = X_sorted.iloc[train_idx], y_sorted.iloc[train_idx]
        X_test, y_test = X_sorted.iloc[test_idx], y_sorted.iloc[test_idx]
        pipeline.fit(X_train, y_train)

        fold_scores = score_fold_fn(pipeline, X_test, y_test)
        kept_scores.append(fold_scores)

        if verbose:
            score_str = "  ".join(f"{k}={v:.3f}" for k, v in fold_scores.items())
            print(f"  fold {i}: train_size={train_size:>4d}  kept    {score_str}")

    if not kept_scores:
        raise ValueError(
            "All folds were dropped — min_train_fraction is too high for "
            "this n_splits/dataset size. Lower min_train_fraction, reduce "
            "n_splits, or grow the dataset."
        )

    avg_scores = {
        key: sum(fold[key] for fold in kept_scores) / len(kept_scores)
        for key in kept_scores[0]
    }

    if verbose and dropped_folds:
        print(f"  -> {len(dropped_folds)} of {n_splits} folds dropped as "
              f"burn-in; average computed over the remaining "
              f"{len(kept_scores)}.")

    return avg_scores, kept_scores, dropped_folds