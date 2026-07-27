"""
Phase 1 worked example: predict next week's estimated 1RM from training history.
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from src.models.cv_utils import time_series_cv_with_burn_in

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "workout_log.csv"
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

FEATURES = [
    "lift",                      # categorical — needs encoding, see below
    "week",
    "estimated_1rm_kg",
    "rolling_avg_1rm_3wk",
    "rolling_fatigue_3wk",
    "1rm_change_from_prev_week",
    "fatigue_index",
    "session_volume_relative",
]
TARGET = "next_week_1rm_kg"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python -m src.data.generate_synthetic` first."
        )
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET])
    return df


def build_pipeline(model) -> Pipeline:
    """
    A Pipeline bundles preprocessing + model into one object. This matters
    for two reasons:
      1. It prevents data leakage — the encoder is fit only on training data,
         not the full dataset, and reused (not refit) on test data.
      2. It makes the model trivial to call later (Phase 2: an agent can
         just call pipeline.predict(df) without knowing about preprocessing).

    "lift" is a categorical column (deadlift/bench/squat) — models need
    numbers, not strings, so it's one-hot encoded. Everything else is
    already numeric and passed through unchanged.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("lift_encoding", OneHotEncoder(), ["lift"]),
        ],
        remainder="passthrough",
    )
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def evaluate(pipeline: Pipeline, X_test, y_test, label: str):
    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n{label}")
    print(f"  MAE : {mae:.2f} kg  (avg. how far off predictions are, in kg — "
          f"easy to reason about)")
    print(f"  R^2 : {r2:.3f}      (fraction of variance explained; "
          f"1.0 = perfect, 0.0 = no better than predicting the mean)")


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    # train_test_split with shuffle=False would respect time order, which
    # matters for time-series data (you shouldn't "predict the past" using
    # future info). Here we shuffle for simplicity since each row already
    # encodes recent history via the rolling/lag features — but this is
    # exactly the kind of assumption worth questioning, which is exactly
    # what the shuffled-vs-time-respecting comparison below does.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Two models on purpose: a simple linear baseline and a more flexible
    # random forest. Always start with a dumb baseline — if the fancy model
    # doesn't beat it by much, that tells you something about the problem.
    linear_pipeline = build_pipeline(LinearRegression())
    linear_pipeline.fit(X_train, y_train)
    evaluate(linear_pipeline, X_test, y_test, "Linear Regression (baseline)")

    forest_pipeline = build_pipeline(
        RandomForestRegressor(n_estimators=200, random_state=42)
    )
    forest_pipeline.fit(X_train, y_train)
    evaluate(forest_pipeline, X_test, y_test, "Random Forest")

    # Cross-validation: a single train/test split can be lucky or unlucky.
    # 5-fold CV trains/evaluates 5 times on different splits and averages
    # the result — a more reliable estimate of real-world performance.
    cv_scores = cross_val_score(
        forest_pipeline, X, y, cv=5, scoring="neg_mean_absolute_error"
    )
    print(f"\nRandom Forest 5-fold CV MAE: {-cv_scores.mean():.2f} kg "
          f"(+/- {cv_scores.std():.2f})")

    # Feature importance: which inputs actually drove the predictions.
    # Useful both for debugging and for the "explain your model" part of
    # interviews.
    model = forest_pipeline.named_steps["model"]
    encoded_names = (
        forest_pipeline.named_steps["preprocess"]
        .named_transformers_["lift_encoding"]
        .get_feature_names_out(["lift"])
        .tolist()
    )
    passthrough_names = [f for f in FEATURES if f != "lift"]
    all_names = encoded_names + passthrough_names
    importances = sorted(
        zip(all_names, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nTop feature importances (Random Forest):")
    for name, importance in importances[:5]:
        print(f"  {name:30s} {importance:.3f}")

    # --- Three-way CV comparison: naive KFold vs true shuffle vs time-respecting ---
    # Three variants below isolate what's actually happening:
    #   1. Naive KFold (no shuffle) on category-sorted data — the buggy
    #      baseline. Suffers from the per-category coverage gap described
    #      above.
    #   2. True shuffled KFold — a real random shuffle across all rows,
    #      which breaks up those category-range gaps but does let each fold
    #      "peek" at rows adjacent in time to its own test rows.
    #   3. TimeSeriesSplit, correctly sorted by ["week", "lift"] — respects
    #      time order and keeps every category represented in every fold.
    print("\n--- Three-way CV comparison ---")

    naive_pipeline = build_pipeline(
        RandomForestRegressor(n_estimators=200, random_state=42)
    )
    naive_scores = cross_val_score(
        naive_pipeline, X, y, cv=KFold(n_splits=5, shuffle=False),
        scoring="neg_mean_absolute_error",
    )
    print(f"  1. Naive KFold (no shuffle, category-blocked): "
          f"{-naive_scores.mean():.2f} kg (+/- {naive_scores.std():.2f})")

    true_shuffle_pipeline = build_pipeline(
        RandomForestRegressor(n_estimators=200, random_state=42)
    )
    true_shuffle_scores = cross_val_score(
        true_shuffle_pipeline, X, y,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="neg_mean_absolute_error",
    )
    print(f"  2. True shuffled KFold                       : "
          f"{-true_shuffle_scores.mean():.2f} kg (+/- {true_shuffle_scores.std():.2f})")

    df_sorted = df.sort_values(["week", "lift"]).reset_index(drop=True)
    X_sorted = df_sorted[FEATURES]
    y_sorted = df_sorted[TARGET]

    def score_fold(pipeline, X_test, y_test):
        preds = pipeline.predict(X_test)
        return {
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds),
        }

    def build_forest():
        return build_pipeline(RandomForestRegressor(n_estimators=200, random_state=42))

    # Same burn-in reasoning as plateau_classifier.py: TimeSeriesSplit's
    # earliest folds train on a small slice of the expanding window, which
    # can make per-fold metrics unreliable, especially on a smaller dataset."
    print("  3. Time-respecting TimeSeriesSplit (with burn-in guard):")
    time_avg, _, _ = time_series_cv_with_burn_in(
        build_forest, X_sorted, y_sorted, score_fold,
        n_splits=5, min_train_fraction=0.3,
    )
    print(f"     -> MAE={time_avg['MAE']:.2f} kg  R2={time_avg['R2']:.3f}")

    print("\n  Read this by comparing 1 vs 2, then 2 vs 3:")
    print("  1 vs 2: if true shuffling scores much better than naive KFold, "
          "the category-range coverage gap was the dominant problem, not "
          "time leakage.")
    print("  2 vs 3: if true shuffling still scores worse than the "
          "time-respecting split, some genuine future-peeking benefit "
          "remains on top of the coverage-gap issue.")

    # --- Persist the pipeline for Phase 2 --------------------------------
    # Phase 2's LangChain agent needs to call a trained model without
    # retraining on every request. Save the pipeline trained on the
    # train/test split above (X_train/y_train) — joblib serializes both the
    # preprocessing step and the fitted model together, so loading it later
    # is one line: `joblib.load(path)`.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "pr_predictor.joblib"
    joblib.dump(forest_pipeline, out_path)
    print(f"\nSaved trained pipeline to {out_path}")


if __name__ == "__main__":
    main()