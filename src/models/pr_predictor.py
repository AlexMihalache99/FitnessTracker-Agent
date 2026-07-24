"""
Phase 1 worked example: predict next week's estimated 1RM from training history.
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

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
    # The last week per lift has no "next week" to predict — drop those rows.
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

    # Each lift's rows are already sorted by week (see generate_synthetic.py),
    # and TimeSeriesSplit walks forward through time *within* that order —
    # training only on earlier weeks, testing only on later ones. Fit fresh,
    # unfitted pipelines for this so nothing leaks in from the shuffled run
    # above.
    print("\n--- Shuffled split vs time-respecting split ---")

    shuffled_pipeline = build_pipeline(
        RandomForestRegressor(n_estimators=200, random_state=42)
    )
    shuffled_scores = cross_val_score(
        shuffled_pipeline, X, y, cv=5, scoring="neg_mean_absolute_error"
    )
    print(f"  Shuffled 5-fold CV MAE       : {-shuffled_scores.mean():.2f} kg "
          f"(+/- {shuffled_scores.std():.2f})")

    # TimeSeriesSplit needs data sorted by time — but sorting by ["lift",
    # "week"] (lift first) is a trap: it groups all of one lift's 52 weeks
    # together, then the next lift's 52 weeks, and so on. TimeSeriesSplit
    # then walks forward through *index position*, not real calendar time,
    # so an early fold trains only on "bench" rows and a later fold trains
    # on "bench"+"deadlift" but tests on "squat" rows only — a category the
    # one-hot encoder never saw during fit. That throws a hard error, not a
    # silent wrong answer, which is arguably the better failure mode: it
    # forces you to notice the sort was wrong instead of quietly training
    # a broken model. Sorting by ["week", "lift"] instead keeps every fold's
    # training and test windows containing all three lifts, so the encoder
    # always sees every category, and time order is still respected across
    # each lift's own progression.
    df_sorted = df.sort_values(["week", "lift"]).reset_index(drop=True)
    X_sorted = df_sorted[FEATURES]
    y_sorted = df_sorted[TARGET]

    time_pipeline = build_pipeline(
        RandomForestRegressor(n_estimators=200, random_state=42)
    )
    tscv = TimeSeriesSplit(n_splits=5)
    time_scores = cross_val_score(
        time_pipeline, X_sorted, y_sorted, cv=tscv, scoring="neg_mean_absolute_error"
    )
    print(f"  Time-respecting 5-fold CV MAE: {-time_scores.mean():.2f} kg "
          f"(+/- {time_scores.std():.2f})")
    print("  If the time-respecting MAE is noticeably worse, the shuffled "
          "score was optimistic — the model was quietly benefiting from "
          "seeing rows adjacent in time to the ones it was tested on, even "
          "though no single row directly leaks its own target.")

    # --- Persist the pipeline for Phase 2 --------------------------------
    # Phase 2's LangChain agent needs to call a trained model without
    # retraining on every request. Save the pipeline trained on the full
    # shuffled split above (X_train/y_train) — joblib serializes both the
    # preprocessing step and the fitted model together, so loading it later
    # is one line: `joblib.load(path)`.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "pr_predictor.joblib"
    joblib.dump(forest_pipeline, out_path)
    print(f"\nSaved trained pipeline to {out_path}")


if __name__ == "__main__":
    main()