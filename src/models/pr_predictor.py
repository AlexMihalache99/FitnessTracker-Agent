"""
Phase 1 worked example: predict next week's estimated 1RM from training history.

This is intentionally over-commented — the point of Phase 1 is to internalize
*why* each step exists, not just to call sklearn methods. Once this clicks,
gut the comments and reuse the pattern for the plateau classifier (left as a
TODO below) and later models.
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "workout_log.csv"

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
    # exactly the kind of assumption worth questioning as you extend this.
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


if __name__ == "__main__":
    main()

# TODO (Phase 1 continued, for you to build):
# - plateau_classifier.py: classify `plateau_risk_next_period` using
#   LogisticRegression and RandomForestClassifier. Use precision/recall/
#   confusion matrix instead of MAE/R^2 — think about which error type
#   (false plateau alarm vs missed plateau) matters more here, similar to
#   the precision-focused eval harness you built for OptiComm.
# - Try time-respecting splits (shuffle=False, or sklearn's TimeSeriesSplit)
#   and see if performance estimates change. This is a real gotcha with
#   sequential data.
# - Save the trained pipeline with joblib so Phase 2 can load it without
#   retraining every time.
