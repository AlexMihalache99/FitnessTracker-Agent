"""
Two error types for a plateau-risk alert:
  - False positive (false alarm): model says "plateau coming," but you were
    actually about to progress fine. Cost: you back off training/deload
    unnecessarily. Mildly annoying, low cost.
  - False negative (missed plateau): model says "you're fine," but you were
    about to stall. Cost: you keep pushing into a stall, risk overtraining
    or losing motivation, don't catch it until it's already happened.

Missing a real plateau is more costly than a false alarm here, so recall
(catching actual plateaus) matters more than precision (every alert being
right) — the mirror image of a spam filter, where false positives are worse.
This is a judgment call you make explicit, not something the model decides
for you.

Regularization note: the Random Forest here uses max_depth=6 and
min_samples_leaf=5. An earlier, unconstrained version (no depth/leaf limit)
hit 100% training accuracy while scoring ~46% on a held-out test split —
textbook overfitting. That's not surprising in hindsight: this target is
mostly an independent random process by design (see
notebooks/02_plateau_diagnostics.py), so with weak real signal, 200
unconstrained trees will happily memorize training noise instead of
learning anything general. Regularizing knocks the train/test gap down
substantially (0.543 -> ~0.42) while barely moving cross-validated
precision/recall/f1 — i.e. it removes the memorization without giving up
real performance, because that performance was never coming from the
memorized part in the first place.
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, TimeSeriesSplit, cross_validate,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report,
)
from src.models.cv_utils import time_series_cv_with_burn_in

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "workout_log.csv"
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

FEATURES = [
    "lift",
    "week",
    "estimated_1rm_kg",
    "rolling_avg_1rm_3wk",
    "rolling_fatigue_3wk",
    "1rm_change_from_prev_week",
    "fatigue_index",
    "session_volume_relative",
]
TARGET = "plateau_risk_next_period"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python -m src.data.generate_synthetic` first."
        )
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET])
    return df


def build_pipeline(model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[("lift_encoding", OneHotEncoder(), ["lift"])],
        remainder="passthrough",
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(pipeline: Pipeline, X_test, y_test, label: str):
    preds = pipeline.predict(X_test)

    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    print(f"\n{label}")
    print(f"  Precision: {precision:.3f}  (of the plateau alerts raised, "
          f"fraction that were real)")
    print(f"  Recall   : {recall:.3f}  (of the real plateaus, "
          f"fraction the model caught)")
    print(f"  F1       : {f1:.3f}")
    print("  Confusion matrix:")
    print("                predicted no-plateau   predicted plateau")
    print(f"  actual no-plateau      {cm[0][0]:>10d}          {cm[0][1]:>10d}")
    print(f"  actual plateau         {cm[1][0]:>10d}          {cm[1][1]:>10d}")
    print(f"  -> false negatives (missed plateaus): {cm[1][0]} "
          f"<- the number to watch given our recall-first framing")

    print(classification_report(y_test, preds, target_names=["no_plateau", "plateau"],
                                 zero_division=0))
    return recall


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    print(f"Class balance: {y.value_counts(normalize=True).to_dict()}")
    print("(if this is heavily skewed toward one class, accuracy alone would "
          "be misleading — e.g. 90% 'no plateau' means a model that always "
          "predicts 'no plateau' scores 90% accuracy while catching nothing)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # stratify=y keeps the same class balance in train and test — important
    # for imbalanced targets like this one, otherwise a random split could
    # by chance put almost all the plateau cases in one side.

    logreg_pipeline = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    logreg_pipeline.fit(X_train, y_train)
    evaluate(logreg_pipeline, X_test, y_test, "Logistic Regression (baseline, class_weight=balanced)")

    forest_pipeline = build_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", max_depth=6, min_samples_leaf=5)
    )
    forest_pipeline.fit(X_train, y_train)
    forest_recall = evaluate(forest_pipeline, X_test, y_test, "Random Forest (class_weight=balanced)")

    # class_weight="balanced" upweights the minority class during training —
    # a first lever to pull when recall matters more than raw accuracy.
    # A second lever: move the decision threshold. Both models default to a
    # 0.5 probability cutoff; lowering it trades some precision for recall.
    print("\n--- Threshold tuning on Random Forest (lower threshold = more recall) ---")
    probs = forest_pipeline.predict_proba(X_test)[:, 1]
    for threshold in [0.5, 0.35, 0.25]:
        preds_at_threshold = (probs >= threshold).astype(int)
        p = precision_score(y_test, preds_at_threshold, zero_division=0)
        r = recall_score(y_test, preds_at_threshold, zero_division=0)
        print(f"  threshold={threshold:.2f}  precision={p:.3f}  recall={r:.3f}")

    #
    # Three variants, same logic as the regression comparison:
    #   1. Naive StratifiedKFold (no shuffle) — buggy baseline
    #   2. True shuffled StratifiedKFold — fixes the lift coverage gap
    #   3. TimeSeriesSplit, sorted by ["week", "lift"] — respects time order,
    #      keeps every lift represented in every fold. No stratification
    #      support here, since forward-chaining and class-balancing are
    #      somewhat in tension — an accepted trade-off for the honest
    #      time-respecting estimate.
    print("\n--- Three-way CV comparison ---")

    def summarize_cv(pipeline, X_cv, y_cv, cv, label):
        scores = cross_validate(
            pipeline, X_cv, y_cv, cv=cv,
            scoring=["precision", "recall", "f1"],
        )
        p, r, f1 = (scores[f"test_{m}"].mean() for m in ("precision", "recall", "f1"))
        print(f"  {label}: precision={p:.3f}  recall={r:.3f}  f1={f1:.3f}")
        return r

    naive_pipeline = build_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", max_depth=6, min_samples_leaf=5)
    )
    summarize_cv(
        naive_pipeline, X, y, StratifiedKFold(n_splits=5, shuffle=False),
        "1. Naive StratifiedKFold (no shuffle, category-blocked)",
    )

    true_shuffle_pipeline = build_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", max_depth=6, min_samples_leaf=5)
    )
    summarize_cv(
        true_shuffle_pipeline, X, y,
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        "2. True shuffled StratifiedKFold                       ",
    )

    df_sorted = df.sort_values(["week", "lift"]).reset_index(drop=True)
    X_sorted = df_sorted[FEATURES]
    y_sorted = df_sorted[TARGET]

    def score_fold(pipeline, X_test, y_test):
        preds = pipeline.predict(X_test)
        return {
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
        }

    def build_forest():
        return build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", max_depth=6, min_samples_leaf=5)
        )

    print("  3. Time-respecting TimeSeriesSplit (with burn-in guard):")
    time_avg, _, _ = time_series_cv_with_burn_in(
        build_forest, X_sorted, y_sorted, score_fold,
        n_splits=5, min_train_fraction=0.3,
    )
    print(f"     -> precision={time_avg['precision']:.3f}  "
          f"recall={time_avg['recall']:.3f}  f1={time_avg['f1']:.3f}")

    print("\n  Read this the same way as pr_predictor.py, with one added")
    print("  caveat specific to this classifier: a single run of 1/2/3 can")
    print("  make time-respecting look better OR worse than shuffled purely")
    print("  from this dataset's specific random draw, not from a real")
    print("  property of the split strategy. See")
    print("  notebooks/04_multiseed_check.py, which regenerates the entire")
    print("  dataset across many seeds and found no consistent direction —")
    print("  don't over-read a single instance of this comparison for this")
    print("  particular model/target; do trust it for pr_predictor.py, where")
    print("  the category-coverage-gap effect was large and consistent.")

    # Persist the winning pipeline for Phase 2 to load without retraining.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "plateau_classifier.joblib"
    joblib.dump(forest_pipeline, out_path)
    print(f"\nSaved trained pipeline to {out_path}")


if __name__ == "__main__":
    main()