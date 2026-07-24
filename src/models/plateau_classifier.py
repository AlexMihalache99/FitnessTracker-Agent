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
"""

import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report,
)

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
        RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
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

    # Persist the winning pipeline for Phase 2 to load without retraining.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODEL_DIR / "plateau_classifier.joblib"
    joblib.dump(forest_pipeline, out_path)
    print(f"\nSaved trained pipeline to {out_path}")


if __name__ == "__main__":
    main()