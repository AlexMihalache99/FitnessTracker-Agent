"""
Generates synthetic strength-training log data.

Why synthetic and not random noise: if the data has no real signal, no model
will ever perform well on it and you won't learn anything about *why* a model
works. So this generator simulates a plausible lifter: strength trends up over
time with progressive overload, occasional plateaus, fatigue accumulates with
volume, and performance dips a bit when fatigue is high. That gives Phase 1
models something real to detect.
"""

import numpy as np
import pandas as pd
from pathlib import Path

DEFAULT_SEED = 42

LIFTS = {
    # lift: (starting_1rm_kg, weekly_progress_kg, plateau_probability)
    "deadlift": (100.0, 0.35, 0.05),
    "bench": (70.0, 0.20, 0.06),
    "squat": (90.0, 0.30, 0.05),
}

SESSIONS_PER_WEEK = 3  # roughly one session per lift per week, rotating
WEEKS = 156  # three years of training

# Why 3 years and not 1: TimeSeriesSplit's earliest folds train on only a
# fraction of the data (expanding window). With only 52 weeks (~150 rows
# total), the very first fold trained on ~26 rows — nowhere near enough for
# a stable classifier, especially with class_weight="balanced" pushing hard
# on a tiny minority class. That produced a degenerate "always predict
# positive" model in early folds, which artificially inflated recall in a
# way that had nothing to do with genuine time-respecting evaluation being
# better. More history gives every fold, including the earliest, a large
# enough training set to actually learn something. See
# notebooks/03_cv_stability_check.py for the investigation that found this.


def simulate_lift_history(lift: str, start_1rm: float, weekly_progress: float,
                           plateau_prob: float, weeks: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one lift's progression over `weeks` weeks, one session/week."""
    rows = []
    true_1rm = start_1rm
    fatigue = 0.0  # accumulated fatigue, 0-1 scale
    in_plateau = False
    plateau_weeks_left = 0

    for week in range(weeks):
        # Plateaus: strength stalls or dips slightly for a few weeks
        if in_plateau:
            plateau_weeks_left -= 1
            progress_this_week = rng.normal(0, 0.15)
            if plateau_weeks_left <= 0:
                in_plateau = False
        else:
            progress_this_week = weekly_progress + rng.normal(0, 0.25)
            if rng.random() < plateau_prob:
                in_plateau = True
                plateau_weeks_left = rng.integers(2, 5)

        true_1rm += progress_this_week
        true_1rm = max(true_1rm, start_1rm * 0.9)  # floor, can't regress forever

        # Fatigue rises with training, decays a bit each week (recovery)
        session_volume = rng.uniform(0.7, 1.3)  # relative volume this session
        fatigue = min(1.0, fatigue * 0.85 + session_volume * 0.15)

        # Actual performance on the day is true 1RM minus a fatigue-driven
        # penalty and some day-to-day noise (sleep, stress, nutrition, etc.)
        fatigue_penalty = fatigue * rng.uniform(2.0, 6.0)
        day_noise = rng.normal(0, 1.5)
        estimated_1rm = true_1rm - fatigue_penalty + day_noise

        # What actually gets logged: sets/reps/weight for a top set
        top_set_weight = round(estimated_1rm * rng.uniform(0.85, 0.92), 1)
        top_set_reps = rng.integers(1, 5)
        rpe = round(np.clip(rng.normal(8.0 + fatigue * 1.5, 0.7), 5, 10), 1)

        rows.append({
            "week": week,
            "lift": lift,
            "top_set_weight_kg": top_set_weight,
            "top_set_reps": int(top_set_reps),
            "rpe": rpe,
            "session_volume_relative": round(session_volume, 2),
            "fatigue_index": round(fatigue, 3),
            "estimated_1rm_kg": round(estimated_1rm, 1),
        })

    return pd.DataFrame(rows)


def generate_workout_log(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed=seed)
    dfs = []
    for lift, (start_1rm, weekly_progress, plateau_prob) in LIFTS.items():
        dfs.append(simulate_lift_history(lift, start_1rm, weekly_progress,
                                          plateau_prob, WEEKS, rng))
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values(["lift", "week"]).reset_index(drop=True)
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features useful for Phase 1 models. Kept separate from generation
    so it's clear what's "raw log" vs "derived for modeling" — a real
    dataset would only give you the raw columns.
    """
    df = df.copy()
    df["rolling_avg_1rm_3wk"] = (
        df.groupby("lift")["estimated_1rm_kg"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    df["rolling_fatigue_3wk"] = (
        df.groupby("lift")["fatigue_index"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    df["1rm_change_from_prev_week"] = (
        df.groupby("lift")["estimated_1rm_kg"].diff().fillna(0)
    )
    # Target for Phase 1 regression: next week's estimated 1RM
    df["next_week_1rm_kg"] = df.groupby("lift")["estimated_1rm_kg"].shift(-1)

    # Target for Phase 1 classification: did a plateau start next week?
    # (defined as < 0.3kg average progress over the following 3 weeks)
    df["future_avg_progress"] = (
        df.groupby("lift")["1rm_change_from_prev_week"]
        .transform(lambda s: s.shift(-1).rolling(3, min_periods=1).mean())
    )
    df["plateau_risk_next_period"] = (df["future_avg_progress"] < 0.3).astype(int)

    return df


def main():
    df = generate_workout_log(seed=DEFAULT_SEED)
    df = add_engineered_features(df)

    out_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "workout_log.csv"
    df.to_csv(out_path, index=False)

    print(f"Generated {len(df)} rows across {df['lift'].nunique()} lifts "
          f"({WEEKS} weeks each) -> {out_path}")
    print(df.groupby("lift")["estimated_1rm_kg"].agg(["first", "last"]))


if __name__ == "__main__":
    main()