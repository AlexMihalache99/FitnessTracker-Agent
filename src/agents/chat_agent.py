"""

Uses LangChain 1.x's create_agent (langchain.agents.create_agent), which is
built on LangGraph internally — a tool-calling loop: the LLM decides which
tool(s) to call, the tools run, results go back to the LLM, repeat until it
has enough to answer.

Setup:
    1. pip install -r requirements.txt
    2. Copy .env.example to .env and add your ANTHROPIC_API_KEY
    3. python -m src.agents.chat_agent
"""

import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "workout_log.csv"
MODEL_DIR = PROJECT_ROOT / "data" / "processed"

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

Lift = Literal["deadlift", "bench", "squat"]


def _load_resources():
    """
    Load once at import time rather than per-tool-call — these are the
    exact same artifacts Phase 1 saved with joblib.dump(), so no retraining
    happens here, just loading.
    """
    for path in (DATA_PATH, MODEL_DIR / "pr_predictor.joblib", MODEL_DIR / "plateau_classifier.joblib"):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run Phase 1 first:\n"
                f"  python -m src.data.generate_synthetic\n"
                f"  python -m src.models.pr_predictor\n"
                f"  python -m src.models.plateau_classifier"
            )
    workout_log = pd.read_csv(DATA_PATH)
    pr_predictor = joblib.load(MODEL_DIR / "pr_predictor.joblib")
    plateau_classifier = joblib.load(MODEL_DIR / "plateau_classifier.joblib")
    return workout_log, pr_predictor, plateau_classifier


_workout_log, _pr_predictor, _plateau_classifier = _load_resources()


def _latest_row(lift: str) -> pd.DataFrame:
    """
    The models expect the same engineered features they were trained on
    (rolling averages, fatigue, etc.) — not just a lift name. Rather than
    asking the person to supply those, pull the most recent real logged
    week for that lift and feed the model its actual current state. This
    is also why the tool takes just `lift`, not a pile of numeric params:
    the grounding data already exists, so ask for it instead of trusting
    the LLM to fill in plausible-looking numbers.
    """
    rows = _workout_log[_workout_log["lift"] == lift].sort_values("week")
    if rows.empty:
        raise ValueError(f"No logged data found for lift '{lift}'.")
    return rows.iloc[[-1]][FEATURES]


@tool
def predict_next_1rm(lift: Lift) -> str:
    """Predict next week's estimated 1RM (in kg) for a lift, using the
    trained regression model and the most recent logged training data for
    that lift. Use this for questions about future strength, PR timelines,
    or "when will I hit X kg" — never estimate these numbers yourself.
    """
    row = _latest_row(lift)
    predicted = _pr_predictor.predict(row)[0]
    current = row["estimated_1rm_kg"].iloc[0]
    return (
        f"Current estimated 1RM for {lift}: {current:.1f} kg. "
        f"Model prediction for next week: {predicted:.1f} kg "
        f"(change: {predicted - current:+.1f} kg)."
    )


@tool
def predict_plateau_risk(lift: Lift) -> str:
    """Predict plateau risk for a lift over the next few weeks, using the
    trained classifier and the most recent logged training data for that
    lift. Use this for questions about stalling, plateaus, whether progress
    is slowing, or whether to change a program — never estimate this
    yourself.
    """
    row = _latest_row(lift)
    proba = _plateau_classifier.predict_proba(row)[0][1]
    label = "at meaningful risk of plateauing" if proba >= 0.5 else "not at high plateau risk right now"
    return (
        f"Plateau risk model for {lift}: {proba:.0%} estimated probability "
        f"of a plateau starting in the next few weeks. Assessment: {label}."
    )


SYSTEM_PROMPT = (
    "You are a knowledgeable, encouraging strength-training coach assistant "
    "for one lifter's personal training log (deadlift, bench, squat). "
    "You have two tools, each backed by a real trained ML model: "
    "predict_next_1rm and predict_plateau_risk. "
    "Always call the relevant tool before answering any question about "
    "future strength, PR timelines, or plateau risk — never guess or "
    "estimate those numbers yourself, even approximately. "
    "If a question doesn't need a tool (e.g. general training advice, "
    "encouragement, or explaining a concept), answer directly. "
    "Keep answers concise and practical."
)


def build_agent():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. Copy .env.example to .env in the "
            "project root and add your key, or export it in your shell."
        )
    model = ChatAnthropic(model="claude-sonnet-5")
    return create_agent(
        model=model,
        tools=[predict_next_1rm, predict_plateau_risk],
        system_prompt=SYSTEM_PROMPT,
    )


def chat():
    agent = build_agent()
    print("Fitness ML Agent — ask about your deadlift, bench, or squat "
          "(type 'quit' to exit)\n")

    # LangGraph's agent state uses a "messages" list under the hood
    # (see AgentState). Without a checkpointer, nothing persists between
    # invoke() calls automatically — so the conversation history is kept
    # here explicitly and the full list is passed in every turn. The
    # result's "messages" already includes everything (previous turns +
    # new tool calls + new reply), so it's reassigned wholesale each time
    # rather than appended to.
    messages = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        messages.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": messages})
        messages = result["messages"]

        print(f"Agent: {messages[-1].content}\n")


if __name__ == "__main__":
    chat()