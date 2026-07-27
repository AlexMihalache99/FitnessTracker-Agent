# Fitness ML Agent

A personal, ongoing learning project: an ML-powered agent that reasons over
workout and nutrition data. Built to learn classic ML fundamentals *and*
the LangChain / LangGraph ecosystem that shows up in AI engineering job specs.

The domain is deliberately personal (deadlift/bench/squat PRs, macro logs)
so the data is meaningful to you and you can eventually swap in real
exports from your own workout tracker / Eat & Track.

## Roadmap

- [x] **Phase 0** — Project scaffold (this)
- [x] **Phase 1** — Classic ML fundamentals
  - [x] Synthetic data generator for workouts + nutrition
  - [x] PR prediction (regression) with scikit-learn
  - [x] Plateau/overtraining risk classifier
  - [x] Proper train/test split, cross-validation, metrics (not just `.fit()` once)
  - [x] Shuffled vs time-respecting split comparison (`TimeSeriesSplit`)
  - [x] Trained pipelines persisted with `joblib` for Phase 2 to load
- [ ] **Phase 2** — LangChain basics
  - [x] Wrap the Phase 1 models as tools an LLM can call
  - [x] Basic conversational memory (manual message history)
  - [ ] Structured output parsing (e.g. Pydantic models for responses)
  - [ ] Prompt template refinement / few-shot examples
- [ ] **Phase 3** — RAG
  - Small knowledge base (training science / nutrition notes)
  - Vector store (Chroma or FAISS) + retrieval
  - Ground agent answers in retrieved sources instead of hallucinating
- [ ] **Phase 4** — LangGraph
  - Rebuild a plan → call tool → verify → retry loop in LangGraph
  - Compare against the hand-rolled agent loop from the OptiComm take-home
- [ ] **Phase 5** — Productionize
  - FastAPI serving layer
  - Eval harness (precision/recall on agent decisions, like the OptiComm project)
  - Minimal UI

## Project structure

```
fitness-ml-agent/
├── data/
│   ├── raw/              # synthetic or exported source data
│   └── processed/        # cleaned/feature-engineered data
├── src/
│   ├── data/              # data generation & loading
│   ├── models/             # scikit-learn model code
│   └── agents/              # LangChain/LangGraph agent code (Phase 2+)
├── notebooks/              # exploration scripts
├── tests/
└── requirements.txt
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Phase 1 — run it

Generate synthetic training data and train both Phase 1 models:

```bash
python -m src.data.generate_synthetic
python -m src.models.pr_predictor        # regression: next-week estimated 1RM
python -m src.models.plateau_classifier  # classification: plateau risk
```

`pr_predictor.py` prints MAE/R², a shuffled-vs-time-respecting split
comparison (`TimeSeriesSplit`), and saves the trained pipeline to
`data/processed/pr_predictor.joblib`.

`plateau_classifier.py` prints precision/recall/confusion matrix (not
MAE/R² — this is a classification problem), reasons explicitly about which
error type matters more for a plateau alert, and demonstrates threshold
tuning as a lever for trading precision against recall. Saves to
`data/processed/plateau_classifier.joblib`.

Both trained pipelines are ready for Phase 2's LangChain agent to load
directly with `joblib.load(...)` — no retraining needed.

## Phase 2 — run it

```bash
cp .env.example .env   # then add your real ANTHROPIC_API_KEY
python -m src.agents.chat_agent
```

Starts an interactive chat loop. The agent has two tools, each backed by a
real trained model — `predict_next_1rm` and `predict_plateau_risk` — and is
instructed to call them rather than guess. Try: *"When will I hit a 150kg
deadlift?"* or *"Am I at risk of plateauing on bench?"*

Built on LangChain 1.x's `create_agent` (a tool-calling loop, implemented
on top of LangGraph internally). Conversation history is kept manually as a
list of messages and passed in full on every turn — no checkpointer yet,
so history resets when you restart the script.

## Notes on approach

Each phase is meant to be worked through, not skipped. The synthetic data
generator and Phase 1 regression model are fully implemented as a worked
example — read through `src/data/generate_synthetic.py` and
`src/models/pr_predictor.py` to see the reasoning behind each choice
(feature selection, train/test split, why MAE over just R², etc.) before
extending them. `src/agents/chat_agent.py` (Phase 2) is also fully
implemented, with comments on the design choices (why tools take just a
`lift` name instead of raw feature values, how conversation state is
threaded through `create_agent` without a checkpointer). Phase 3 onward are
still open..
