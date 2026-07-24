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
  - Synthetic data generator for workouts + nutrition
  - PR prediction (regression) with scikit-learn
  - Plateau/overtraining risk classifier
  - Proper train/test split, cross-validation, metrics (not just `.fit()` once)
- [ ] **Phase 2** — LangChain basics
  - Prompt templates, chains, memory
  - Wrap the Phase 1 models as tools an LLM can call
  - Structured output parsing (e.g. Pydantic models for responses)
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

Generate synthetic training data and train the first model:

```bash
python -m src.data.generate_synthetic
python -m src.models.pr_predictor
```

This produces `data/raw/workout_log.csv` and prints model evaluation metrics
(MAE, R²) for predicting next-session estimated 1RM.

## Notes on approach

Each phase is meant to be worked through, not skipped. The synthetic data
generator and Phase 1 regression model are fully implemented as a worked
example — read through `src/data/generate_synthetic.py` and
`src/models/pr_predictor.py` to see the reasoning behind each choice
(feature selection, train/test split, why MAE over just R², etc.) before
extending them. Phase 2 onward are stubbed with TODOs for you to build out.
