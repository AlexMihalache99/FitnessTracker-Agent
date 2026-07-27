# Phase 2+ — agents

`chat_agent.py` (Phase 2) is built: a LangChain agent, using LangChain 1.x's
`create_agent`, that answers questions about your training by calling two
tools backed by the real trained Phase 1 models — not by guessing numbers.

```bash
cp ../../.env.example ../../.env   # then add your ANTHROPIC_API_KEY
python -m src.agents.chat_agent    # run from the project root
```

- `predict_next_1rm(lift)` — wraps `pr_predictor.joblib`
- `predict_plateau_risk(lift)` — wraps `plateau_classifier.joblib`

Both tools take just a `lift` name and pull the most recent real logged
week for that lift internally, rather than asking the LLM to supply the
engineered features (rolling averages, fatigue, etc.) itself — the model
should never be trusted to fabricate plausible-looking numbers when the
real ones are sitting in `data/raw/workout_log.csv`.

Conversation history is currently just a Python list passed to `invoke()`
each turn — no persistence across restarts. RAG (Phase 3) and a hand-rolled
LangGraph rebuild of this same tool-calling loop (Phase 4, for direct
comparison with `create_agent` and with the hand-rolled agent loop from the
OptiComm take-home) are still open.