# Agentic AutoML

Full plan: PROJECT_PLAN.md. Read section 4 and the current phase before working.
Work on one phase only. Do not start the next phase without being asked.

## Commands
- Install: uv sync
- Test: uv run pytest -q
- Lint: uv run ruff check . && uv run ruff format --check .

## Never
- Use the test set before the winner is chosen
- Fit anything outside the CV pipeline
- Run LLM-written code, or use eval or exec
- Call a real LLM in tests
- Require Ollama for setup or tests (it is optional)
- Read or print .env, or commit secrets
- Weaken or delete a test to make it pass
- Add a paid service

## Style
- Python 3.12, type hints, small functions
- Simple code that a student can explain
- Every bug fix gets a test

## Current phase
Phase 10
