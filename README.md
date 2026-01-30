# early-warning-signals

Python package + scripts to simulate critical transitions and compute classic *early warning signals* (e.g., AR(1), variance, skewness, DFA), including reproduction-style figure builders.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick run

```bash
python scripts/quick_demo.py
```

Figures will be saved into `outputs/figures/`.

## Repo structure

- `src/early_warning_signals/` — importable library code
- `scripts/` — runnable entry points (reproduce / demo)
- `notebooks/` — exploratory notebooks only
- `outputs/` — generated figures/data (ignored by git)
