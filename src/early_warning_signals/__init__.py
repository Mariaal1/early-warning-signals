"""
Early Warning Signals (EWS) for critical transitions.

Core modules:
- simulation: generate trajectories (e.g., CSD vs flickering)
- indicators: rolling indicators (AR(1), variance, skewness, DFA, etc.)
- stats: trend tests, surrogate-based p-values
- plotting: reproduction-style figure builders
"""
from .simulation import simulate_eq8  # noqa: F401
