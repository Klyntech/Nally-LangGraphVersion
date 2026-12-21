"""Quant research + backtest engine for Nally.

Restart capability: formulate strategies, fetch market data, research,
and run backtests like a quant workflow — not live execution.
"""

from agent.quant.engine import list_strategies, run_pipeline

__all__ = ["list_strategies", "run_pipeline"]
