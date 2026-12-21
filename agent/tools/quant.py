"""quant tool — market data, strategy formulation, research, backtests."""

from __future__ import annotations

import json
from typing import Literal, Optional

from langchain_core.tools import tool

from agent.quant.engine import list_strategies, run_pipeline


@tool
def quant(
    action: Literal[
        "help",
        "strategies",
        "rules",
        "data",
        "research",
        "formulate",
        "backtest",
        "pipeline",
        "walkforward",
        "grade",
    ] = "help",
    symbol: str = "SPY",
    strategy: str = "sma_cross",
    period: str = "2y",
    interval: str = "1d",
    params_json: str = "",
    cash: float = 100_000,
    commission: float = 0.001,
    name: str = "run",
    start: str = "",
    end: str = "",
) -> str:
    """
    Quant research toolkit: fetch market data, formulate strategies,
    summarise regimes, and run backtests (research only — not live trading).

    Actions:
    - strategies: list built-in strategy templates
    - data: download OHLCV for symbol into workspace/quant/data
    - research: returns, vol, max drawdown snapshot
    - formulate: write a strategy hypothesis JSON (params + notes)
    - backtest / pipeline: fetch data + run named strategy + write metrics

    Strategies: sma_cross, ema_cross, mean_reversion_rsi, breakout_donchian, momentum_roc

    Args:
        action: help|strategies|rules|data|research|formulate|backtest|pipeline|walkforward|grade
        symbol: ticker e.g. SPY, AAPL, BTC-USD
        strategy: template id
        period: yfinance period (1y, 2y, 5y, max) if start empty
        interval: 1d, 1h, etc.
        params_json: optional JSON object overriding defaults e.g. {"fast":5,"slow":20}
        cash: starting capital
        commission: fraction per trade (0.001 = 0.1%)
        name: run folder name under workspace/quant/runs
        start/end: optional YYYY-MM-DD
    """
    params = None
    if params_json and params_json.strip():
        try:
            params = json.loads(params_json)
            if not isinstance(params, dict):
                return "params_json must be a JSON object"
        except json.JSONDecodeError as e:
            return f"Invalid params_json: {e}"
    try:
        return run_pipeline(
            action=action,
            symbol=symbol,
            strategy=strategy,
            period=period,
            interval=interval,
            params=params,
            cash=cash,
            commission=commission,
            name=name,
            start=start or None,
            end=end or None,
        )
    except Exception as e:
        return f"quant error: {type(e).__name__}: {e}"
