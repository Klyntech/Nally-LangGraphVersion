"""High-level quant pipeline for the agent tool."""

from __future__ import annotations

import json
from typing import Any, Optional

from agent.quant.backtest import run_backtest
from agent.quant.data import fetch_ohlcv
from agent.quant.research import research_summary
from agent.quant.strategies import STRATEGY_CATALOG, list_strategies as _list
from agent.workspace import safe_path


def list_strategies() -> str:
    return _list()


def run_pipeline(
    *,
    action: str,
    symbol: str = "SPY",
    strategy: str = "sma_cross",
    period: str = "2y",
    interval: str = "1d",
    params: Optional[dict[str, Any]] = None,
    cash: float = 100_000,
    commission: float = 0.001,
    name: str = "run",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> str:
    action = (action or "help").lower().strip()

    if action in ("strategies", "list_strategies", "list"):
        return _list()

    if action == "help":
        return (
            "quant actions: data | research | backtest | pipeline | strategies\n"
            "pipeline = fetch data → research → backtest one strategy and write artifacts.\n"
            f"Strategies: {', '.join(STRATEGY_CATALOG)}"
        )

    if action in ("data", "research", "backtest", "pipeline", "formulate"):
        df, data_path = fetch_ohlcv(
            symbol, period=period, interval=interval, start=start, end=end
        )
        if action == "data":
            return (
                f"Fetched {symbol}: {len(df)} bars "
                f"({df.index[0]} → {df.index[-1]})\nSaved: {data_path}"
            )

        research = research_summary(df, symbol)
        if action == "research":
            return "Research summary:\n" + json.dumps(research, indent=2)

        if action == "formulate":
            cat = STRATEGY_CATALOG.get(strategy) or STRATEGY_CATALOG["sma_cross"]
            spec = {
                "hypothesis": cat["description"],
                "strategy": strategy,
                "label": cat["label"],
                "params": params or cat["params"],
                "symbol": symbol,
                "period": period,
                "interval": interval,
                "risk_notes": [
                    "Size positions; this backtester uses full equity by default.",
                    "Commission model is flat; real spreads/slippage differ.",
                    "No walk-forward or regime filter in this run — add later.",
                ],
                "research_snapshot": research,
            }
            rel = f"quant/strategies/{name or strategy}_{symbol}.json"
            path = safe_path(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            return f"Strategy formulated → {rel}\n" + json.dumps(spec, indent=2)

        # backtest or pipeline
        result = run_backtest(
            df,
            strategy,
            params=params,
            cash=cash,
            commission=commission,
            name=name or f"{strategy}_{symbol}",
        )
        result["symbol"] = symbol
        result["data_path"] = data_path
        result["research"] = research
        # rewrite summary with research
        summary_path = result.get("files", {}).get("summary")
        if summary_path:
            safe_path(summary_path).write_text(
                json.dumps(result, indent=2, default=str), encoding="utf-8"
            )
        m = result.get("metrics") or {}
        lines = [
            f"Backtest {result['strategy_label']} on {symbol}",
            f"Bars: {result['bars']} | data: {data_path}",
            f"Return [%]: {m.get('Return [%]')}",
            f"Buy & Hold [%]: {m.get('Buy & Hold Return [%]')}",
            f"Sharpe: {m.get('Sharpe Ratio')} | Max DD [%]: {m.get('Max. Drawdown [%]')}",
            f"Trades: {m.get('# Trades')} | Win rate [%]: {m.get('Win Rate [%]')}",
            f"Artifacts: {result.get('files')}",
            result.get("disclaimer", ""),
        ]
        return "\n".join(lines)

    return f"Unknown quant action: {action}. Try help."
