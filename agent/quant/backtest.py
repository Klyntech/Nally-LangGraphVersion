"""Run backtests and emit quant-grade summary stats."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from backtesting import Backtest

from agent.quant.strategies import STRATEGY_CATALOG, build_strategy_class
from agent.workspace import safe_path


def run_backtest(
    df: pd.DataFrame,
    strategy: str,
    *,
    params: dict[str, Any] | None = None,
    cash: float = 100_000,
    commission: float = 0.001,
    name: str = "run",
) -> dict[str, Any]:
    if len(df) < 50:
        raise ValueError(f"Need more bars for a meaningful backtest (got {len(df)})")
    cls = build_strategy_class(strategy, params)
    bt = Backtest(df, cls, cash=cash, commission=commission, exclusive_orders=True)
    stats = bt.run()

    # Serialisable summary
    key_metrics = [
        "Start", "End", "Duration", "Exposure Time [%]",
        "Equity Final [$]", "Equity Peak [$]", "Return [%]", "Buy & Hold Return [%]",
        "Return (Ann.) [%]", "Volatility (Ann.) [%]", "Sharpe Ratio", "Sortino Ratio",
        "Max. Drawdown [%]", "Avg. Drawdown [%]", "Max. Drawdown Duration",
        "# Trades", "Win Rate [%]", "Best Trade [%]", "Worst Trade [%]",
        "Avg. Trade [%]", "Profit Factor", "Expectancy [%]",
    ]
    summary = {}
    for k in key_metrics:
        if k in stats:
            v = stats[k]
            if hasattr(v, "isoformat"):
                summary[k] = str(v)
            elif hasattr(v, "item"):
                try:
                    summary[k] = float(v)
                except Exception:
                    summary[k] = str(v)
            else:
                try:
                    summary[k] = float(v) if not isinstance(v, str) else v
                except Exception:
                    summary[k] = str(v)

    rel_dir = f"quant/runs/{name}"
    out = safe_path(rel_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "name": name,
        "strategy": strategy,
        "strategy_label": STRATEGY_CATALOG.get(strategy, {}).get("label", strategy),
        "params": params or STRATEGY_CATALOG.get(strategy, {}).get("params", {}),
        "cash": cash,
        "commission": commission,
        "bars": int(len(df)),
        "metrics": summary,
        "disclaimer": (
            "Research backtest only — not investment advice. "
            "Past simulated performance does not predict future results."
        ),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    # equity curve
    try:
        eq = stats["_equity_curve"]
        if isinstance(eq, pd.DataFrame):
            eq.to_csv(out / "equity_curve.csv")
            result["files"] = {
                "summary": f"{rel_dir}/summary.json",
                "equity_curve": f"{rel_dir}/equity_curve.csv",
            }
        else:
            result["files"] = {"summary": f"{rel_dir}/summary.json"}
    except Exception:
        result["files"] = {"summary": f"{rel_dir}/summary.json"}
    return result
