"""Simple walk-forward evaluation for Nally quant."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from agent.quant.backtest import run_backtest
from agent.quant.strategies import STRATEGY_CATALOG
from agent.workspace import safe_path


def walk_forward(
    df: pd.DataFrame,
    strategy: str,
    *,
    params: dict[str, Any] | None = None,
    train_bars: int = 180,
    test_bars: int = 60,
    step_bars: int = 60,
    cash: float = 100_000,
    commission: float = 0.001,
    name: str = "wf",
) -> dict[str, Any]:
    """
    Rolling windows: train length is unused for param search in v1 (fixed params),
    but we still evaluate sequential OOS segments to approximate path stability.
    """
    n = len(df)
    if n < train_bars + test_bars:
        raise ValueError(
            f"Need at least train+test bars ({train_bars + test_bars}), got {n}"
        )
    windows = []
    start = 0
    while start + train_bars + test_bars <= n:
        test_slice = df.iloc[start + train_bars : start + train_bars + test_bars]
        wname = f"{name}_w{len(windows)}"
        try:
            res = run_backtest(
                test_slice,
                strategy,
                params=params,
                cash=cash,
                commission=commission,
                name=wname,
            )
            m = res.get("metrics") or {}
            windows.append(
                {
                    "window": len(windows),
                    "bars": len(test_slice),
                    "from": str(test_slice.index[0]),
                    "to": str(test_slice.index[-1]),
                    "Return [%]": m.get("Return [%]"),
                    "Sharpe Ratio": m.get("Sharpe Ratio"),
                    "Max. Drawdown [%]": m.get("Max. Drawdown [%]"),
                    "# Trades": m.get("# Trades"),
                }
            )
        except Exception as e:
            windows.append({"window": len(windows), "error": str(e)})
        start += step_bars

    rets = [w.get("Return [%]") for w in windows if isinstance(w.get("Return [%]"), (int, float))]
    sharpes = [w.get("Sharpe Ratio") for w in windows if isinstance(w.get("Sharpe Ratio"), (int, float))]
    summary = {
        "name": name,
        "strategy": strategy,
        "params": params or STRATEGY_CATALOG.get(strategy, {}).get("params", {}),
        "train_bars": train_bars,
        "test_bars": test_bars,
        "step_bars": step_bars,
        "n_windows": len(windows),
        "windows": windows,
        "mean_oos_return_pct": sum(rets) / len(rets) if rets else None,
        "mean_oos_sharpe": sum(sharpes) / len(sharpes) if sharpes else None,
        "positive_windows": sum(1 for r in rets if r > 0),
        "note": (
            "v1 walk-forward evaluates fixed params on sequential OOS segments "
            "(stability check). Full in-window optimisation comes later."
        ),
        "disclaimer": "Research only — not investment advice.",
    }
    rel = f"quant/runs/{name}/walkforward.json"
    path = safe_path(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["files"] = {"walkforward": rel}
    return summary
