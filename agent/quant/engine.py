"""High-level quant pipeline for the agent tool."""

from __future__ import annotations

import json
from typing import Any, Optional

from agent.quant.backtest import run_backtest
from agent.quant.rules import grade_metrics, rules_text
from agent.quant.walkforward import walk_forward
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

    if action in ("rules", "checklist"):
        return rules_text()

    if action == "help":
        return (
            "quant actions: data | research | formulate | backtest | pipeline | "
            "walkforward | grade | rules | strategies\n"
            "pipeline = fetch → research → backtest; walkforward = sequential OOS windows; "
            "grade = score last metrics against Nally quant rules.\n"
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

    if action in ("walkforward", "walk_forward", "wf"):
        df, data_path = fetch_ohlcv(
            symbol, period=period, interval=interval, start=start, end=end
        )
        wf = walk_forward(
            df,
            strategy,
            params=params,
            cash=cash,
            commission=commission,
            name=name or f"wf_{strategy}_{symbol}",
        )
        lines = [
            f"Walk-forward ({wf['n_windows']} windows) {strategy} on {symbol}",
            f"data: {data_path}",
            f"mean OOS return %: {wf.get('mean_oos_return_pct')}",
            f"mean OOS Sharpe: {wf.get('mean_oos_sharpe')}",
            f"positive windows: {wf.get('positive_windows')}/{wf['n_windows']}",
            f"Artifacts: {wf.get('files')}",
            wf.get("note", ""),
            wf.get("disclaimer", ""),
        ]
        return "\n".join(str(x) for x in lines)

    if action == "grade":
        # Grade by re-running pipeline metrics or reading a summary path via name
        df, data_path = fetch_ohlcv(
            symbol, period=period, interval=interval, start=start, end=end
        )
        result = run_backtest(
            df,
            strategy,
            params=params,
            cash=cash,
            commission=commission,
            name=name or f"grade_{strategy}_{symbol}",
        )
        n_params = len(params or STRATEGY_CATALOG.get(strategy, {}).get("params", {}))
        g = grade_metrics(result.get("metrics") or {}, bars=result.get("bars") or 0, n_params=n_params)
        payload = {"backtest": result, "grade": g}
        rel = f"quant/runs/{result['name']}/grade.json"
        safe_path(rel).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        lines = [
            f"Grade {g['verdict']} (score {g['score']}/100)",
            f"Strategy {strategy} on {symbol}",
            "Flags: " + ("; ".join(g['flags']) if g['flags'] else "none"),
            "Passes: " + ("; ".join(g['passes']) if g['passes'] else "none"),
            f"Saved: {rel}",
            g["disclaimer"],
        ]
        return "\n".join(lines)

    return f"Unknown quant action: {action}. Try help."
