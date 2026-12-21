"""Market data fetch + cache under workspace/quant/data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from agent.workspace import safe_path


def fetch_ohlcv(
    symbol: str,
    *,
    period: str = "2y",
    interval: str = "1d",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> tuple[pd.DataFrame, str]:
    """
    Download OHLCV via yfinance. Returns (df, cache_rel_path).
    Columns: Open High Low Close Volume (capitalised for backtesting.py).
    """
    import yfinance as yf

    symbol = symbol.strip().upper()
    ticker = yf.Ticker(symbol)
    if start:
        df = ticker.history(start=start, end=end or None, interval=interval, auto_adjust=True)
    else:
        df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No data for {symbol} (period={period}, interval={interval})")
    # Normalise column names
    df = df.rename(columns={c: c.capitalize() for c in df.columns})
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[keep].dropna(how="any")
    if df.empty:
        raise ValueError(f"Empty OHLCV after clean for {symbol}")

    rel = f"quant/data/{symbol}_{interval}_{period if not start else start}.csv"
    path = safe_path(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    meta = {
        "symbol": symbol,
        "interval": interval,
        "period": period,
        "start": start,
        "end": end,
        "rows": int(len(df)),
        "from": str(df.index[0]),
        "to": str(df.index[-1]),
        "path": rel,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df, rel


def load_ohlcv(rel_or_symbol: str) -> pd.DataFrame:
    p = safe_path(rel_or_symbol)
    if p.is_file():
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df
    # try as symbol cache glob
    raise FileNotFoundError(f"No cached OHLCV at {rel_or_symbol}")
