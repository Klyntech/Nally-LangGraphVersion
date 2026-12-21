"""Quick research stats on an OHLCV series."""

from __future__ import annotations

import numpy as np
import pandas as pd


def research_summary(df: pd.DataFrame, symbol: str = "") -> dict:
    close = df["Close"].astype(float)
    rets = close.pct_change().dropna()
    ann = 252 if len(rets) > 60 else max(1, len(rets))
    # crude annualisation factor from median bar spacing
    if hasattr(close.index, "to_series"):
        try:
            delta = close.index.to_series().diff().median()
            days = getattr(delta, "days", None) or 1
            if days >= 1:
                ann = 252
            else:
                ann = 252 * 6.5  # intraday rough
        except Exception:
            pass
    vol = float(rets.std() * np.sqrt(ann)) if len(rets) else 0.0
    total = float(close.iloc[-1] / close.iloc[0] - 1) if len(close) > 1 else 0.0
    # max drawdown
    peak = close.cummax()
    dd = (close / peak - 1)
    max_dd = float(dd.min()) if len(dd) else 0.0
    return {
        "symbol": symbol,
        "bars": int(len(df)),
        "from": str(df.index[0]),
        "to": str(df.index[-1]),
        "last_close": float(close.iloc[-1]),
        "total_return": round(total, 4),
        "ann_vol_est": round(vol, 4),
        "max_drawdown": round(max_dd, 4),
        "mean_daily_return": round(float(rets.mean()), 6) if len(rets) else 0.0,
        "skew": round(float(rets.skew()), 4) if len(rets) > 3 else None,
    }
