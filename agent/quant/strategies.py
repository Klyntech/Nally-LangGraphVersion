"""Strategy templates a quant agent can formulate and backtest.

These are research starting points — parameters are explicit so Nally can
tune them. Not financial advice; educational / research tooling.
"""

from __future__ import annotations

from typing import Any

from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd


STRATEGY_CATALOG: dict[str, dict[str, Any]] = {
    "sma_cross": {
        "label": "SMA crossover",
        "description": (
            "Long when fast SMA crosses above slow SMA; flat when it crosses below. "
            "Classic trend-following baseline."
        ),
        "params": {"fast": 10, "slow": 30},
        "asset_hint": "liquid equities / ETFs / majors",
    },
    "ema_cross": {
        "label": "EMA crossover",
        "description": (
            "Same logic as SMA cross but with exponential moving averages — "
            "reacts faster to recent price."
        ),
        "params": {"fast": 12, "slow": 26},
        "asset_hint": "equities, crypto majors",
    },
    "mean_reversion_rsi": {
        "label": "RSI mean reversion",
        "description": (
            "Buy when RSI drops below oversold; exit when RSI recovers above mid. "
            "Works best in range-bound regimes; fails in strong trends."
        ),
        "params": {"period": 14, "oversold": 30, "exit_level": 50},
        "asset_hint": "range-prone names, indices in chop",
    },
    "breakout_donchian": {
        "label": "Donchian breakout",
        "description": (
            "Enter long on close above N-day high; exit on close below N-day low "
            "(or mid-channel). Trend / momentum continuation."
        ),
        "params": {"lookback": 20},
        "asset_hint": "trend days, commodities, indices",
    },
    "momentum_roc": {
        "label": "Rate-of-change momentum",
        "description": (
            "Long when N-day return exceeds threshold; flat when it falls below. "
            "Simple absolute-momentum filter."
        ),
        "params": {"period": 20, "threshold": 0.02},
        "asset_hint": "equity indices, liquid single names",
    },
}


def list_strategies() -> str:
    lines = ["Quant strategy templates:"]
    for k, v in STRATEGY_CATALOG.items():
        p = ", ".join(f"{a}={b}" for a, b in v["params"].items())
        lines.append(f"- {k}: {v['label']} | defaults {{{p}}}")
        lines.append(f"  {v['description']}")
    return "\n".join(lines)


def _sma(s, n: int):
    return pd.Series(s).rolling(n).mean().to_numpy()


def _ema(s, n: int):
    return pd.Series(s).ewm(span=n, adjust=False).mean().to_numpy()


def _rsi(close, period: int = 14):
    s = pd.Series(close)
    delta = s.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = (-delta.clip(upper=0)).rolling(period).mean()
    rs = up / down.replace(0, 1e-12)
    return (100 - (100 / (1 + rs))).to_numpy()


def _roll_max(s, n: int):
    return pd.Series(s).rolling(n).max().to_numpy()


def _roll_min(s, n: int):
    return pd.Series(s).rolling(n).min().to_numpy()


def _pct_change(s, n: int):
    return pd.Series(s).pct_change(n).to_numpy()


def build_strategy_class(name: str, params: dict[str, Any] | None = None) -> type[Strategy]:
    name = (name or "sma_cross").lower().strip()
    if name not in STRATEGY_CATALOG:
        for k in STRATEGY_CATALOG:
            if name in k:
                name = k
                break
        else:
            name = "sma_cross"
    base = dict(STRATEGY_CATALOG[name]["params"])
    if params:
        base.update({k: type(base.get(k, v))(v) if k in base else v for k, v in params.items()})

    if name == "sma_cross":
        fast, slow = int(base["fast"]), int(base["slow"])

        class SmaCross(Strategy):
            def init(self):
                self.fast = self.I(_sma, self.data.Close, fast)
                self.slow = self.I(_sma, self.data.Close, slow)

            def next(self):
                if crossover(self.fast, self.slow):
                    self.position.close()
                    self.buy()
                elif crossover(self.slow, self.fast):
                    self.position.close()

        SmaCross.__name__ = f"SmaCross_{fast}_{slow}"
        return SmaCross

    if name == "ema_cross":
        fast, slow = int(base["fast"]), int(base["slow"])

        class EmaCross(Strategy):
            def init(self):
                self.fast = self.I(_ema, self.data.Close, fast)
                self.slow = self.I(_ema, self.data.Close, slow)

            def next(self):
                if crossover(self.fast, self.slow):
                    self.position.close()
                    self.buy()
                elif crossover(self.slow, self.fast):
                    self.position.close()

        EmaCross.__name__ = f"EmaCross_{fast}_{slow}"
        return EmaCross

    if name == "mean_reversion_rsi":
        period = int(base["period"])
        oversold = float(base["oversold"])
        exit_level = float(base["exit_level"])

        class RsiMR(Strategy):
            def init(self):
                self.rsi = self.I(_rsi, self.data.Close, period)

            def next(self):
                if not self.position and self.rsi[-1] < oversold:
                    self.buy()
                elif self.position and self.rsi[-1] > exit_level:
                    self.position.close()

        RsiMR.__name__ = f"RsiMR_{period}_{int(oversold)}"
        return RsiMR

    if name == "breakout_donchian":
        lookback = int(base["lookback"])

        class Donchian(Strategy):
            def init(self):
                self.hi = self.I(_roll_max, self.data.High, lookback)
                self.lo = self.I(_roll_min, self.data.Low, lookback)

            def next(self):
                if not self.position and self.data.Close[-1] >= self.hi[-2]:
                    self.buy()
                elif self.position and self.data.Close[-1] <= self.lo[-2]:
                    self.position.close()

        Donchian.__name__ = f"Donchian_{lookback}"
        return Donchian

    # momentum_roc
    period = int(base["period"])
    threshold = float(base["threshold"])

    class RocMom(Strategy):
        def init(self):
            self.roc = self.I(_pct_change, self.data.Close, period)

        def next(self):
            if not self.position and self.roc[-1] > threshold:
                self.buy()
            elif self.position and self.roc[-1] < 0:
                self.position.close()

    RocMom.__name__ = f"RocMom_{period}"
    return RocMom
