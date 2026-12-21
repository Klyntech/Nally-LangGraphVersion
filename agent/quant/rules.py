"""Nally Quant Rules — research-backed operating constraints.

Encoded from standard quant practice (bias control, hypothesis-first
workflow, metric gates). Not investment advice. Machine-checkable where possible.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Hard rules (always on)
# ---------------------------------------------------------------------------

HARD_RULES: list[dict[str, str]] = [
    {
        "id": "R01",
        "title": "Hypothesis before code",
        "rule": (
            "Write a falsifiable economic claim before optimising parameters. "
            "State who pays for the edge and in which regime it should fail."
        ),
        "why": "Without a mechanism, every drawdown becomes an unanswerable question.",
    },
    {
        "id": "R02",
        "title": "No look-ahead",
        "rule": (
            "Signals formed on bar t may only execute on bar t+1 (or later). "
            "Never trade the same bar's close using that bar's close as input."
        ),
        "why": "Same-bar fills invent information that did not exist at decision time.",
    },
    {
        "id": "R03",
        "title": "Parameter budget",
        "rule": (
            "Free parameters should stay small relative to independent trades "
            "(rule of thumb: parameters ≤ trades/10). Prefer 1–3 free knobs."
        ),
        "why": "Too many knobs fit noise; out-of-sample collapse is the usual result.",
    },
    {
        "id": "R04",
        "title": "Out-of-sample is mandatory",
        "rule": (
            "Never report only in-sample optimised results. Hold out a final "
            "test window or run walk-forward. Touch the holdout once."
        ),
        "why": "Peeking turns 'out-of-sample' into another training set.",
    },
    {
        "id": "R05",
        "title": "Costs are not optional",
        "rule": (
            "Model commission and a conservative slippage assumption. "
            "Strategies that only work at zero cost are not strategies."
        ),
        "why": "Retail and institutional fills both leak; zero-cost backtests lie upward.",
    },
    {
        "id": "R06",
        "title": "Metrics that matter",
        "rule": (
            "Judge by Sharpe, max drawdown, Calmar/profit factor, and trade count — "
            "not win rate or total return alone."
        ),
        "why": "High win rate with fat left-tail losses still ruins accounts.",
    },
    {
        "id": "R07",
        "title": "Suspicious Sharpe",
        "rule": (
            "Treat Sharpe > 3.0 on daily data as a red flag until proven otherwise "
            "(bias, overfit, or tiny sample)."
        ),
        "why": "Real liquid strategies rarely sustain extreme Sharpes without hidden risk.",
    },
    {
        "id": "R08",
        "title": "Survivorship awareness",
        "rule": (
            "Single-name equity universes that only include today's survivors "
            "inflate returns. Prefer broad indices/ETFs or point-in-time universes."
        ),
        "why": "Dead names are part of the true opportunity set.",
    },
    {
        "id": "R09",
        "title": "Kill criteria written first",
        "rule": (
            "Before deployment (even paper), define max DD, tracking error vs backtest, "
            "and time-to-kill. Do not invent stops during the crisis."
        ),
        "why": "Rules written under stress are usually wrong."
    },
    {
        "id": "R10",
        "title": "Research only until proven",
        "rule": (
            "Nally quant tools are for research and education. They do not place live orders. "
            "Past simulated performance does not predict future results."
        ),
        "why": "Legal and epistemic honesty.",
    },
]

# Soft gates applied when grading a backtest summary
METRIC_GATES: dict[str, Any] = {
    "min_trades": 10,
    "max_sharpe_suspicious": 3.0,
    "min_sharpe_interesting": 0.5,
    "max_drawdown_soft": -25.0,  # percent
    "min_profit_factor": 1.2,
    "min_bars": 100,
}

WORKFLOW_STAGES: list[dict[str, str]] = [
    {"stage": "0", "name": "Hypothesis", "exit": "Falsifiable claim + failure regime written"},
    {"stage": "1", "name": "Data", "exit": "OHLCV loaded; gaps/regimes noted"},
    {"stage": "2", "name": "Baseline", "exit": "Simple rules backtested with costs"},
    {"stage": "3", "name": "Validate", "exit": "OOS or walk-forward recorded"},
    {"stage": "4", "name": "Robustness", "exit": "Param ± sensitivity; regime split"},
    {"stage": "5", "name": "Decision", "exit": "Keep / reject / paper with kill rules"},
]


def rules_text() -> str:
    lines = ["NALLY QUANT RULES (research operating system)", ""]
    for r in HARD_RULES:
        lines.append(f"{r['id']}  {r['title']}")
        lines.append(f"     {r['rule']}")
        lines.append(f"     Why: {r['why']}")
        lines.append("")
    lines.append("WORKFLOW STAGES")
    for s in WORKFLOW_STAGES:
        lines.append(f"  [{s['stage']}] {s['name']} — exit: {s['exit']}")
    lines.append("")
    lines.append("METRIC GATES (soft)")
    for k, v in METRIC_GATES.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def grade_metrics(metrics: dict[str, Any], *, bars: int = 0, n_params: int = 2) -> dict[str, Any]:
    """Rule-based grade of a backtest summary dict."""
    flags: list[str] = []
    passes: list[str] = []
    score = 100

    def _f(key: str, default=None):
        v = metrics.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    trades = _f("# Trades") or _f("trades") or 0
    sharpe = _f("Sharpe Ratio") or _f("Sharpe")
    mdd = _f("Max. Drawdown [%]") or _f("max_drawdown")
    pf = _f("Profit Factor")
    ret = _f("Return [%]")

    if bars and bars < METRIC_GATES["min_bars"]:
        flags.append(f"Short sample ({bars} bars < {METRIC_GATES['min_bars']})")
        score -= 15
    else:
        passes.append("Sample length OK or unknown")

    if trades < METRIC_GATES["min_trades"]:
        flags.append(f"Too few trades ({trades} < {METRIC_GATES['min_trades']}) — high variance")
        score -= 20
    else:
        passes.append(f"Trade count {trades:g}")

    if sharpe is not None:
        if sharpe > METRIC_GATES["max_sharpe_suspicious"]:
            flags.append(f"Suspicious Sharpe {sharpe:.2f} > {METRIC_GATES['max_sharpe_suspicious']}")
            score -= 25
        elif sharpe < METRIC_GATES["min_sharpe_interesting"]:
            flags.append(f"Weak Sharpe {sharpe:.2f}")
            score -= 10
        else:
            passes.append(f"Sharpe {sharpe:.2f} in plausible band")

    if mdd is not None and mdd < METRIC_GATES["max_drawdown_soft"]:
        flags.append(f"Deep drawdown {mdd:.1f}% (soft limit {METRIC_GATES['max_drawdown_soft']}%)")
        score -= 15
    elif mdd is not None:
        passes.append(f"Max DD {mdd:.1f}% within soft limit")

    if pf is not None and pf < METRIC_GATES["min_profit_factor"]:
        flags.append(f"Profit factor {pf:.2f} < {METRIC_GATES['min_profit_factor']}")
        score -= 10
    elif pf is not None:
        passes.append(f"Profit factor {pf:.2f}")

    if n_params > 0 and trades > 0 and n_params > trades / 10:
        flags.append(f"Parameter budget stretched ({n_params} params vs {trades:g} trades)")
        score -= 15

    if ret is not None and ret > 0 and (sharpe is None or sharpe < 0.3):
        flags.append("Positive return with poor risk-adjustment — inspect path dependence")
        score -= 5

    score = max(0, min(100, score))
    verdict = (
        "REJECT" if score < 40 else
        "WEAK / needs OOS" if score < 60 else
        "INTERESTING — require walk-forward" if score < 80 else
        "PASSES soft gates — still not live advice"
    )
    return {
        "score": score,
        "verdict": verdict,
        "flags": flags,
        "passes": passes,
        "gates": METRIC_GATES,
        "disclaimer": HARD_RULES[-1]["rule"],
    }
