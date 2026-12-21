NALLY QUANT RULES (research operating system)

R01  Hypothesis before code
     Write a falsifiable economic claim before optimising parameters. State who pays for the edge and in which regime it should fail.
     Why: Without a mechanism, every drawdown becomes an unanswerable question.

R02  No look-ahead
     Signals formed on bar t may only execute on bar t+1 (or later). Never trade the same bar's close using that bar's close as input.
     Why: Same-bar fills invent information that did not exist at decision time.

R03  Parameter budget
     Free parameters should stay small relative to independent trades (rule of thumb: parameters ≤ trades/10). Prefer 1–3 free knobs.
     Why: Too many knobs fit noise; out-of-sample collapse is the usual result.

R04  Out-of-sample is mandatory
     Never report only in-sample optimised results. Hold out a final test window or run walk-forward. Touch the holdout once.
     Why: Peeking turns 'out-of-sample' into another training set.

R05  Costs are not optional
     Model commission and a conservative slippage assumption. Strategies that only work at zero cost are not strategies.
     Why: Retail and institutional fills both leak; zero-cost backtests lie upward.

R06  Metrics that matter
     Judge by Sharpe, max drawdown, Calmar/profit factor, and trade count — not win rate or total return alone.
     Why: High win rate with fat left-tail losses still ruins accounts.

R07  Suspicious Sharpe
     Treat Sharpe > 3.0 on daily data as a red flag until proven otherwise (bias, overfit, or tiny sample).
     Why: Real liquid strategies rarely sustain extreme Sharpes without hidden risk.

R08  Survivorship awareness
     Single-name equity universes that only include today's survivors inflate returns. Prefer broad indices/ETFs or point-in-time universes.
     Why: Dead names are part of the true opportunity set.

R09  Kill criteria written first
     Before deployment (even paper), define max DD, tracking error vs backtest, and time-to-kill. Do not invent stops during the crisis.
     Why: Rules written under stress are usually wrong.

R10  Research only until proven
     Nally quant tools are for research and education. They do not place live orders. Past simulated performance does not predict future results.
     Why: Legal and epistemic honesty.

WORKFLOW STAGES
  [0] Hypothesis — exit: Falsifiable claim + failure regime written
  [1] Data — exit: OHLCV loaded; gaps/regimes noted
  [2] Baseline — exit: Simple rules backtested with costs
  [3] Validate — exit: OOS or walk-forward recorded
  [4] Robustness — exit: Param ± sensitivity; regime split
  [5] Decision — exit: Keep / reject / paper with kill rules

METRIC GATES (soft)
  min_trades: 10
  max_sharpe_suspicious: 3.0
  min_sharpe_interesting: 0.5
  max_drawdown_soft: -25.0
  min_profit_factor: 1.2
  min_bars: 100