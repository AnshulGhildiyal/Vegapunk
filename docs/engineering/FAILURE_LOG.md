# Engineering Failure Log

Permanent register of defects reproduced in Vegapunk and their resolutions.
Resolved entries remain in this log; do not silently remove them. Add future
defects as new entries and update existing entries when their status changes.

## Status legend

- **OPEN** — defect is unresolved.
- **FIX IMPLEMENTED** — a code change is present, but independent review and
  verification are not implied.
- **VERIFIED** — the fix has passed independent code review and verification.
- **REOPENED** — a previously resolved defect has been reproduced again.

## VP-001 — Incorrect short-entry cash accounting

- **Component:** S6 PaperTrader
- **Severity:** Critical
- **Description:** Short-sale proceeds were treated as a cash outflow.
- **Expected behaviour:** Credit short-sale proceeds to cash, less transaction
  costs.
- **Actual behaviour:** Deduct short-sale proceeds from cash.
- **Root cause:** Short entry used the long-position cash-debit convention.
- **Reproduction test:** `test_short_entry_credits_sale_proceeds_and_preserves_equity`
- **Resolution summary:** Short entry now credits proceeds and deducts entry
  costs; short positions are represented as liabilities in portfolio equity.
- **Status:** FIX IMPLEMENTED
- **Verification:** Awaiting independent code review. This entry is not marked
  VERIFIED.

## VP-002 — Incorrect short-exit realized P&L

- **Component:** S6 PaperTrader
- **Severity:** Critical
- **Description:** Realized short P&L omitted entry transaction costs.
- **Expected behaviour:** Include both entry and exit costs in realized short
  P&L.
- **Actual behaviour:** Entry costs were omitted from realized P&L.
- **Root cause:** Exit calculation used sale proceeds and buyback value but
  did not carry entry costs into the realized trade result.
- **Reproduction test:** `test_short_exit_deducts_buyback_and_realizes_net_pnl`
- **Resolution summary:** Entry costs are retained with the position and
  included with exit costs in realized P&L; buyback cash flow is deducted.
- **Status:** FIX IMPLEMENTED
- **Verification:** Awaiting independent code review. This entry is not marked
  VERIFIED.

## VP-003 — Trailing stop does not activate correctly

- **Component:** S6 PaperTrader
- **Severity:** High
- **Description:** A profitable position could not exit through the configured
  trailing stop.
- **Expected behaviour:** Activate after the configured profit threshold and
  exit after the configured retracement.
- **Actual behaviour:** The original trailing-stop condition could never be
  satisfied.
- **Root cause:** The condition required profit to be at least the activation
  threshold and at most that threshold minus the retracement at the same time.
- **Reproduction test:**
  `test_profitable_long_trailing_stop_activates_then_retraces`
- **Resolution summary:** Track the favorable price after activation and exit
  when profit retraces by the configured amount; persist the tracking state.
- **Status:** FIX IMPLEMENTED
- **Verification:** Awaiting independent code review. This entry is not marked
  VERIFIED.

## VP-004 — Incorrect daily drawdown denominator

- **Component:** S6 PaperTrader
- **Severity:** Critical
- **Description:** Daily drawdown was measured against initial capital rather
  than the prior day's portfolio value.
- **Expected behaviour:** Calculate daily return relative to the previous
  portfolio value.
- **Actual behaviour:** Divide daily P&L by initial capital.
- **Root cause:** Circuit-breaker logic used `initial_capital` as the daily
  return denominator.
- **Reproduction test:**
  `test_daily_drawdown_is_relative_to_previous_portfolio_value`
- **Resolution summary:** Calculate daily return as current portfolio value
  divided by the previous portfolio value, minus one; invalid prior values
  fail closed.
- **Status:** FIX IMPLEMENTED
- **Verification:** Awaiting independent code review. This entry is not marked
  VERIFIED.

---

VP-005 to VP-011 were found in a review on 30 December 2026. They are recorded only: the
code is frozen at `paper-test-v1` until the 30-session paper test ends. Fix them on a
separate branch.

## VP-005 — Saved prices are not re-adjusted after a split or bonus issue

- **Component:** S1 price download
- **Severity:** High
- **Description:** Prices are adjusted when they are downloaded, but a saved day is never
  downloaded again. After a later split or bonus, old and new files use different scales.
- **Expected behaviour:** All saved prices for a stock use one adjustment scale.
- **Actual behaviour:** TECHM falls from ₹1,628.00 on 31 August 2026 to ₹812.30 on
  1 September, although its 1:1 bonus took effect on 30 November. BOSCHLTD falls from
  ₹50,000.00 to ₹2,427.50 on the same day.
- **Root cause:** `historical_downloader.py` and `bhavcopy_downloader.py` skip every date
  that already has a file.
- **Reproduction test:** None yet. Look for one-day falls larger than 30% in
  `data/raw/bhavcopy`.
- **Resolution summary:** None yet.
- **Status:** OPEN

## VP-006 — STT is undercharged

- **Component:** S6 transaction costs
- **Severity:** Medium
- **Description:** Securities transaction tax on delivery trades is 0.1% on both the buy
  and the sell side. The model charges it on the sell side of long trades only.
- **Expected behaviour:** A long trade pays STT twice. A short trade pays the STT of the
  instrument that is actually used for it.
- **Actual behaviour:** A long trade pays STT once. A short trade pays none.
- **Root cause:** `compute_costs` charges STT only when `is_entry` is false, and
  `PaperTrader` passes `is_entry=True` for both sides of a short trade.
- **Reproduction test:** None yet. `compute_costs("SHORT", 100, 100, is_entry=True).stt`
  returns 0.
- **Resolution summary:** None yet. For long trades of about ₹22,000 the error is roughly
  cancelled by the ₹20 brokerage per order, which a zero-brokerage delivery account does
  not pay. For larger trades the total cost is too low.
- **Status:** OPEN

## VP-007 — Short trades are held overnight in the cash market

- **Component:** S6 PaperTrader
- **Severity:** High
- **Description:** S6 sells stocks short in the cash market and holds them for up to
  10 days. A retail trader in India cannot do this without borrowing the shares.
- **Expected behaviour:** Shorts are switched off, or modelled as stock futures with their
  own lot sizes, margin, and costs.
- **Actual behaviour:** Shorts are opened like long trades, in any quantity.
- **Root cause:** The design treats a short trade as the mirror image of a long trade.
- **Reproduction test:** None yet.
- **Resolution summary:** None yet. The first paper portfolio had 5 short trades out of 176.
- **Status:** OPEN

## VP-008 — The embargo is shorter than the prediction target

- **Component:** S4 walk-forward validation
- **Severity:** Medium
- **Description:** The target looks 5 trading sessions ahead, but the gap between training
  and validation is 5 calendar days.
- **Expected behaviour:** No training target uses prices from the validation period.
- **Actual behaviour:** In 10 of 13 splits, the last training targets use prices from the
  first 1 to 3 validation sessions.
- **Root cause:** `generate_splits` adds `embargo_days` as calendar days.
- **Reproduction test:** None yet.
- **Resolution summary:** None yet. Use a gap of at least 5 sessions; 10 is safer.
- **Status:** OPEN

## VP-009 — Validation data is used to train and choose the models

- **Component:** S4 training
- **Severity:** High
- **Description:** Early stopping watches the validation fold whose accuracy is then
  reported. The deployed model is the split with the highest accuracy, not the latest one.
- **Expected behaviour:** Early stopping uses the end of the training period, and the
  deployed model is the most recent one that beats a simple baseline.
- **Actual behaviour:** Reported accuracy is too high, and a split from a rising market is
  preferred because guessing "up" scores well in it. The RANGING and CRISIS models stopped
  after a single tree.
- **Root cause:** `train_xgb_regime` passes the validation fold as `eval_set`, and
  `save_best_models` takes the maximum accuracy.
- **Reproduction test:** None yet. `evaluation/check_deployed_model.py` prints the number
  of trees in each model.
- **Resolution summary:** None yet.
- **Status:** OPEN

## VP-010 — The backtest does not test the live system

- **Component:** `scripts/backtest.py`
- **Severity:** High
- **Description:** The backtest charges no costs and uses different rules from S6.
- **Expected behaviour:** The backtest runs S6's own entry, exit, sizing, and cost code.
- **Actual behaviour:** It has a 6% profit target, no trailing stop, no short trades, and a
  fixed 4% position size. S6 has none of these rules.
- **Root cause:** The trading rules are written separately in the backtest.
- **Reproduction test:** None yet.
- **Resolution summary:** None yet.
- **Status:** OPEN

## VP-011 — Trades are filled at a price that is no longer available

- **Component:** S6 PaperTrader
- **Severity:** High
- **Description:** The pipeline runs after the market closes and fills orders at that same
  day's closing price.
- **Expected behaviour:** Orders are filled at a price from the next session.
- **Actual behaviour:** Entries and exits use the close that produced the signal.
- **Root cause:** `_run_s6` passes the closing prices of the current universe as execution
  prices.
- **Reproduction test:** None yet.
- **Resolution summary:** None yet.
- **Status:** OPEN
