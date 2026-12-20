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
