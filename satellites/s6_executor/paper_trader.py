from operator import pos
from unittest import signals

import pandas as pd
import numpy as np
import json
import math
from pathlib import Path
from datetime import date, datetime
from loguru import logger
import yaml

from satellites.s6_executor.transaction_costs import compute_costs
from satellites.s6_executor.position_sizer import compute_position_size
from vegapunk.trading_calendar import latest_session, sessions_back

with open("config/config.yaml") as f:
    CONFIG = yaml.safe_load(f)

S6_CFG   = CONFIG["s6"]
CB_CFG   = S6_CFG["circuit_breakers"]
TRADE_DIR = Path(CONFIG["paths"]["data_trades"])
NO_ENTRY_LEVELS = ("LEVEL2", "LEVEL3", "HALTED")


class PaperTrader:
    """
    Simulates paper trading with full cost model and risk management.
    State persists across days via JSON.
    """

    STATE_FILE = Path("data/trades/portfolio_state.json")

    def __init__(self, initial_capital: float = None):
        self.initial_capital = (
            initial_capital or
            CONFIG["project"]["paper_trading_capital"]
        )
        self.state = self._load_state()

    # State Persistence 
    def _default_state(self) -> dict:
        return {
            "cash":            self.initial_capital,
            "initial_capital": self.initial_capital,
            "positions":       {},   # symbol → {shares, entry_price, entry_date, direction}
            "trade_log":       [],
            "daily_log":       [],
            "peak_value":      self.initial_capital,
            "circuit_breaker": "CLEAR",
        }

    def _load_state(self) -> dict:
        TRADE_DIR.mkdir(parents=True, exist_ok=True)
        if self.STATE_FILE.exists():
            with open(self.STATE_FILE) as f:
                state = json.load(f)

            for symbol, position in state.get("positions", {}).items():
                if (
                    position.get("direction") != "SHORT"
                    or "entry_cost" in position
                ):
                    continue

                entry_cost = next(
                    (
                        trade.get("costs", 0.0)
                        for trade in reversed(state.get("trade_log", []))
                        if trade.get("symbol") == symbol
                        and trade.get("date") == position.get("entry_date")
                        and trade.get("direction") == "SHORT"
                        and "exit_price" not in trade
                    ),
                    0.0,
                )
                position["entry_cost"] = entry_cost
                state["cash"] += (
                    2 * position["shares"] * position["entry_price"]
                )
                logger.warning(
                    f"[S6] Migrated legacy SHORT accounting for {symbol}"
                )

            logger.info(
                f"[S6] Portfolio loaded: "
                f"cash=₹{state['cash']:,.0f}, "
                f"positions={len(state['positions'])}"
            )
            return state
        logger.info("[S6] New portfolio initialized")
        return self._default_state()

    def _save_state(self):
        with open(self.STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2, default=str)

    # Portfolio Valuation
    def portfolio_value(self, current_prices: dict) -> float:
        """Return equity after marking longs as assets and shorts as liabilities."""
        position_value = sum(
            (1 if pos.get("direction", "LONG") == "LONG" else -1)
            * pos["shares"]
            * current_prices.get(sym, pos["entry_price"])
            for sym, pos in self.state["positions"].items()
        )
        return self.state["cash"] + position_value

    def gross_exposure(self, current_prices: dict) -> float:
        """Return the marked absolute value of all open positions."""
        return sum(
            abs(
                pos["shares"]
                * current_prices.get(symbol, pos["entry_price"])
            )
            for symbol, pos in self.state["positions"].items()
        )

    def daily_pnl(self, current_prices: dict) -> float:
        total_value = self.portfolio_value(current_prices)
        yesterday   = self.state["daily_log"][-1]["portfolio_value"] if self.state["daily_log"] else self.initial_capital
        return total_value - yesterday

    # Circuit Breakers 
    def _recent_high(self, run_date: str) -> float:
        """Best closing value over the last few trading sessions before run_date."""
        session = latest_session(run_date)
        start = sessions_back(session, CB_CFG["weekly_window_sessions"])
        # Weekend and repeat runs share a session, so the last row for each wins.
        closes = {}
        for row in self.state["daily_log"]:
            value = row.get("portfolio_value")
            if row.get("date") and isinstance(value, (int, float)) and math.isfinite(value):
                closes[latest_session(row["date"])] = value
        earlier = {day: v for day, v in closes.items() if day < session}
        window = [v for day, v in earlier.items() if day >= start]
        if not earlier or min(earlier) > start:
            window.append(self.initial_capital)  # portfolio is younger than the window
        return max(window) if window else earlier[max(earlier)]

    def check_circuit_breakers(self, current_prices: dict, run_date: str) -> str:
        """
        Checks all circuit breaker levels.
        Returns: 'CLEAR', 'LEVEL1', 'LEVEL2', 'LEVEL3' or 'HALTED'
        """
        total_value = self.portfolio_value(current_prices)
        previous_value = (
            self.state["daily_log"][-1].get("portfolio_value")
            if self.state["daily_log"]
            else self.initial_capital
        )

        # Update peak
        if total_value > self.state["peak_value"]:
            self.state["peak_value"] = total_value

        # All-time stop: once set, only scripts/reset_alltime_stop.py clears it.
        alltime_dd = 1 - total_value / self.state["peak_value"]
        if (
            not self.state.get("alltime_stop")
            and total_value
            <= self.state["peak_value"] * (1 - CB_CFG["alltime_drawdown_stop_pct"])
        ):
            self.state["alltime_stop"] = {
                "date": run_date,
                "value": round(total_value, 2),
                "peak": round(self.state["peak_value"], 2),
            }
        if self.state.get("alltime_stop"):
            logger.warning(
                f"[S6] ⛔ ALL-TIME STOP — {alltime_dd:.1%} below peak; "
                "no new trades until it is reset by hand"
            )
            return "HALTED"

        recent_high = self._recent_high(run_date)
        weekly_dd = 1 - total_value / recent_high
        if total_value <= recent_high * (1 - CB_CFG["level3_weekly_drawdown_pct"]):
            logger.warning(f"[S6] ⛔ CIRCUIT BREAKER LEVEL 3 — {weekly_dd:.1%} below 5-session high")
            return "LEVEL3"

        if (
            not isinstance(previous_value, (int, float))
            or not math.isfinite(previous_value)
            or previous_value <= 0
            or not math.isfinite(total_value)
        ):
            logger.error(
                "[S6] Invalid portfolio value for daily drawdown; "
                "blocking new entries with LEVEL2"
            )
            return "LEVEL2"

        daily_return = (total_value / previous_value) - 1
        if daily_return <= -CB_CFG["level2_daily_drawdown_pct"]:
            logger.warning(f"[S6] 🔴 CIRCUIT BREAKER LEVEL 2 — daily DD {daily_return:.1%}")
            return "LEVEL2"
        elif daily_return <= -CB_CFG["level1_daily_drawdown_pct"]:
            logger.warning(f"[S6] 🟡 CIRCUIT BREAKER LEVEL 1 — daily DD {daily_return:.1%}")
            return "LEVEL1"
        return "CLEAR"

    # Exit Logic 

    def check_exits(self, current_prices: dict, run_date: str) -> list:
        """
        Checks all open positions for exit conditions.
        Returns list of exit trade records.
        """
        exits = []
        to_close = []

        for symbol, pos in self.state["positions"].items():
            price = current_prices.get(symbol)
            if price is None:
                continue

            entry_price = pos["entry_price"]
            entry_date  = pos["entry_date"]
            shares      = pos["shares"]

            pnl_pct = (price - entry_price) / entry_price
            if pos["direction"] == "SHORT":
                pnl_pct = -pnl_pct
                
            # Days held
            days_held = (
                pd.Timestamp(run_date) - pd.Timestamp(entry_date)
            ).days

            exit_reason = None

            # Stop loss
            if pnl_pct <= -S6_CFG["stop_loss_pct"]:
                exit_reason = "stop_loss"

            # Max holding period
            elif days_held >= S6_CFG["max_hold_days"]:
                exit_reason = "max_hold_period"

            # Trailing stop
            else:
                trailing_active = pos.get("trailing_stop_active", False)
                favorable_price = pos.get("trailing_stop_favorable_price")

                if not trailing_active:
                    if pnl_pct >= S6_CFG["trailing_stop_trigger_pct"]:
                        pos["trailing_stop_active"] = True
                        pos["trailing_stop_favorable_price"] = price
                elif (
                    not isinstance(favorable_price, (int, float))
                    or not math.isfinite(favorable_price)
                    or favorable_price <= 0
                ):
                    # Legacy positions have no trailing-stop metadata. Start
                    # tracking from this observation rather than exiting now.
                    pos["trailing_stop_favorable_price"] = price
                else:
                    if pos["direction"] == "SHORT":
                        favorable_price = min(favorable_price, price)
                        favorable_profit_pct = (
                            (entry_price - favorable_price) / entry_price
                        )
                    else:
                        favorable_price = max(favorable_price, price)
                        favorable_profit_pct = (
                            (favorable_price - entry_price) / entry_price
                        )
                    pos["trailing_stop_favorable_price"] = favorable_price

                    if (
                        favorable_profit_pct >= S6_CFG["trailing_stop_trigger_pct"]
                        and pnl_pct
                        <= favorable_profit_pct
                        - S6_CFG["trailing_stop_retrace_pct"]
                    ):
                        exit_reason = "trailing_stop"

            if exit_reason:
                entry_cost = pos.get("entry_cost")
                if entry_cost is None:
                    entry_cost = next(
                        (
                            trade.get("costs", 0.0)
                            for trade in reversed(self.state["trade_log"])
                            if trade.get("symbol") == symbol
                            and trade.get("date") == entry_date
                            and trade.get("direction") == pos["direction"]
                            and "exit_price" not in trade
                        ),
                        0.0,
                    )

                if pos["direction"] == "LONG":
                    exit_exec = compute_costs("SHORT", shares, price, is_entry=False)
                    cash_change = shares * price - exit_exec.total_cost
                    pnl = (
                        shares * (price - entry_price)
                        - entry_cost
                        - exit_exec.total_cost
                    )
                else:  # SHORT
                    exit_exec = compute_costs("LONG", shares, price, is_entry=True)
                    cash_change = -(shares * price + exit_exec.total_cost)
                    pnl = (
                        shares * (entry_price - price)
                        - entry_cost
                        - exit_exec.total_cost
                    )

                trade_record = {
                    "date":         run_date,
                    "symbol":       symbol,
                    "direction":    pos["direction"],
                    "entry_price":  entry_price,
                    "exit_price":   price,
                    "shares":       shares,
                    "pnl":          round(pnl, 2),
                    "pnl_pct":      round(pnl_pct * 100, 3),
                    "exit_reason":  exit_reason,
                    "days_held":    days_held,
                    "costs":        round(entry_cost + exit_exec.total_cost, 2),
                }

                self.state["cash"] += cash_change
                self.state["trade_log"].append(trade_record)
                to_close.append(symbol)
                exits.append(trade_record)

                if exit_reason == "stop_loss":
                    cooldown = self.state.get("cooldown_symbols", {})
                    from datetime import timedelta
                    cooldown_until = (
                        pd.Timestamp(run_date) + pd.Timedelta(days=5)
                    ).strftime("%Y-%m-%d")
                    cooldown[symbol] = cooldown_until
                    self.state["cooldown_symbols"] = cooldown
                    logger.debug(f"[S6] {symbol} cooldown until {cooldown_until}")

                logger.info(
                    f"[S6] EXIT {symbol}: {exit_reason} | "
                    f"P&L ₹{pnl:+,.0f} ({pnl_pct:+.1%}) | "
                    f"held {days_held}d"
                )

        for sym in to_close:
            del self.state["positions"][sym]

        return exits

    # Entry Logic 

    def enter_positions(
        self,
        signals:        pd.DataFrame,
        current_prices: dict,
        regime:         str,
        run_date:       str,
    ) -> list:

        entries = []

        cb = self.state.get("circuit_breaker", "CLEAR")
        if cb in NO_ENTRY_LEVELS:
            logger.warning(f"[S6] Circuit breaker {cb} — no entries")
            return entries

        if regime == "CRISIS":
            logger.warning("[S6] CRISIS regime — no new trades; exits still run")
            return entries

        for _, signal in signals.iterrows():
            symbol    = signal["symbol"]
            direction = signal["direction"]
            win_prob  = signal["xgb_pred"]
            price     = current_prices.get(symbol)

            if price is None or price <= 0:
                continue

            if symbol in self.state["positions"]:
                continue

            cooldown = self.state.get("cooldown_symbols", {})
            today_str = run_date
            # Expire old cooldowns
            cooldown = {s: d for s, d in cooldown.items() if d > today_str}
            self.state["cooldown_symbols"] = cooldown
            if symbol in cooldown:
                logger.debug(
                    f"[S6] {symbol} in cooldown until "
                    f"{cooldown[symbol]} — skipping"
                )
                continue

            total_value = self.portfolio_value(current_prices)
            gross_exposure = self.gross_exposure(current_prices)
            if (
                not math.isfinite(total_value)
                or total_value <= 0
                or not math.isfinite(gross_exposure)
            ):
                logger.error(
                    "[S6] Invalid portfolio equity or gross exposure; "
                    "blocking new entries"
                )
                break

            sizing = compute_position_size(
                capital        = total_value,
                # xgb_pred is P(price up), so a short wins with 1 - p.
                win_prob       = 1 - win_prob if direction == "SHORT" else win_prob,
                price          = price,
                regime         = regime,
            )

            if sizing["reason"] != "ok" or sizing["shares"] == 0:
                continue

            shares     = sizing["shares"]
            entry_exec = compute_costs(direction, shares, price, is_entry=True)
            proposed_exposure = shares * price
            projected_equity = total_value - entry_exec.total_cost
            remaining_exposure = (
                S6_CFG["max_total_exposure_pct"] * projected_equity
                - gross_exposure
            )

            if (
                not math.isfinite(projected_equity)
                or projected_equity <= 0
                or proposed_exposure > remaining_exposure
            ):
                logger.info(
                    f"[S6] {symbol} entry rejected: proposed exposure "
                    f"₹{proposed_exposure:,.0f} exceeds remaining limit "
                    f"₹{max(remaining_exposure, 0):,.0f}"
                )
                continue

            cash_needed = (
                shares * price + entry_exec.total_cost
                if direction == "LONG"
                else entry_exec.total_cost
            )

            min_position_value = 5000  # Minimum ₹5,000 per position
            if shares * price < min_position_value:
                logger.debug(f"[S6] {symbol} position too small ({shares*price:.0f}) — skipping")
                continue

            if cash_needed > self.state["cash"]:
                logger.warning(f"[S6] Insufficient cash for {symbol}")
                continue

            if direction == "LONG":
                self.state["cash"] -= cash_needed
            else:
                self.state["cash"] += shares * price - entry_exec.total_cost
            self.state["positions"][symbol] = {
                "shares":      shares,
                "entry_price": price,
                "entry_date":  run_date,
                "direction":   direction,
                "win_prob":    round(win_prob, 4),
                "entry_cost":  entry_exec.total_cost,
                "trailing_stop_active": False,
                "trailing_stop_favorable_price": None,
            }

            trade_record = {
                "date":           run_date,
                "symbol":         symbol,
                "direction":      direction,
                "entry_price":    price,
                "shares":         shares,
                "position_value": round(shares * price, 2),
                "pct_of_capital": sizing["pct_of_capital"],
                "costs":          round(entry_exec.total_cost, 2),
                "win_prob":       round(win_prob, 4),
                "regime":         regime,
            }

            self.state["trade_log"].append(trade_record)
            entries.append(trade_record)
            total_value = self.portfolio_value(current_prices)
            gross_exposure = self.gross_exposure(current_prices)
            if (
                not math.isfinite(total_value)
                or total_value <= 0
                or not math.isfinite(gross_exposure)
            ):
                logger.error(
                    "[S6] Invalid portfolio equity or gross exposure after "
                    "entry; blocking further entries"
                )
                break

            logger.info(
                f"[S6] ENTER {direction} {symbol}: "
                f"{shares} shares @ ₹{price:.2f} | "
                f"value=₹{shares*price:,.0f} | "
                f"prob={win_prob:.3f}"
            )

        return entries

    # Daily Run 

    def run_day(
        self,
        signals:        pd.DataFrame,
        current_prices: dict,
        regime:         str,
        run_date:       str,
    ) -> dict:
        """
        Main daily execution:
        1. Check circuit breakers
        2. Exit positions hitting stop/target/max_hold
        3. Enter new positions from signals
        4. Log daily state
        """
        total_value = self.portfolio_value(current_prices)
        cb_level = self.check_circuit_breakers(current_prices, run_date)
        self.state["circuit_breaker"] = cb_level

        exits   = self.check_exits(current_prices, run_date)
        entries = []

        if cb_level not in NO_ENTRY_LEVELS and signals is not None and not signals.empty:
            entries = self.enter_positions(signals, current_prices, regime, run_date)

        # Refresh valuation after trades
        total_value   = self.portfolio_value(current_prices)
        total_return  = (total_value - self.initial_capital) / self.initial_capital

        daily_record = {
            "date":            run_date,
            "portfolio_value": round(total_value, 2),
            "cash":            round(self.state["cash"], 2),
            "n_positions":     len(self.state["positions"]),
            "entries_today":   len(entries),
            "exits_today":     len(exits),
            "total_return_pct": round(total_return * 100, 3),
            "circuit_breaker": cb_level,
            "regime":          regime,
        }
        self.state["daily_log"].append(daily_record)
        self._save_state()

        logger.info(
            f"[S6] Daily summary: "
            f"portfolio=₹{total_value:,.0f} "
            f"({total_return:+.2%}) | "
            f"positions={len(self.state['positions'])} | "
            f"CB={cb_level}"
        )

        return {
            "entries":       len(entries),
            "exits":         len(exits),
            "portfolio_value": total_value,
            "total_return":  total_return,
            "circuit_breaker": cb_level,
        }


if __name__ == "__main__":
    trader = PaperTrader()
    print(f"\nPortfolio State:")
    print(f"  Cash: ₹{trader.state['cash']:,.0f}")
    print(f"  Positions: {len(trader.state['positions'])}")
    print(f"  Circuit breaker: {trader.state['circuit_breaker']}")