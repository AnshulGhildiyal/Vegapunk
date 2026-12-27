import json

import pandas as pd
import pytest

import satellites.s6_executor.paper_trader as paper_trader_module
from satellites.s6_executor.paper_trader import PaperTrader
from satellites.s6_executor.transaction_costs import compute_costs


@pytest.fixture
def temporary_trader(tmp_path, monkeypatch):
    state_file = tmp_path / "portfolio_state.json"
    monkeypatch.setattr(paper_trader_module, "TRADE_DIR", tmp_path)
    monkeypatch.setattr(PaperTrader, "STATE_FILE", state_file)
    trader = PaperTrader(initial_capital=500_000.0)
    return trader


def test_short_entry_credits_sale_proceeds_and_preserves_equity(temporary_trader):
    trader = temporary_trader
    signals = pd.DataFrame(
        [
            {
                "symbol": "TEST",
                "direction": "SHORT",
                "xgb_pred": 0.40,
            }
        ]
    )

    entries = trader.enter_positions(
        signals=signals,
        current_prices={"TEST": 250.0},
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert len(entries) == 1, "The short entry should be accepted"
    assert entries[0]["shares"] == 100, (
        f"Expected 100 shares in the deterministic 5% position fixture, "
        f"got {entries[0]['shares']}"
    )

    gross_proceeds = entries[0]["shares"] * entries[0]["entry_price"]
    entry_cost = compute_costs(
        "SHORT",
        entries[0]["shares"],
        entries[0]["entry_price"],
        is_entry=True,
    ).total_cost
    expected_cash = 500_000.0 + gross_proceeds - entry_cost
    expected_equity = 500_000.0 - entry_cost

    assert trader.state["cash"] == pytest.approx(expected_cash, abs=0.01), (
        "Short entry must credit sale proceeds and charge entry costs. "
        f"Expected cash {expected_cash:.2f}, got {trader.state['cash']:.2f}"
    )
    assert trader.portfolio_value({"TEST": 250.0}) == pytest.approx(
        expected_equity, abs=0.01
    ), (
        "Short position value must not be counted as a positive asset. "
        f"Expected equity {expected_equity:.2f}, "
        f"got {trader.portfolio_value({'TEST': 250.0}):.2f}"
    )


def test_legacy_short_state_is_migrated_before_mark_to_market(tmp_path, monkeypatch):
    state_file = tmp_path / "portfolio_state.json"
    monkeypatch.setattr(paper_trader_module, "TRADE_DIR", tmp_path)
    monkeypatch.setattr(PaperTrader, "STATE_FILE", state_file)

    entry_price = 250.0
    shares = 100
    entry_cost = compute_costs(
        "SHORT", shares, entry_price, is_entry=True
    ).total_cost
    state_file.write_text(
        json.dumps(
            {
                "cash": 500_000.0 - shares * entry_price - entry_cost,
                "initial_capital": 500_000.0,
                "positions": {
                    "TEST": {
                        "shares": shares,
                        "entry_price": entry_price,
                        "entry_date": "2026-01-02",
                        "direction": "SHORT",
                    }
                },
                "trade_log": [
                    {
                        "date": "2026-01-02",
                        "symbol": "TEST",
                        "direction": "SHORT",
                        "costs": entry_cost,
                    }
                ],
                "daily_log": [],
                "peak_value": 500_000.0,
                "circuit_breaker": "CLEAR",
            }
        )
    )

    trader = PaperTrader(initial_capital=500_000.0)

    assert trader.state["positions"]["TEST"]["entry_cost"] == pytest.approx(
        entry_cost
    ), "Legacy entry costs should be recovered from the matching entry record"
    assert trader.state["cash"] == pytest.approx(
        500_000.0 + shares * entry_price - entry_cost
    ), "Legacy short cash should be migrated to sale-proceeds accounting"
    assert trader.portfolio_value({"TEST": entry_price}) == pytest.approx(
        500_000.0 - entry_cost
    ), "Migrated short equity should reflect entry costs, not a positive holding"
    trader._save_state()
    reloaded_trader = PaperTrader(initial_capital=500_000.0)
    assert reloaded_trader.state["cash"] == pytest.approx(
        trader.state["cash"]
    ), "Persisted legacy migration must not credit the short twice after restart"
    assert reloaded_trader.state["positions"]["TEST"]["entry_cost"] == pytest.approx(
        entry_cost
    ), "Persisted migration marker should prevent repeating the legacy adjustment"
    trader = reloaded_trader

    exit_price = 225.0
    exit_cost = compute_costs(
        "LONG", shares, exit_price, is_entry=True
    ).total_cost
    exits = trader.check_exits(
        current_prices={"TEST": exit_price},
        run_date="2026-01-12",
    )
    expected_pnl = (
        shares * (entry_price - exit_price) - entry_cost - exit_cost
    )
    assert exits[0]["pnl"] == pytest.approx(expected_pnl, abs=0.01), (
        "Closing a migrated legacy short should include both transaction costs"
    )
    assert trader.portfolio_value({"TEST": exit_price}) == pytest.approx(
        500_000.0 + expected_pnl, abs=0.01
    ), "Migrated short close should reconcile to net realized P&L"


def test_short_exit_deducts_buyback_and_realizes_net_pnl(temporary_trader):
    trader = temporary_trader
    entry_price = 250.0
    exit_price = 225.0
    entries = trader.enter_positions(
        signals=pd.DataFrame(
            [
                {
                    "symbol": "TEST",
                    "direction": "SHORT",
                    "xgb_pred": 0.40,
                }
            ]
        ),
        current_prices={"TEST": entry_price},
        regime="RANGING",
        run_date="2026-01-02",
    )
    assert len(entries) == 1, "The short position should be opened before its exit"
    shares = entries[0]["shares"]
    entry_cost = entries[0]["costs"]
    exit_cost = compute_costs(
        "LONG", shares, exit_price, is_entry=True
    ).total_cost

    exits = trader.check_exits(
        current_prices={"TEST": exit_price},
        run_date="2026-01-12",
    )

    assert len(exits) == 1, "The profitable short should produce an exit"
    expected_pnl = (
        shares * (entry_price - exit_price) - entry_cost - exit_cost
    )
    assert exits[0]["exit_reason"] == "max_hold_period", (
        f"Expected max_hold_period after exactly 10 held days, "
        f"got {exits[0]['exit_reason']}"
    )
    assert exits[0]["pnl"] == pytest.approx(expected_pnl, abs=0.01), (
        "Short P&L must include both entry and exit costs. "
        f"Expected {expected_pnl:.2f}, got {exits[0]['pnl']:.2f}"
    )

    expected_cash = (
        500_000.0
        + shares * entry_price
        - entry_cost
        - (shares * exit_price)
        - exit_cost
    )
    assert trader.state["cash"] == pytest.approx(expected_cash, abs=0.01), (
        "Short exit must deduct the buyback and exit cost from cash. "
        f"Expected cash {expected_cash:.2f}, got {trader.state['cash']:.2f}"
    )
    assert trader.portfolio_value({"TEST": exit_price}) == pytest.approx(
        500_000.0 + expected_pnl, abs=0.01
    ), (
        "Cash plus remaining positions must equal starting capital plus net realized P&L"
    )


def test_long_entry_and_exit_reconcile_cash_with_net_realized_pnl(temporary_trader):
    trader = temporary_trader
    entry_price = 250.0
    exit_price = 260.0
    entries = trader.enter_positions(
        signals=pd.DataFrame(
            [
                {
                    "symbol": "TEST",
                    "direction": "LONG",
                    "xgb_pred": 0.60,
                }
            ]
        ),
        current_prices={"TEST": entry_price},
        regime="RANGING",
        run_date="2026-01-02",
    )
    assert len(entries) == 1, "The long position should be opened"

    shares = entries[0]["shares"]
    entry_cost = entries[0]["costs"]
    exit_cost = compute_costs(
        "SHORT", shares, exit_price, is_entry=False
    ).total_cost
    exits = trader.check_exits(
        current_prices={"TEST": exit_price},
        run_date="2026-01-12",
    )

    expected_pnl = (
        shares * (exit_price - entry_price) - entry_cost - exit_cost
    )
    assert exits[0]["pnl"] == pytest.approx(expected_pnl, abs=0.01), (
        "Long realized P&L must include entry and exit costs exactly once"
    )
    assert trader.state["cash"] == pytest.approx(
        500_000.0 + expected_pnl, abs=0.01
    ), "Closing a long must reconcile cash to starting capital plus net P&L"
    assert trader.portfolio_value({"TEST": exit_price}) == pytest.approx(
        500_000.0 + expected_pnl, abs=0.01
    ), "Closing the long must leave no residual position value"


def test_profitable_long_trailing_stop_activates_then_retraces(temporary_trader):
    trader = temporary_trader
    trader.state["positions"] = {
        "TEST": {
            "shares": 100,
            "entry_price": 100.0,
            "entry_date": "2026-01-02",
            "direction": "LONG",
            "win_prob": 0.60,
        }
    }

    first_exits = trader.check_exits(
        current_prices={"TEST": 108.0},
        run_date="2026-01-03",
    )
    assert first_exits == [], (
        "An 8% gain should not immediately trigger a 5%/2% trailing stop "
        "before it is retracing from its high-water mark"
    )
    assert trader.state["positions"]["TEST"]["trailing_stop_active"] is True
    assert trader.state["positions"]["TEST"][
        "trailing_stop_favorable_price"
    ] == pytest.approx(108.0), "Long trailing-stop high-water price should be tracked"
    trader._save_state()
    persisted_state = json.loads(trader.STATE_FILE.read_text())
    assert persisted_state["positions"]["TEST"][
        "trailing_stop_favorable_price"
    ] == pytest.approx(108.0), "Trailing-stop high-water price should persist to state"

    retraced_exits = trader.check_exits(
        current_prices={"TEST": 105.5},
        run_date="2026-01-04",
    )

    assert len(retraced_exits) == 1, (
        "A long that reaches 8% profit and retraces to 5.5% should trigger "
        "the trailing stop"
    )
    assert retraced_exits[0]["exit_reason"] == "trailing_stop", (
        f"Expected trailing_stop, got {retraced_exits[0]['exit_reason']}"
    )
    assert "TEST" not in trader.state["positions"], (
        "The retraced trailing-stop position should be removed"
    )


def test_profitable_short_trailing_stop_tracks_favorable_low(temporary_trader):
    trader = temporary_trader
    trader.state["positions"] = {
        "TEST": {
            "shares": 100,
            "entry_price": 100.0,
            "entry_date": "2026-01-02",
            "direction": "SHORT",
            "win_prob": 0.60,
        }
    }

    first_exits = trader.check_exits(
        current_prices={"TEST": 92.0},
        run_date="2026-01-03",
    )
    assert first_exits == [], (
        "Crossing the 5% activation threshold should initialize tracking "
        "without exiting immediately"
    )
    assert trader.state["positions"]["TEST"]["trailing_stop_favorable_price"] == 92.0, (
        "Short trailing-stop tracking should retain the lowest favorable price"
    )

    retraced_exits = trader.check_exits(
        current_prices={"TEST": 94.5},
        run_date="2026-01-04",
    )

    assert len(retraced_exits) == 1, (
        "A short that reaches 8% profit and retraces to 5.5% should trigger "
        "the trailing stop"
    )
    assert retraced_exits[0]["exit_reason"] == "trailing_stop", (
        f"Expected trailing_stop, got {retraced_exits[0]['exit_reason']}"
    )


def test_daily_drawdown_is_relative_to_previous_portfolio_value(temporary_trader):
    trader = temporary_trader
    trader.state["cash"] = 585_000.0
    trader.state["positions"] = {}
    trader.state["daily_log"] = [
        {
            "date": "2026-01-02",
            "portfolio_value": 600_000.0,
        }
    ]
    trader.state["peak_value"] = 600_000.0

    circuit_breaker = trader.check_circuit_breakers(
        current_prices={},
        run_date="2026-01-03",
    )

    actual_daily_loss = (
        (585_000.0 - 600_000.0) / 600_000.0
    )
    assert actual_daily_loss == pytest.approx(-0.025, abs=1e-6)
    assert circuit_breaker == "LEVEL1", (
        "A 2.5% loss relative to a ₹600,000 previous portfolio must be "
        f"LEVEL1, not LEVEL2. Got {circuit_breaker}"
    )


@pytest.mark.parametrize("previous_value", [None, 0.0, -1.0, float("nan")])
def test_invalid_previous_portfolio_value_blocks_entries(
    temporary_trader, previous_value
):
    trader = temporary_trader
    trader.state["daily_log"] = [{"portfolio_value": previous_value}]

    circuit_breaker = trader.check_circuit_breakers(
        current_prices={},
        run_date="2026-01-03",
    )

    assert circuit_breaker == "LEVEL2", (
        "An invalid prior valuation must fail closed instead of silently "
        f"allowing entries; previous value was {previous_value!r}"
    )


def _signals(*symbols, direction="LONG"):
    return pd.DataFrame(
        [
            {"symbol": symbol, "direction": direction, "xgb_pred": 0.60}
            for symbol in symbols
        ]
    )


def test_entry_within_remaining_gross_exposure_is_accepted(temporary_trader):
    trader = temporary_trader
    trader.state["cash"] = 150_000.0
    trader.state["positions"] = {
        "EXISTING": {
            "shares": 3_500,
            "entry_price": 100.0,
            "entry_date": "2026-01-01",
            "direction": "LONG",
        }
    }

    entries = trader.enter_positions(
        signals=_signals("NEW"),
        current_prices={"EXISTING": 100.0, "NEW": 250.0},
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert len(entries) == 1, "An entry fitting the remaining exposure should be accepted"
    equity = trader.portfolio_value({"EXISTING": 100.0, "NEW": 250.0})
    exposure = trader.gross_exposure({"EXISTING": 100.0, "NEW": 250.0})
    assert exposure <= 0.80 * equity, (
        f"Accepted exposure {exposure:.2f} must remain within 80% of "
        f"equity {equity:.2f}"
    )


def test_entry_exceeding_remaining_gross_exposure_is_rejected(temporary_trader):
    trader = temporary_trader
    trader.state["cash"] = 110_000.0
    trader.state["positions"] = {
        "EXISTING": {
            "shares": 3_900,
            "entry_price": 100.0,
            "entry_date": "2026-01-01",
            "direction": "LONG",
        }
    }
    cash_before = trader.state["cash"]
    positions_before = dict(trader.state["positions"])

    entries = trader.enter_positions(
        signals=_signals("NEW"),
        current_prices={"EXISTING": 100.0, "NEW": 250.0},
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert entries == [], "An entry larger than remaining exposure must be rejected"
    assert trader.state["cash"] == cash_before, "Rejected entry must not move cash"
    assert trader.state["positions"] == positions_before, (
        "Rejected entry must not create or alter a position"
    )


def test_multiple_entries_recalculate_exposure_before_each_entry(temporary_trader):
    trader = temporary_trader
    symbols = [f"STOCK{i}" for i in range(20)]
    prices = {symbol: 250.0 for symbol in symbols}

    entries = trader.enter_positions(
        signals=_signals(*symbols),
        current_prices=prices,
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert 1 < len(entries) < len(symbols), (
        "Multiple entries should be accepted, then later entries rejected "
        "as gross exposure capacity is consumed"
    )
    equity = trader.portfolio_value(prices)
    exposure = trader.gross_exposure(prices)
    assert exposure <= 0.80 * equity, (
        f"Final exposure {exposure:.2f} exceeded 80% of equity {equity:.2f}"
    )


def test_existing_long_and_short_exposure_is_combined(temporary_trader):
    trader = temporary_trader
    trader.state["cash"] = 480_000.0
    trader.state["positions"] = {
        "LONG": {
            "shares": 2_000,
            "entry_price": 100.0,
            "entry_date": "2026-01-01",
            "direction": "LONG",
        },
        "SHORT": {
            "shares": 1_800,
            "entry_price": 100.0,
            "entry_date": "2026-01-01",
            "direction": "SHORT",
        },
    }

    entries = trader.enter_positions(
        signals=_signals("NEW"),
        current_prices={"LONG": 100.0, "SHORT": 100.0, "NEW": 250.0},
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert trader.portfolio_value(
        {"LONG": 100.0, "SHORT": 100.0, "NEW": 250.0}
    ) == pytest.approx(500_000.0), "Fixture should have ₹500,000 equity"
    assert trader.gross_exposure(
        {"LONG": 100.0, "SHORT": 100.0, "NEW": 250.0}
    ) == pytest.approx(380_000.0), "Both long and short notionals count as gross exposure"
    assert entries == [], (
        "Combined long and short exposure leaves insufficient capacity for "
        "the proposed position"
    )


def test_non_positive_or_invalid_equity_blocks_new_entries(temporary_trader):
    trader = temporary_trader
    trader.state["cash"] = 0.0
    trader.state["positions"] = {
        "SHORT": {
            "shares": 100,
            "entry_price": 250.0,
            "entry_date": "2026-01-01",
            "direction": "SHORT",
        }
    }

    entries = trader.enter_positions(
        signals=_signals("NEW"),
        current_prices={"SHORT": 250.0, "NEW": 250.0},
        regime="RANGING",
        run_date="2026-01-02",
    )

    assert entries == [], "Zero or negative equity must block new entries"
    assert "NEW" not in trader.state["positions"], (
        "Invalid equity must not create a position"
    )


def _set_history(trader, values, cash):
    """values: {date: portfolio value}; the portfolio now holds only cash."""
    trader.state["daily_log"] = [
        {"date": day, "portfolio_value": value} for day, value in values.items()
    ]
    trader.state["peak_value"] = max(values.values())
    trader.state["positions"] = {}
    trader.state["cash"] = cash


WEEK = {f"2027-01-{day:02d}": 500_000.0 for day in (4, 5, 6, 7, 8)}


def test_weekly_limit_blocks_then_clears_by_itself(temporary_trader):
    trader = temporary_trader
    # A slow slide, so the daily limits stay quiet and only the weekly one fires.
    _set_history(trader, {**WEEK, "2027-01-11": 492_000.0, "2027-01-12": 484_000.0}, 474_000.0)
    assert trader.check_circuit_breakers({}, "2027-01-13") == "LEVEL3"

    # Weekend and repeat rows must not use up the five sessions.
    trader.state["daily_log"] += [
        {"date": day, "portfolio_value": 474_000.0}
        for day in ("2027-01-13", "2027-01-13", "2027-01-14", "2027-01-15",
                    "2027-01-16", "2027-01-17")
    ]
    assert trader._recent_high("2027-01-18") == 492_000.0
    assert trader.check_circuit_breakers({}, "2027-01-18") == "CLEAR"


def test_weekly_limit_counts_starting_capital_for_a_new_portfolio(temporary_trader):
    trader = temporary_trader
    _set_history(trader, {"2027-01-04": 482_000.0}, 474_000.0)
    trader.state["peak_value"] = 500_000.0
    assert trader.check_circuit_breakers({}, "2027-01-05") == "LEVEL3"


def test_alltime_stop_stays_on_after_recovery_but_exits_still_run(temporary_trader):
    trader = temporary_trader
    _set_history(trader, WEEK, 450_000.0)
    assert trader.check_circuit_breakers({}, "2027-01-11") == "HALTED"
    trader._save_state()

    reloaded = PaperTrader()
    reloaded.state["cash"] = 499_000.0
    reloaded.state["positions"] = {
        "OLD": {"shares": 10, "entry_price": 100.0, "entry_date": "2027-01-08",
                "direction": "LONG", "win_prob": 0.6}
    }
    result = reloaded.run_day(
        _signals("NEW"), {"OLD": 90.0, "NEW": 100.0}, "TRENDING", "2027-01-20"
    )

    assert result["circuit_breaker"] == "HALTED"
    assert (result["entries"], result["exits"]) == (0, 1)


def test_only_a_reset_clears_the_alltime_stop(temporary_trader):
    from scripts.reset_alltime_stop import reset

    trader = temporary_trader
    with pytest.raises(ValueError, match="not active"):
        reset(trader.state, "why", "2027-01-20")

    _set_history(trader, {**WEEK, "2027-01-11": 449_000.0}, 449_000.0)
    trader.check_circuit_breakers({}, "2027-01-11")
    with pytest.raises(ValueError, match="reason"):
        reset(trader.state, " ", "2027-01-20")
    reset(trader.state, "reviewed the losses", "2027-01-20")

    assert trader.state["peak_value"] == 449_000.0
    assert trader.state["stop_resets"][0]["reason"] == "reviewed the losses"
    assert trader.check_circuit_breakers({}, "2027-01-20") == "CLEAR"


def test_crisis_regime_blocks_new_trades_but_not_exits(temporary_trader):
    trader = temporary_trader
    trader.state["positions"] = {
        "OLD": {"shares": 10, "entry_price": 100.0, "entry_date": "2027-01-04",
                "direction": "LONG", "win_prob": 0.6}
    }
    signals = pd.concat([_signals("A"), _signals("B", direction="SHORT")])

    result = trader.run_day(signals, {"OLD": 90.0, "A": 100.0, "B": 100.0}, "CRISIS", "2027-01-05")

    assert (result["entries"], result["exits"]) == (0, 1)
