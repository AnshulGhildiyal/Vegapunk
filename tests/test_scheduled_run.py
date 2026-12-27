import json
from datetime import date, datetime

import pytest

from scripts import scheduled_run
from vegapunk.trading_calendar import is_session, next_session, sessions_back


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduled_run, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(scheduled_run, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(scheduled_run, "RETRY_SECONDS", 0)
    monkeypatch.setattr(scheduled_run, "too_late", lambda *_: False)
    monkeypatch.setattr(scheduled_run, "freeze_problem", lambda: None)
    monkeypatch.setattr(scheduled_run, "price_problem", lambda _: None)
    monkeypatch.setattr(scheduled_run, "calls", [], raising=False)

    def trade(session, log):
        scheduled_run.calls.append(session)
        scheduled_run.STATE_FILE.write_text(json.dumps({"daily_log": [{"date": str(session)}]}))

    monkeypatch.setattr(scheduled_run, "run_pipeline", trade)
    return scheduled_run


def _status(runner):
    return json.loads((runner.LOG_DIR / "status.json").read_text())


def test_calendar_skips_weekends_and_holidays():
    assert not is_session("2027-01-26")
    assert next_session("2027-01-25") == date(2027, 1, 27)
    assert sessions_back("2027-01-27", 5) == date(2027, 1, 19)


@pytest.mark.parametrize("now, expected", [
    (datetime(2027, 1, 4, 16, 59), date(2027, 1, 1)),   # Monday, before the run time
    (datetime(2027, 1, 4, 17, 0), date(2027, 1, 4)),
    (datetime(2027, 1, 26, 18, 0), date(2027, 1, 25)),  # Republic Day
])
def test_due_session(now, expected):
    assert scheduled_run.due_session(now) == expected


def test_catch_up_ends_at_the_next_open():
    friday = date(2027, 1, 1)
    assert not scheduled_run.too_late(friday, datetime(2027, 1, 4, 9, 14))
    assert scheduled_run.too_late(friday, datetime(2027, 1, 4, 9, 15))


def test_a_session_trades_only_once(runner):
    now = datetime(2027, 1, 4, 17, 0)
    assert runner.main(now) == 0
    assert runner.main(now) == 0
    assert runner.calls == [date(2027, 1, 4)]
    assert _status(runner)["state"] == "SUCCEEDED"


def test_nothing_runs_before_the_test_starts(runner):
    assert runner.main(datetime(2026, 12, 27, 18, 0)) == 0
    assert runner.calls == []


def test_changed_code_stops_the_run(runner, monkeypatch):
    monkeypatch.setattr(runner, "freeze_problem", lambda: "code differs")
    assert runner.main(datetime(2027, 1, 4, 17, 0)) == 1
    assert runner.calls == []
    assert _status(runner)["message"] == "code differs"


def test_missing_prices_are_retried_then_reported(runner, monkeypatch):
    tries = []
    monkeypatch.setattr(runner, "price_problem", lambda s: tries.append(s) or "no prices")
    assert runner.main(datetime(2027, 1, 4, 17, 0)) == 1
    assert (len(tries), runner.calls) == (3, [])
    assert _status(runner)["state"] == "FAILED"


def test_a_failure_after_trading_is_not_retried(runner, monkeypatch):
    trade = runner.run_pipeline
    monkeypatch.setattr(runner, "run_pipeline", lambda s, log: trade(s, log) or "stage failed")
    assert runner.main(datetime(2027, 1, 4, 17, 0)) == 1
    assert len(runner.calls) == 1
    assert _status(runner)["state"] == "WARNING"
