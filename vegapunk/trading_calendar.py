"""NSE trading sessions, from the holiday list in config/paper_test.json."""
import json
from datetime import date, timedelta

from vegapunk.config import PROJECT_ROOT

PAPER_TEST = json.loads((PROJECT_ROOT / "config" / "paper_test.json").read_text())
HOLIDAYS = frozenset(date.fromisoformat(day) for day in PAPER_TEST["holidays"])


def _as_date(day: date | str) -> date:
    return date.fromisoformat(day[:10]) if isinstance(day, str) else day


def is_session(day: date | str) -> bool:
    day = _as_date(day)
    return day.weekday() < 5 and day not in HOLIDAYS


def latest_session(day: date | str) -> date:
    """The given day if the market trades on it, otherwise the last session before it."""
    day = _as_date(day)
    while not is_session(day):
        day -= timedelta(days=1)
    return day


def sessions_back(day: date | str, count: int) -> date:
    day = latest_session(day)
    for _ in range(count):
        day = latest_session(day - timedelta(days=1))
    return day


def next_session(day: date | str) -> date:
    day = _as_date(day) + timedelta(days=1)
    while not is_session(day):
        day += timedelta(days=1)
    return day
