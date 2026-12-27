"""Clear the all-time drawdown stop by hand. The pipeline never calls this."""
import json
import os
import sys
from datetime import date
from pathlib import Path

STATE_FILE = Path(__file__).resolve().parents[1] / "data" / "trades" / "portfolio_state.json"
PHRASE = "RESET MY STOP"


def reset(state: dict, reason: str, today: str) -> dict:
    """Clear the stop, record why, and measure future drawdowns from today's value."""
    stop = state.get("alltime_stop")
    if not stop:
        raise ValueError("The all-time stop is not active; nothing to reset.")
    if not reason.strip():
        raise ValueError("A reason is required.")
    value = state["daily_log"][-1]["portfolio_value"]
    state.setdefault("stop_resets", []).append(
        {**stop, "reset_on": today, "reason": reason.strip(), "new_peak": value}
    )
    state["alltime_stop"] = None
    state["peak_value"] = value
    return state


def main() -> int:
    if not sys.stdin.isatty():
        print("Run this yourself in a terminal; it cannot be automated.")
        return 1
    state = json.loads(STATE_FILE.read_text())
    stop = state.get("alltime_stop")
    if not stop:
        print("The all-time stop is not active; nothing to reset.")
        return 1
    print(f"Stopped on {stop['date']} at Rs {stop['value']:,.0f} (peak Rs {stop['peak']:,.0f}).")
    reason = input("Why are you resetting it? ")
    if input(f"Type {PHRASE} to allow new trades again: ") != PHRASE:
        print("Not reset.")
        return 1
    reset(state, reason, date.today().isoformat())
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    os.replace(temporary, STATE_FILE)
    print("Reset. The peak now starts from the current value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
