"""Run the paper pipeline once for the session that just closed (Windows task entry point)."""
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from datetime import time as clock
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vegapunk.trading_calendar import PAPER_TEST, latest_session, next_session

LOG_DIR = ROOT / "logs" / "paper_test"
STATE_FILE = ROOT / "data" / "trades" / "portfolio_state.json"
FROZEN = ["run_pipeline.py", "requirements.txt", "config", "vegapunk", "satellites",
          "scripts", "models/incumbent"]
ATTEMPTS = 3
RETRY_SECONDS = 15 * 60
MIN_STOCKS = 100


def due_session(now: datetime) -> date:
    """The latest session whose closing prices should be available by now."""
    closed_today = now.time() >= clock.fromisoformat(PAPER_TEST["run_after"])
    return latest_session(now.date() if closed_today else now.date() - timedelta(days=1))


def too_late(session: date, now: datetime) -> bool:
    """A missed session may only be caught up before the next market open."""
    opens = clock.fromisoformat(PAPER_TEST["next_open"])
    return now >= datetime.combine(next_session(session), opens)


def already_traded(session: date) -> bool:
    if not STATE_FILE.exists():
        return False
    log = json.loads(STATE_FILE.read_text())["daily_log"]
    return any(row["date"] == session.isoformat() for row in log)


def freeze_problem() -> str | None:
    """Explain why this is not the frozen test version, or return None."""
    tag = PAPER_TEST["freeze_tag"]
    result = subprocess.run(["git", "diff", "--stat", "--exit-code", tag, "--", *FROZEN],
                            cwd=ROOT, capture_output=True, text=True,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode == 1:
        return f"Code, settings or models differ from {tag}:\n{result.stdout.strip()}"
    if result.returncode:
        return f"Cannot compare with {tag}: {result.stderr.strip()[:200]}"
    changed = []
    for line in (ROOT / "requirements.txt").read_text().split():
        name, wanted = line.split("==")
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = "missing"
        if found != wanted:
            changed.append(f"{name} {found} (expected {wanted})")
    return f"Installed packages changed: {', '.join(changed)}" if changed else None


def price_problem(session: date) -> str | None:
    """Without this, S1 would silently fall back to an older day's prices."""
    from satellites.s1_universe.bhavcopy_downloader import _local_path, load_bhavcopy

    prices = load_bhavcopy(session)
    if prices is None:
        return f"No closing prices for {session} yet"
    if len(prices) < MIN_STOCKS:
        return f"Only {len(prices)} stocks have prices for {session}"
    if datetime.fromtimestamp(_local_path(session).stat().st_mtime) < datetime.combine(
        session, clock(15, 45)
    ):
        return f"Prices for {session} were saved before the market closed"
    return None


def run_pipeline(session: date, log) -> str | None:
    python = Path(sys.executable).with_name("python.exe")
    try:
        result = subprocess.run(
            [str(python), "-X", "utf8", "run_pipeline.py", session.isoformat()],
            cwd=ROOT, stdout=log, stderr=log, timeout=3600,
            creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return "Pipeline took over an hour and was stopped"
    return f"Pipeline reported a failed stage (exit code {result.returncode})" if result.returncode else None


def write_status(session: date, state: str, message: str = "") -> None:
    (LOG_DIR / "status.json").write_text(json.dumps({
        "session": session.isoformat(), "state": state, "message": message,
        "updated": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {session} {state} {message}", flush=True)


def execute(session: date, log) -> int:
    if PAPER_TEST["holidays_until"] < session.isoformat():
        write_status(session, "FAILED", "The holiday list in config/paper_test.json has run out")
        return 1
    problem = freeze_problem()
    if problem:
        write_status(session, "FAILED", problem)
        return 1
    for attempt in range(1, ATTEMPTS + 1):
        write_status(session, "RUNNING", f"attempt {attempt}")
        try:
            problem = price_problem(session) or run_pipeline(session, log)
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        if already_traded(session):  # never repeat a session that has traded
            write_status(session, "WARNING" if problem else "SUCCEEDED", problem or "")
            return 1 if problem else 0
        print(problem, flush=True)
        if attempt < ATTEMPTS:
            time.sleep(RETRY_SECONDS)
            if too_late(session, datetime.now()):
                break
    write_status(session, "FAILED", problem or "Pipeline finished without recording the session")
    return 1


def main(now: datetime | None = None) -> int:
    os.chdir(ROOT)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now()
    session = due_session(now)
    with open(LOG_DIR / f"run_{session}.log", "a", encoding="utf-8") as log:
        sys.stdout = sys.stderr = log  # the task runs without a console
        try:
            if session.isoformat() < PAPER_TEST["start"]:
                print(f"{now:%Y-%m-%d %H:%M:%S} Nothing due: test starts {PAPER_TEST['start']}")
                return 0
            if already_traded(session):
                print(f"{now:%Y-%m-%d %H:%M:%S} {session} already done")
                return 0
            if too_late(session, now):
                write_status(session, "MISSED", "Too late to catch up: the next session has opened")
                return 1
            return execute(session, log)
        except Exception as exc:
            traceback.print_exc()
            write_status(session, "FAILED", f"{type(exc).__name__}: {exc}")
            return 1
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


if __name__ == "__main__":
    raise SystemExit(main())
