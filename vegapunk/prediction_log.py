"""Append-only record of every forecast, scored once the outcome is known."""
import hashlib
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd

HORIZON = 5  # trading days, matching the model target


def _connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            run_date TEXT, symbol TEXT, prob_up REAL, direction TEXT,
            regime TEXT, model_hash TEXT, logged_at TEXT DEFAULT CURRENT_TIMESTAMP,
            fwd_ret REAL, PRIMARY KEY (run_date, symbol))"""
    )
    return db


def log_predictions(path, run_date: str, predictions: pd.DataFrame,
                    regime: str, model_path: Path | None = None) -> int:
    """Insert new forecasts. The first one for a date and symbol is never replaced."""
    model_hash = None
    if model_path is not None and Path(model_path).exists():
        model_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()[:12]
    rows = [
        (run_date, r.symbol, float(r.xgb_pred), r.direction, regime, model_hash)
        for r in predictions.itertuples()
    ]
    with closing(_connect(path)) as db, db:
        before = db.total_changes
        db.executemany(
            "INSERT OR IGNORE INTO predictions "
            "(run_date, symbol, prob_up, direction, regime, model_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)", rows)
        return db.total_changes - before


def score_outcomes(path, bhavcopy_dir: str | Path) -> int:
    """Fill in the 5-session forward return for predictions old enough to judge."""
    files = sorted(Path(bhavcopy_dir).glob("bhavcopy_*.parquet"))
    days = [f.stem.removeprefix("bhavcopy_") for f in files]
    position = {day: i for i, day in enumerate(days)}
    scored = 0
    with closing(_connect(path)) as db, db:
        pending = db.execute(
            "SELECT DISTINCT run_date FROM predictions WHERE fwd_ret IS NULL").fetchall()
        for (run_date,) in pending:
            i = position.get(run_date)  # non-trading days are never scored
            if i is None or i + HORIZON >= len(files):
                continue
            start, end = (
                pd.read_parquet(files[j]).drop_duplicates("symbol").set_index("symbol")["close"]
                for j in (i, i + HORIZON))
            returns = (end / start - 1).dropna()
            cursor = db.executemany(
                "UPDATE predictions SET fwd_ret = ? "
                "WHERE run_date = ? AND symbol = ? AND fwd_ret IS NULL",
                [(float(v), run_date, s) for s, v in returns.items()])
            scored += cursor.rowcount
    return scored


def accuracy(path, since: date) -> dict:
    """Share of LONG/SHORT calls that were right, plus the share of stocks that rose."""
    with closing(_connect(path)) as db:
        n, hit, up = db.execute(
            """SELECT COUNT(*),
                      AVG(CASE WHEN (direction = 'LONG' AND fwd_ret > 0)
                                 OR (direction = 'SHORT' AND fwd_ret < 0)
                          THEN 1.0 ELSE 0.0 END),
                      AVG(CASE WHEN fwd_ret > 0 THEN 1.0 ELSE 0.0 END)
               FROM predictions WHERE fwd_ret IS NOT NULL AND run_date >= ?""",
            (since.isoformat(),)).fetchone()
    return {"n_samples": n,
            "accuracy": None if hit is None else round(hit, 4),
            "share_up": None if up is None else round(up, 4)}
