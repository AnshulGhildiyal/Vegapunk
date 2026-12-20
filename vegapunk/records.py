import sqlite3
from pathlib import Path

from vegapunk.contracts import PipelineSummary


class PunkRecordStore:
    """Minimal durable index of pipeline runs and per-stage outcomes."""

    def __init__(self, path: str | Path = "data/records/punk_records.sqlite3"):
        self.path = Path(path)

    def record_run(self, summary: PipelineSummary) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    run_date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS stage_runs (
                    run_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    error TEXT,
                    PRIMARY KEY (run_id, stage_id),
                    FOREIGN KEY (run_id) REFERENCES pipeline_runs(run_id)
                )
                """
            )
            connection.execute(
                """
                INSERT INTO pipeline_runs
                    (run_id, run_date, status, dry_run, started_at, completed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.metadata.run_id,
                    summary.metadata.run_date,
                    summary.status,
                    int(summary.metadata.dry_run),
                    summary.metadata.started_at,
                    summary.metadata.completed_at,
                ),
            )
            connection.executemany(
                """
                INSERT INTO stage_runs
                    (run_id, stage_id, status, started_at, completed_at, error)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        summary.metadata.run_id,
                        stage.stage_id,
                        stage.status.value,
                        stage.started_at,
                        stage.completed_at,
                        stage.error,
                    )
                    for stage in summary.stages
                ],
            )
