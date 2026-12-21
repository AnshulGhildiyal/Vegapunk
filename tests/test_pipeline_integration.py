import socket
import sqlite3
from dataclasses import replace

import pandas as pd

from vegapunk.contracts import StageStatus
from vegapunk.config import load_config
from vegapunk.orchestrator import PipelineOrchestrator
from vegapunk.records import PunkRecordStore
from vegapunk.stages import build_satellite_registry


def _replace_runner(registry, stage_id, runner):
    stage = registry._stages[stage_id]
    registry._stages[stage_id] = replace(stage, runner=runner)


def test_full_dry_run_pipeline_propagates_artifacts_and_records(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        raise AssertionError("Dry-run attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny_network)

    registry = build_satellite_registry()
    captured_inputs = {}
    for stage in registry.discover():
        original_runner = stage.runner

        def capture(stage_id, runner):
            def wrapped(context, inputs):
                captured_inputs[stage_id] = inputs
                return runner(context, inputs)

            return wrapped

        _replace_runner(
            registry,
            stage.stage_id,
            capture(stage.stage_id, original_runner),
        )

    class ForbiddenPaperTrader:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Dry-run instantiated PaperTrader")

    from satellites.s6_executor import paper_trader

    monkeypatch.setattr(paper_trader, "PaperTrader", ForbiddenPaperTrader)

    db_path = tmp_path / "punk_records.sqlite3"
    summary = PipelineOrchestrator(
        registry=registry,
        config=load_config(),
        record_store=PunkRecordStore(db_path),
    ).run("2026-12-21", dry_run=True)

    assert summary.status == "SIMULATED"
    assert [stage.stage_id for stage in summary.stages] == [
        "S1",
        "S2",
        "S3",
        "S7",
        "S4",
        "S5",
        "S6",
    ]
    assert all(stage.status == StageStatus.SIMULATED for stage in summary.stages)

    s1_universe = captured_inputs["S2"]["S1"]["universe"]
    assert isinstance(s1_universe, pd.DataFrame)
    assert {"symbol", "close"}.issubset(set(s1_universe.columns))

    s2_sentiment = captured_inputs["S3"]["S2"]["sentiment"]
    assert isinstance(s2_sentiment, pd.DataFrame)
    assert {"symbol", "raw_sentiment"}.issubset(set(s2_sentiment.columns))

    s3_features = captured_inputs["S4"]["S3"]["features"]
    assert isinstance(s3_features, pd.DataFrame)
    assert "symbol" in s3_features.columns

    s7_regime = captured_inputs["S4"]["S7"]["regime"]
    assert s7_regime["regime_label"] == "RANGING"

    s6_inputs = captured_inputs["S6"]
    assert {"S1", "S4"}.issubset(set(s6_inputs))
    assert s6_inputs["S4"]["regime"] == "RANGING"
    assert isinstance(s6_inputs["S4"]["signals"], pd.DataFrame)

    with sqlite3.connect(db_path) as connection:
        run_row = connection.execute(
            """
            SELECT run_id, run_date, status, dry_run
            FROM pipeline_runs
            WHERE run_id = ?
            """,
            (summary.metadata.run_id,),
        ).fetchone()
        stage_rows = connection.execute(
            """
            SELECT stage_id, status
            FROM stage_runs
            WHERE run_id = ?
            ORDER BY rowid
            """,
            (summary.metadata.run_id,),
        ).fetchall()

    assert run_row == (
        summary.metadata.run_id,
        "2026-12-21",
        "SIMULATED",
        1,
    )
    assert stage_rows == [
        (stage.stage_id, stage.status.value)
        for stage in summary.stages
    ]
    assert not (tmp_path / "data" / "trades" / "portfolio_state.json").exists()


def test_dependency_failure_blocks_dependents_and_records_status(tmp_path):
    registry = build_satellite_registry()

    def fail_s3(context, inputs):
        raise RuntimeError("controlled S3 failure")

    _replace_runner(registry, "S3", fail_s3)

    executed_independent = []

    def record_stage(stage_id):
        stage = registry._stages[stage_id]

        def wrapped(context, inputs):
            executed_independent.append(stage_id)
            return stage.runner(context, inputs)

        return wrapped

    _replace_runner(registry, "S7", record_stage("S7"))
    _replace_runner(registry, "S5", record_stage("S5"))

    db_path = tmp_path / "punk_records.sqlite3"
    summary = PipelineOrchestrator(
        registry=registry,
        config=load_config(),
        record_store=PunkRecordStore(db_path),
    ).run("2026-12-21", dry_run=True)

    status_by_stage = {
        stage.stage_id: stage.status
        for stage in summary.stages
    }
    assert summary.status == "FAILED"
    assert status_by_stage["S3"] == StageStatus.FAILED
    assert status_by_stage["S4"] == StageStatus.BLOCKED
    assert status_by_stage["S6"] == StageStatus.BLOCKED
    assert status_by_stage["S7"] == StageStatus.SIMULATED
    assert status_by_stage["S5"] == StageStatus.SIMULATED
    assert set(executed_independent) == {"S7", "S5"}

    with sqlite3.connect(db_path) as connection:
        pipeline_status = connection.execute(
            "SELECT status FROM pipeline_runs WHERE run_id = ?",
            (summary.metadata.run_id,),
        ).fetchone()[0]
        stage_rows = dict(
            connection.execute(
                """
                SELECT stage_id, status
                FROM stage_runs
                WHERE run_id = ?
                """,
                (summary.metadata.run_id,),
            ).fetchall()
        )

    assert pipeline_status == "FAILED"
    assert stage_rows == {
        stage.stage_id: stage.status.value
        for stage in summary.stages
    }


def test_selected_downstream_stage_runs_prerequisites_and_skips_unrelated(tmp_path):
    registry = build_satellite_registry()
    db_path = tmp_path / "punk_records.sqlite3"

    summary = PipelineOrchestrator(
        registry=registry,
        config=load_config(),
        record_store=PunkRecordStore(db_path),
    ).run("2026-12-21", dry_run=True, stage_id="S6")

    status_by_stage = {
        stage.stage_id: stage.status
        for stage in summary.stages
    }
    assert summary.status == "SIMULATED"
    assert status_by_stage["S1"] == StageStatus.SIMULATED
    assert status_by_stage["S2"] == StageStatus.SIMULATED
    assert status_by_stage["S3"] == StageStatus.SIMULATED
    assert status_by_stage["S7"] == StageStatus.SIMULATED
    assert status_by_stage["S4"] == StageStatus.SIMULATED
    assert status_by_stage["S6"] == StageStatus.SIMULATED
    assert status_by_stage["S5"] == StageStatus.SKIPPED
