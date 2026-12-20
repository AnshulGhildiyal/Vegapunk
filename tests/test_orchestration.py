import sqlite3
import socket
import subprocess
from types import SimpleNamespace

import pytest

from vegapunk.config import load_config
from vegapunk.contracts import PipelineContext, RunMetadata, StageStatus
from vegapunk.orchestrator import PipelineOrchestrator
from vegapunk.records import PunkRecordStore
from vegapunk.registry import SatelliteRegistry, StageDefinition
from vegapunk.stages import _run_s5, _run_s7, build_satellite_registry
from run_pipeline import run_pipeline


def _stage(stage_id, dependencies=(), runner=None):
    return StageDefinition(
        stage_id=stage_id,
        responsibility=f"Test stage {stage_id}",
        dependencies=dependencies,
        runner=runner or (lambda context, inputs: {}),
    )


def test_registry_discovers_seven_satellites_in_dependency_order():
    registry = build_satellite_registry()

    stages = registry.discover()

    assert [stage.stage_id for stage in stages] == [
        "S1", "S2", "S3", "S7", "S4", "S5", "S6"
    ]
    assert stages[2].dependencies == ("S1", "S2")
    assert stages[4].dependencies == ("S3", "S7")
    assert stages[6].dependencies == ("S1", "S4")


def test_registry_rejects_missing_satellites_and_invalid_dependencies():
    incomplete = SatelliteRegistry(expected_stage_ids=("S1", "S2"))
    incomplete.register(_stage("S1"))
    with pytest.raises(ValueError, match="missing: S2"):
        incomplete.validate()

    invalid = SatelliteRegistry(expected_stage_ids=None)
    invalid.register(_stage("S1", dependencies=("MISSING",)))
    with pytest.raises(ValueError, match="invalid dependencies"):
        invalid.validate()


def test_registry_detects_dependency_cycles():
    registry = SatelliteRegistry(expected_stage_ids=None)
    registry.register(_stage("A", dependencies=("B",)))
    registry.register(_stage("B", dependencies=("A",)))

    with pytest.raises(ValueError, match="cycle"):
        registry.validate()


def test_dry_run_executes_all_stages_without_touching_portfolio_state(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    from vegapunk.config import DEFAULT_CONFIG_PATH

    def deny_network(*args, **kwargs):
        raise AssertionError("Dry-run attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    store = PunkRecordStore(tmp_path / "records" / "runs.sqlite3")
    summary = run_pipeline(
        run_date="2026-12-20",
        dry_run=True,
        config_path=DEFAULT_CONFIG_PATH,
        record_store=store,
    )

    assert summary.status == "SIMULATED"
    assert summary.to_dict()["status"] == "SIMULATED"
    assert summary.metadata.dry_run is True
    assert [stage.status for stage in summary.stages] == [
        StageStatus.SIMULATED
    ] * 7
    assert [stage.stage_id for stage in summary.stages] == [
        "S1", "S2", "S3", "S7", "S4", "S5", "S6"
    ]
    assert (
        summary.stages[-1].output["execution"]["portfolio_state_modified"] is False
    )
    assert not (tmp_path / "data" / "trades" / "portfolio_state.json").exists(), (
        "Dry-run must not create or modify PaperTrader portfolio state"
    )
    assert not (tmp_path / "models").exists(), (
        "Dry-run must not create or modify model files"
    )


def test_individual_stage_runs_dependencies_and_skips_unrelated_stages(tmp_path):
    summary = PipelineOrchestrator(
        registry=build_satellite_registry(),
        config=load_config(),
        record_store=PunkRecordStore(tmp_path / "runs.sqlite3"),
    ).run("2026-12-20", dry_run=True, stage_id="S3")

    assert [result.status for result in summary.stages] == [
        StageStatus.SIMULATED,
        StageStatus.SIMULATED,
        StageStatus.SIMULATED,
        StageStatus.SKIPPED,
        StageStatus.SKIPPED,
        StageStatus.SKIPPED,
        StageStatus.SKIPPED,
    ]


def test_failed_stage_is_recorded_and_blocks_only_its_dependents(tmp_path):
    def fail(context: PipelineContext, inputs):
        raise RuntimeError("controlled failure")

    independent_called = []
    registry = SatelliteRegistry(expected_stage_ids=None)
    registry.register(_stage("A", runner=fail))
    registry.register(_stage("B", dependencies=("A",)))
    registry.register(
        _stage("C", runner=lambda context, inputs: independent_called.append(True) or {})
    )

    summary = PipelineOrchestrator(
        registry=registry,
        config=load_config(),
        record_store=PunkRecordStore(tmp_path / "runs.sqlite3"),
    ).run("2026-12-20", dry_run=True)

    assert [result.status for result in summary.stages] == [
        StageStatus.FAILED,
        StageStatus.BLOCKED,
        StageStatus.SIMULATED,
    ]
    assert summary.status == "FAILED"
    assert summary.stages[0].error == "RuntimeError: controlled failure"
    assert "A" in summary.stages[1].error
    assert independent_called == [True]
    with sqlite3.connect(tmp_path / "runs.sqlite3") as connection:
        recorded = connection.execute(
            "SELECT stage_id, status FROM stage_runs ORDER BY rowid"
        ).fetchall()
    assert recorded == [
        ("A", "FAILED"),
        ("B", "BLOCKED"),
        ("C", "SIMULATED"),
    ]


def _production_context(tmp_path, dry_run=False):
    return PipelineContext(
        config={"paths": {"models_incumbent": str(tmp_path / "incumbent")}},
        metadata=RunMetadata(
            run_id="test-run",
            run_date="2026-12-20",
            started_at="2026-12-20T00:00:00+00:00",
            dry_run=dry_run,
        ),
        dry_run=dry_run,
    )


def test_s7_missing_model_fails_without_training_or_model_changes(
    tmp_path, monkeypatch
):
    from satellites.s7_regime import regime_detector

    model_dir = tmp_path / "incumbent"
    model_dir.mkdir()
    marker = model_dir / "approved.txt"
    marker.write_text("unchanged", encoding="utf-8")

    def fail_if_training():
        raise AssertionError("S7 must not train a model during pipeline execution")

    monkeypatch.setattr(regime_detector, "train_and_save", fail_if_training)

    with pytest.raises(FileNotFoundError, match="Train and approve an HMM model"):
        _run_s7(_production_context(tmp_path), {})

    assert marker.read_text(encoding="utf-8") == "unchanged"
    assert not (model_dir / "hmm_model.pkl").exists()


def test_s5_records_successful_retraining(monkeypatch, tmp_path):
    from satellites.s5_retraining import monitor

    monitoring = {"retrain_triggered": True, "accuracy": {"accuracy": 0.6}}
    monkeypatch.setattr(monitor, "run_monitoring", lambda: monitoring)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stderr=""),
    )

    result = _run_s5(_production_context(tmp_path), {})

    assert result["monitoring"] is monitoring
    assert result["retraining"] == {
        "requested": True,
        "attempted": True,
        "succeeded": True,
        "error": None,
    }


def test_s5_reports_failed_retraining(monkeypatch, tmp_path):
    from satellites.s5_retraining import monitor

    monitoring = {"retrain_triggered": True}
    monkeypatch.setattr(monitor, "run_monitoring", lambda: monitoring)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stderr="model training failed"
        ),
    )

    result = _run_s5(_production_context(tmp_path), {})

    assert result["monitoring"] is monitoring
    assert result["retraining"] == {
        "requested": True,
        "attempted": True,
        "succeeded": False,
        "error": "model training failed",
    }


def test_s5_reports_retraining_timeout(monkeypatch, tmp_path):
    from satellites.s5_retraining import monitor

    monitoring = {"retrain_triggered": True}
    monkeypatch.setattr(monitor, "run_monitoring", lambda: monitoring)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="retrain", timeout=300)

    monkeypatch.setattr(subprocess, "run", timeout)

    result = _run_s5(_production_context(tmp_path), {})

    assert result["monitoring"] is monitoring
    assert result["retraining"]["requested"] is True
    assert result["retraining"]["attempted"] is True
    assert result["retraining"]["succeeded"] is False
    assert "timed out after 300 seconds" in result["retraining"]["error"]
