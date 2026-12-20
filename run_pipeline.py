import argparse
import json
from datetime import date
from pathlib import Path

from vegapunk.config import load_config
from vegapunk.orchestrator import PipelineOrchestrator
from vegapunk.records import PunkRecordStore
from vegapunk.registry import SATELLITE_IDS
from vegapunk.stages import build_satellite_registry


def run_pipeline(
    run_date: str | None = None,
    dry_run: bool = False,
    stage_id: str | None = None,
    config_path: str | Path | None = None,
    record_store: PunkRecordStore | None = None,
):
    config = load_config(config_path)
    if record_store is None:
        records_dir = Path(config["paths"]["data_trades"]).parent / "records"
        record_store = PunkRecordStore(records_dir / "punk_records.sqlite3")

    orchestrator = PipelineOrchestrator(
        registry=build_satellite_registry(),
        config=config,
        record_store=record_store,
    )
    return orchestrator.run(
        run_date or date.today(),
        dry_run=dry_run,
        stage_id=stage_id,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Vegapunk pipeline")
    parser.add_argument(
        "run_date",
        nargs="?",
        help="Pipeline date in YYYY-MM-DD format (defaults to today)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all stages with deterministic in-memory inputs and no satellite I/O",
    )
    parser.add_argument(
        "--stage",
        choices=SATELLITE_IDS,
        help="Run one satellite and its required dependencies",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (defaults to the repository configuration)",
    )
    args = parser.parse_args()

    summary = run_pipeline(
        run_date=args.run_date,
        dry_run=args.dry_run,
        stage_id=args.stage,
        config_path=args.config,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0 if summary.status == "SUCCEEDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
