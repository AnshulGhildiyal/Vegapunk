from __future__ import annotations

from datetime import date
from uuid import uuid4

from loguru import logger

from vegapunk.contracts import (
    PipelineContext,
    PipelineSummary,
    RunMetadata,
    StageResult,
    StageStatus,
    utc_timestamp,
)
from vegapunk.records import PunkRecordStore
from vegapunk.registry import SatelliteRegistry


class PipelineOrchestrator:
    def __init__(
        self,
        registry: SatelliteRegistry,
        config: dict,
        record_store: PunkRecordStore,
    ):
        self.registry = registry
        self.config = config
        self.record_store = record_store

    def run(
        self,
        run_date: date | str,
        dry_run: bool = False,
        stage_id: str | None = None,
    ) -> PipelineSummary:
        run_date_string = run_date.isoformat() if isinstance(run_date, date) else run_date
        date.fromisoformat(run_date_string)
        stages = self.registry.discover()
        selected_stage_ids = self._selected_stage_ids(stages, stage_id)
        started_at = utc_timestamp()
        metadata = RunMetadata(
            run_id=str(uuid4()),
            run_date=run_date_string,
            started_at=started_at,
            dry_run=dry_run,
        )
        context = PipelineContext(
            config=self.config,
            metadata=metadata,
            dry_run=dry_run,
        )
        results: list[StageResult] = []

        logger.info(
            f"Pipeline {metadata.run_id} started for {run_date_string} "
            f"(dry_run={dry_run})"
        )

        for stage in stages:
            stage_started_at = utc_timestamp()
            if stage.stage_id not in selected_stage_ids:
                result = StageResult(
                    stage_id=stage.stage_id,
                    status=StageStatus.SKIPPED,
                    started_at=stage_started_at,
                    completed_at=utc_timestamp(),
                    error="Not selected for this run",
                )
                context.stage_results[stage.stage_id] = result
                results.append(result)
                continue

            failed_dependencies = [
                dependency
                for dependency in stage.dependencies
                if context.stage_results[dependency].status
                not in (StageStatus.SUCCEEDED, StageStatus.SIMULATED)
            ]
            if failed_dependencies:
                result = StageResult(
                    stage_id=stage.stage_id,
                    status=StageStatus.BLOCKED,
                    started_at=stage_started_at,
                    completed_at=utc_timestamp(),
                    error=(
                        "Blocked by unsuccessful dependencies: "
                        + ", ".join(failed_dependencies)
                    ),
                )
                logger.warning(
                    f"Run {metadata.run_id}: {stage.stage_id} blocked "
                    f"by {', '.join(failed_dependencies)}"
                )
            else:
                inputs = {
                    dependency: context.artifacts[dependency]
                    for dependency in stage.dependencies
                }
                logger.info(f"Run {metadata.run_id}: starting {stage.stage_id}")
                try:
                    output = stage.run(context, inputs)
                    if not isinstance(output, dict):
                        raise TypeError(
                            f"{stage.stage_id} returned "
                            f"{type(output).__name__}; expected dict output"
                        )
                    result = StageResult(
                        stage_id=stage.stage_id,
                        status=(
                            StageStatus.SIMULATED
                            if context.dry_run
                            else StageStatus.SUCCEEDED
                        ),
                        started_at=stage_started_at,
                        completed_at=utc_timestamp(),
                        output=output,
                    )
                    context.artifacts[stage.stage_id] = output
                    logger.info(
                        f"Run {metadata.run_id}: {stage.stage_id} "
                        f"{result.status.value.lower()}"
                    )
                except Exception as exc:
                    logger.exception(
                        f"Run {metadata.run_id}: {stage.stage_id} failed: {exc}"
                    )
                    result = StageResult(
                        stage_id=stage.stage_id,
                        status=StageStatus.FAILED,
                        started_at=stage_started_at,
                        completed_at=utc_timestamp(),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    context.artifacts[stage.stage_id] = {}

            context.stage_results[stage.stage_id] = result
            results.append(result)

        metadata.completed_at = utc_timestamp()
        if any(
            result.status in (StageStatus.FAILED, StageStatus.BLOCKED)
            for result in results
        ):
            status = "FAILED"
        else:
            status = "SIMULATED" if dry_run else "SUCCEEDED"
        summary = PipelineSummary(metadata=metadata, status=status, stages=results)
        self.record_store.record_run(summary)
        logger.info(
            f"Pipeline {metadata.run_id} finished with status {status}"
        )
        return summary

    @staticmethod
    def _selected_stage_ids(stages, requested_stage_id: str | None) -> set[str]:
        if requested_stage_id is None:
            return {stage.stage_id for stage in stages}

        by_id = {stage.stage_id: stage for stage in stages}
        if requested_stage_id not in by_id:
            raise ValueError(f"Unknown satellite stage: {requested_stage_id}")

        selected = set()
        pending = [requested_stage_id]
        while pending:
            stage_id = pending.pop()
            if stage_id in selected:
                continue
            selected.add(stage_id)
            pending.extend(by_id[stage_id].dependencies)
        return selected
