from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Protocol


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class StageStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    SIMULATED = "SIMULATED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    SKIPPED = "SKIPPED"


@dataclass
class RunMetadata:
    run_id: str
    run_date: str
    started_at: str
    dry_run: bool
    completed_at: str | None = None


@dataclass
class StageResult:
    stage_id: str
    status: StageStatus
    started_at: str
    completed_at: str
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "status": self.status.value,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


@dataclass
class PipelineContext:
    config: dict[str, Any]
    metadata: RunMetadata
    dry_run: bool
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_results: dict[str, StageResult] = field(default_factory=dict)


class PipelineStage(Protocol):
    stage_id: str
    responsibility: str
    dependencies: tuple[str, ...]

    def run(
        self,
        context: PipelineContext,
        inputs: Mapping[str, dict[str, Any]],
    ) -> dict[str, Any]: ...


@dataclass
class PipelineSummary:
    metadata: RunMetadata
    status: str
    stages: list[StageResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.metadata.run_id,
            "run_date": self.metadata.run_date,
            "dry_run": self.metadata.dry_run,
            "status": self.status,
            "started_at": self.metadata.started_at,
            "completed_at": self.metadata.completed_at,
            "stages": [stage.to_dict() for stage in self.stages],
        }
