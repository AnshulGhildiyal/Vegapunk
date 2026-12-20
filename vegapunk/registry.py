from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Any

from vegapunk.contracts import PipelineContext


StageRunner = Callable[
    [PipelineContext, Mapping[str, dict[str, Any]]],
    dict[str, Any],
]

SATELLITE_IDS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")


@dataclass(frozen=True)
class StageDefinition:
    stage_id: str
    responsibility: str
    dependencies: tuple[str, ...]
    runner: StageRunner

    def run(
        self,
        context: PipelineContext,
        inputs: Mapping[str, dict[str, Any]],
    ) -> dict[str, Any]:
        return self.runner(context, inputs)


class SatelliteRegistry:
    def __init__(self, expected_stage_ids: tuple[str, ...] | None = SATELLITE_IDS):
        self.expected_stage_ids = expected_stage_ids
        self._stages: dict[str, StageDefinition] = {}

    def register(self, stage: StageDefinition) -> None:
        if not stage.stage_id or stage.stage_id in self._stages:
            raise ValueError(f"Missing or duplicate satellite registration: {stage.stage_id!r}")
        self._stages[stage.stage_id] = stage

    def validate(self) -> None:
        if self.expected_stage_ids is not None:
            expected = set(self.expected_stage_ids)
            actual = set(self._stages)
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            if missing or unexpected:
                details = []
                if missing:
                    details.append(f"missing: {', '.join(missing)}")
                if unexpected:
                    details.append(f"unexpected: {', '.join(unexpected)}")
                raise ValueError("Invalid satellite registry (" + "; ".join(details) + ")")

        for stage in self._stages.values():
            invalid_dependencies = [
                dependency
                for dependency in stage.dependencies
                if dependency not in self._stages or dependency == stage.stage_id
            ]
            if invalid_dependencies:
                raise ValueError(
                    f"{stage.stage_id} has invalid dependencies: "
                    f"{', '.join(invalid_dependencies)}"
                )

        self.execution_order()

    def execution_order(self) -> list[StageDefinition]:
        remaining = dict(self._stages)
        completed: set[str] = set()
        ordered: list[StageDefinition] = []

        while remaining:
            ready = next(
                (
                    stage_id
                    for stage_id, stage in remaining.items()
                    if set(stage.dependencies).issubset(completed)
                ),
                None,
            )
            if ready is None:
                raise ValueError("Satellite dependencies contain a cycle")
            ordered.append(remaining.pop(ready))
            completed.add(ready)

        return ordered

    def discover(self) -> tuple[StageDefinition, ...]:
        self.validate()
        return tuple(self.execution_order())
