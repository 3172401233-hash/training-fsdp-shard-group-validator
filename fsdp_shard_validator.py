#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FSDP shard group versioning, stale unshard detection and recovery drill.

This module is a deterministic, dependency-free validator/simulator for the
failure mode described in the task: a stable FSDP shard-group ID is reused
after members leave and rejoin, while shards and collective membership have
already been remapped.  A stale unshard can then assemble a tensor with the
right shape but the wrong content.

The runtime model binds every unshard ticket to ``(group_id, generation,
membership digest, parameter version, layout version, communicator id)``.
Old generations are fenced before a collective is allowed to run.  The drill
repeatedly kills members, reshuffles group order, reproduces the legacy wrong
assembly, and checks recovery time, throughput ratio and per-rank memory peak.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


DEADLINE_SECONDS = 30.0
MIN_THROUGHPUT_RATIO = 0.75
MAX_MEMORY_RATIO = 1.0
METADATA_BYTES = 256


class FSDPValidatorError(Exception):
    code = "fsdp_validator_error"

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConsistencyError(FSDPValidatorError):
    code = "consistency_error"


class StaleGroupGenerationError(ConsistencyError):
    code = "stale_group_generation"


class UnknownGroupGenerationError(ConsistencyError):
    code = "unknown_group_generation"


class ParameterVersionError(ConsistencyError):
    code = "parameter_version_mismatch"


class MembershipError(ConsistencyError):
    code = "collective_members_mismatch"


class ShardContentError(ConsistencyError):
    code = "shard_content_mismatch"


class ScenarioFormatError(FSDPValidatorError):
    code = "scenario_format_error"


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def checksum_values(values: Sequence[Any]) -> int:
    """Stable non-cryptographic checksum that does not depend on PYTHONHASHSEED."""
    checksum = 2166136261
    for value in values:
        token = str(value).encode("utf-8")
        for byte in token:
            checksum ^= byte
            checksum = (checksum * 16777619) & 0xFFFFFFFF
    return checksum


def membership_digest(members: Sequence[str]) -> str:
    payload = "\n".join(str(member) for member in members).encode("utf-8")
    return "m" + format(zlib.crc32(payload) & 0xFFFFFFFF, "08x")


def diff_positions(actual: Sequence[Any], expected: Sequence[Any]) -> List[int]:
    count = min(len(actual), len(expected))
    return [index for index in range(count) if actual[index] != expected[index]]


def rotate_left(values: Sequence[Any], shift: int) -> Tuple[Any, ...]:
    if not values:
        return ()
    shift = int(shift) % len(values)
    return tuple(values[shift:] + values[:shift])


def partition_bounds(numel: int, shard_count: int) -> Tuple[Tuple[int, int], ...]:
    if numel < 0:
        raise FSDPValidatorError("numel must be non-negative")
    if shard_count <= 0:
        raise FSDPValidatorError("shard_count must be positive")
    base, remainder = divmod(int(numel), int(shard_count))
    bounds: List[Tuple[int, int]] = []
    start = 0
    for index in range(shard_count):
        length = base + (1 if index < remainder else 0)
        end = start + length
        bounds.append((start, end))
        start = end
    return tuple(bounds)


@dataclass(frozen=True)
class GroupRef:
    group_id: str
    generation: int
    members: Tuple[str, ...]
    param_version: int
    layout_version: int
    numel: int
    membership_digest: str
    communicator_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_group_ref(
    group_id: str,
    generation: int,
    members: Sequence[str],
    param_version: int,
    layout_version: Optional[int] = None,
    numel: int = 0,
    communicator_id: Optional[str] = None,
) -> GroupRef:
    ordered_members = tuple(str(member) for member in members)
    if not group_id:
        raise FSDPValidatorError("group_id is required")
    if not ordered_members:
        raise FSDPValidatorError("group members must not be empty")
    if int(generation) < 0 or int(param_version) < 0:
        raise FSDPValidatorError("generation and param_version must be non-negative")
    layout = int(generation if layout_version is None else layout_version)
    return GroupRef(
        group_id=str(group_id),
        generation=int(generation),
        members=ordered_members,
        param_version=int(param_version),
        layout_version=layout,
        numel=int(numel),
        membership_digest=membership_digest(ordered_members),
        communicator_id=str(communicator_id or f"{group_id}:comm:{generation}"),
    )


@dataclass(frozen=True)
class ParameterSnapshot:
    name: str
    version: int
    values: Tuple[int, ...]
    checksum: int
    numel: int

    @classmethod
    def deterministic(
        cls,
        numel: int = 64,
        version: int = 1,
        seed: int = 20261209,
        name: str = "model.flat_param",
    ) -> "ParameterSnapshot":
        if numel <= 0:
            raise FSDPValidatorError("numel must be positive")
        values = tuple(
            (index * 1009 + int(version) * 7919 + int(seed) * 131) % 9973
            for index in range(int(numel))
        )
        return cls(
            name=str(name),
            version=int(version),
            values=values,
            checksum=checksum_values(values),
            numel=int(numel),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "numel": self.numel,
            "checksum": self.checksum,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class Shard:
    shard_id: str
    member: str
    shard_index: int
    start: int
    end: int
    values: Tuple[int, ...]
    checksum: int
    group_id: str
    generation: int
    layout_version: int
    param_version: int

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["values"] = list(self.values)
        return data


@dataclass(frozen=True)
class UnshardResult:
    ref: GroupRef
    values: Tuple[int, ...]
    checksum: int
    numel: int
    blocked_stale_calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.ref.to_dict(),
            "numel": self.numel,
            "checksum": self.checksum,
            "values": list(self.values),
            "blocked_stale_calls": self.blocked_stale_calls,
        }


@dataclass
class MemoryLedger:
    current_bytes: int = 0
    peak_bytes: int = 0
    allocations: Dict[str, int] = field(default_factory=dict)

    def allocate(self, name: str, size_bytes: int) -> None:
        size = int(size_bytes)
        if size < 0:
            raise FSDPValidatorError("memory allocation size must be non-negative")
        if name in self.allocations:
            raise FSDPValidatorError(f"memory region already allocated: {name}")
        self.allocations[name] = size
        self.current_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)

    def release(self, name: str) -> int:
        if name not in self.allocations:
            raise FSDPValidatorError(f"unknown memory region: {name}")
        size = self.allocations.pop(name)
        self.current_bytes -= size
        return size

    @contextmanager
    def region(self, name: str, size_bytes: int):
        self.allocate(name, size_bytes)
        try:
            yield self
        finally:
            if name in self.allocations:
                self.release(name)


def baseline_memory_peak_bytes(config: "DrillConfig") -> int:
    shard_elements = ceil_div(config.numel, config.world_size)
    shard_bytes = shard_elements * config.bytes_per_element
    full_parameter_bytes = config.numel * config.bytes_per_element
    ledger = MemoryLedger()
    ledger.allocate("parameter-shard", shard_bytes)
    ledger.allocate("gradient-shard", shard_bytes)
    ledger.allocate("optimizer-m", shard_bytes)
    ledger.allocate("optimizer-v", shard_bytes)
    with ledger.region("unshard-full-parameter", full_parameter_bytes):
        with ledger.region("collective-staging", shard_bytes):
            pass
    return ledger.peak_bytes


def recovery_memory_peak_bytes(config: "DrillConfig") -> int:
    shard_elements = ceil_div(config.numel, config.world_size)
    shard_bytes = shard_elements * config.bytes_per_element
    full_parameter_bytes = config.numel * config.bytes_per_element
    ledger = MemoryLedger()
    ledger.allocate("gradient-shard", shard_bytes)
    ledger.allocate("optimizer-m", shard_bytes)
    ledger.allocate("optimizer-v", shard_bytes)
    ledger.allocate("parameter-shard-old-slot", shard_bytes)
    ledger.release("parameter-shard-old-slot")
    ledger.allocate("parameter-shard-new-slot", shard_bytes)
    with ledger.region("unshard-full-parameter", full_parameter_bytes):
        with ledger.region("collective-staging", shard_bytes):
            pass
    return ledger.peak_bytes


@dataclass
class DrillConfig:
    world_size: int = 8
    numel: int = 64
    cycles: int = 16
    seed: int = 20261209
    deadline_seconds: float = DEADLINE_SECONDS
    min_throughput_ratio: float = MIN_THROUGHPUT_RATIO
    baseline_step_seconds: float = 0.10
    measurement_steps: int = 20
    post_recovery_steps: int = 10
    warmup_steps: int = 3
    recovery_warmup_factor: float = 0.18
    detection_seconds: float = 0.25
    fence_seconds: float = 0.02
    deregister_seconds: float = 0.10
    rejoin_handshake_seconds: float = 0.35
    rejoin_delay_min: float = 0.15
    rejoin_delay_max: float = 1.10
    generation_commit_seconds: float = 0.03
    reshard_seconds: float = 0.08
    barrier_seconds: float = 0.12
    verify_seconds: float = 0.04
    rebind_seconds: float = 0.02
    bytes_per_element: int = 4
    max_failures_per_cycle: int = 1

    def validate(self) -> None:
        positive_ints = {
            "world_size": self.world_size,
            "numel": self.numel,
            "cycles": self.cycles,
            "measurement_steps": self.measurement_steps,
            "post_recovery_steps": self.post_recovery_steps,
            "bytes_per_element": self.bytes_per_element,
            "max_failures_per_cycle": self.max_failures_per_cycle,
        }
        for name, value in positive_ints.items():
            if int(value) <= 0:
                raise FSDPValidatorError(f"{name} must be positive")
        if self.max_failures_per_cycle >= self.world_size:
            raise FSDPValidatorError("at least one member must remain available for reconfiguration")
        if self.numel < self.world_size:
            raise FSDPValidatorError("numel must be at least world_size so every member receives a shard")
        if self.deadline_seconds <= 0 or self.min_throughput_ratio <= 0:
            raise FSDPValidatorError("deadline and throughput threshold must be positive")
        if not 0 < self.min_throughput_ratio <= 1:
            raise FSDPValidatorError("min_throughput_ratio must be in (0, 1]")
        for name in [
            "baseline_step_seconds",
            "detection_seconds",
            "fence_seconds",
            "deregister_seconds",
            "rejoin_handshake_seconds",
            "rejoin_delay_min",
            "rejoin_delay_max",
            "generation_commit_seconds",
            "reshard_seconds",
            "barrier_seconds",
            "verify_seconds",
            "rebind_seconds",
        ]:
            if float(getattr(self, name)) < 0:
                raise FSDPValidatorError(f"{name} must be non-negative")
        if self.rejoin_delay_min > self.rejoin_delay_max:
            raise FSDPValidatorError("rejoin delay range is inverted")


def baseline_throughput_steps_per_second(config: DrillConfig) -> float:
    return float(config.measurement_steps) / (
        float(config.measurement_steps) * float(config.baseline_step_seconds)
    )


def recovered_throughput_steps_per_second(config: DrillConfig) -> float:
    total_seconds = 0.0
    warmup_steps = max(1, int(config.warmup_steps))
    for step_index in range(int(config.post_recovery_steps)):
        if step_index < config.warmup_steps:
            decay = max(0.0, (warmup_steps - step_index) / float(warmup_steps))
            overhead = float(config.recovery_warmup_factor) * decay
        else:
            overhead = 0.0
        total_seconds += float(config.baseline_step_seconds) * (1.0 + overhead)
    return float(config.post_recovery_steps) / total_seconds


def build_shards(parameter: ParameterSnapshot, ref: GroupRef) -> Dict[str, Shard]:
    bounds = partition_bounds(parameter.numel, len(ref.members))
    if ref.numel and ref.numel != parameter.numel:
        raise ParameterVersionError(
            "group numel does not match parameter snapshot",
            {"group_numel": ref.numel, "parameter_numel": parameter.numel},
        )
    shards: Dict[str, Shard] = {}
    for index, member in enumerate(ref.members):
        start, end = bounds[index]
        values = tuple(parameter.values[start:end])
        shard = Shard(
            shard_id=f"{ref.group_id}:g{ref.generation}:s{index}",
            member=member,
            shard_index=index,
            start=start,
            end=end,
            values=values,
            checksum=checksum_values(values),
            group_id=ref.group_id,
            generation=ref.generation,
            layout_version=ref.layout_version,
            param_version=ref.param_version,
        )
        shards[member] = shard
    return shards


def assemble_shards_in_member_order(
    shards: Mapping[str, Shard], members: Sequence[str]
) -> Tuple[int, ...]:
    values: List[int] = []
    for member in members:
        if member not in shards:
            raise FSDPValidatorError(f"missing shard for member {member!r}")
        values.extend(shards[member].values)
    return tuple(values)


def reproduce_legacy_stale_unshard(
    parameter: ParameterSnapshot,
    stale_ref: GroupRef,
    current_shards: Mapping[str, Shard],
) -> Dict[str, Any]:
    assembled = assemble_shards_in_member_order(current_shards, stale_ref.members)
    mismatches = diff_positions(assembled, parameter.values)
    return {
        "group_id": stale_ref.group_id,
        "used_generation": stale_ref.generation,
        "member_order": list(stale_ref.members),
        "shape": len(assembled),
        "expected_shape": len(parameter.values),
        "shape_correct": len(assembled) == len(parameter.values),
        "assembled_checksum": checksum_values(assembled),
        "expected_checksum": parameter.checksum,
        "mismatch_positions": mismatches,
        "mismatch_count": len(mismatches),
        "wrong_content": bool(mismatches),
        "assembled_values": list(assembled),
    }


class VersionedGroupRegistry:
    def __init__(self, group_id: str):
        self.group_id = str(group_id)
        self._records: Dict[int, Tuple[GroupRef, Dict[str, Shard]]] = {}
        self._tombstones: Dict[int, Dict[str, Any]] = {}
        self.current_generation: Optional[int] = None

    def register(self, ref: GroupRef, shards: Mapping[str, Shard]) -> GroupRef:
        if ref.group_id != self.group_id:
            raise FSDPValidatorError("group id does not match registry")
        if ref.generation in self._records or ref.generation in self._tombstones:
            raise FSDPValidatorError(f"generation already registered: {ref.generation}")
        self._records[ref.generation] = (ref, dict(shards))
        if self.current_generation is None or ref.generation > self.current_generation:
            self.current_generation = ref.generation
        return ref

    def current_ref(self) -> GroupRef:
        if self.current_generation is None:
            raise UnknownGroupGenerationError(f"group {self.group_id} has no generation")
        return self._records[self.current_generation][0]

    def current_shards(self) -> Dict[str, Shard]:
        if self.current_generation is None:
            raise UnknownGroupGenerationError(f"group {self.group_id} has no generation")
        return self._records[self.current_generation][1]

    def record(self, generation: int) -> Tuple[GroupRef, Dict[str, Shard]]:
        if generation in self._tombstones:
            raise StaleGroupGenerationError(
                f"generation {generation} has been retired",
                {"group_id": self.group_id, "generation": generation},
            )
        if generation not in self._records:
            raise UnknownGroupGenerationError(
                f"unknown generation {generation}",
                {"group_id": self.group_id, "generation": generation},
            )
        return self._records[generation]

    def require_current(self, ref: GroupRef) -> Tuple[GroupRef, Dict[str, Shard]]:
        record_ref, shards = self.record(ref.generation)
        if ref != record_ref:
            raise ConsistencyError(
                "group reference metadata does not match registered generation",
                {"group_id": ref.group_id, "generation": ref.generation},
            )
        if ref.generation != self.current_generation:
            raise StaleGroupGenerationError(
                f"stale group generation {ref.generation}; current is {self.current_generation}",
                {
                    "group_id": self.group_id,
                    "stale_generation": ref.generation,
                    "current_generation": self.current_generation,
                },
            )
        return record_ref, shards

    def retire_before(self, generation: int) -> List[int]:
        retired = []
        for old_generation in sorted(self._records):
            if old_generation >= int(generation):
                continue
            ref, _shards = self._records.pop(old_generation)
            self._tombstones[old_generation] = {
                "group_id": ref.group_id,
                "generation": ref.generation,
                "membership_digest": ref.membership_digest,
                "param_version": ref.param_version,
                "layout_version": ref.layout_version,
                "communicator_id": ref.communicator_id,
            }
            retired.append(old_generation)
        return retired


def check_unshard_ticket(
    ref: GroupRef,
    shards: Mapping[str, Shard],
    expected_parameter: Optional[ParameterSnapshot] = None,
    participant_reports: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Tuple[str, str]]:
    problems: List[Tuple[str, str]] = []
    if ref.membership_digest != membership_digest(ref.members):
        problems.append(("membership-digest", "membership digest does not match ordered members"))
    bounds = partition_bounds(ref.numel, len(ref.members)) if ref.numel else None
    for index, member in enumerate(ref.members):
        shard = shards.get(member)
        if shard is None:
            problems.append(("missing-shard", f"missing shard for {member}"))
            continue
        expected_start, expected_end = bounds[index] if bounds else (shard.start, shard.end)
        field_checks = [
            ("generation", shard.generation, ref.generation),
            ("layout-version", shard.layout_version, ref.layout_version),
            ("param-version", shard.param_version, ref.param_version),
            ("member", shard.member, member),
            ("shard-index", shard.shard_index, index),
            ("start", shard.start, expected_start),
            ("end", shard.end, expected_end),
            ("value-length", len(shard.values), expected_end - expected_start),
            ("checksum", shard.checksum, checksum_values(shard.values)),
            ("group-id", shard.group_id, ref.group_id),
        ]
        for name, actual, expected in field_checks:
            if actual != expected:
                problems.append((f"shard-{name}", f"{member}: {actual!r} != {expected!r}"))
    if expected_parameter is not None and expected_parameter.version != ref.param_version:
        problems.append(
            ("parameter-version", f"ticket {ref.param_version} != parameter {expected_parameter.version}")
        )
    for report_index, report in enumerate(participant_reports or []):
        canonical = {
            "group_id": ref.group_id,
            "generation": ref.generation,
            "communicator_id": ref.communicator_id,
            "members": list(ref.members),
            "param_version": ref.param_version,
            "layout_version": ref.layout_version,
            "membership_digest": ref.membership_digest,
        }
        for key, expected in canonical.items():
            if key not in report:
                continue
            actual_value = report[key]
            compare_expected = expected
            if key == "members":
                actual_value = tuple(actual_value)
                compare_expected = tuple(expected)
            if actual_value != compare_expected:
                problems.append(
                    (
                        "participant-membership",
                        f"report {report_index} {key}: {actual_value!r} != {compare_expected!r}",
                    )
                )
    return problems


def safe_unshard(
    registry: VersionedGroupRegistry,
    ref: GroupRef,
    expected_parameter: Optional[ParameterSnapshot] = None,
    participant_reports: Optional[Sequence[Mapping[str, Any]]] = None,
) -> UnshardResult:
    record_ref, shards = registry.require_current(ref)
    problems = check_unshard_ticket(record_ref, shards, expected_parameter, participant_reports)
    if problems:
        raise ConsistencyError("unshard ticket failed version/membership validation", {"problems": problems})
    values = assemble_shards_in_member_order(shards, record_ref.members)
    if record_ref.numel and len(values) != record_ref.numel:
        raise ShardContentError(
            "assembled shape does not match group numel",
            {"actual": len(values), "expected": record_ref.numel},
        )
    if expected_parameter is not None and values != expected_parameter.values:
        positions = diff_positions(values, expected_parameter.values)
        raise ShardContentError(
            "assembled parameter content does not match committed parameter version",
            {"mismatch_positions": positions[:64], "mismatch_count": len(positions)},
        )
    return UnshardResult(
        ref=record_ref,
        values=values,
        checksum=checksum_values(values),
        numel=len(values),
    )


@dataclass
class Violation:
    code: str
    severity: str
    message: str
    event_index: Optional[int] = None
    group_id: Optional[str] = None
    generation: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryAction:
    action: str
    target: str
    reason: str
    order: int
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisReport:
    ok: bool
    violations: List[Violation]
    actions: List[RecoveryAction]
    group_states: Dict[str, Any]
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [item.to_dict() for item in self.violations],
            "recovery_actions": [item.to_dict() for item in self.actions],
            "group_states": self.group_states,
            "summary": self.summary,
        }


@dataclass
class TimelineEvent:
    type: str
    at: float = 0.0
    data: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "TimelineEvent":
        if not isinstance(obj, Mapping):
            raise ScenarioFormatError("each event must be an object")
        event_type = str(obj.get("type") or obj.get("event") or "").strip()
        if not event_type:
            raise ScenarioFormatError("event is missing type")
        at_value = obj.get("at", obj.get("timestamp", obj.get("time", 0.0)))
        data = {
            key: value
            for key, value in obj.items()
            if key not in {"type", "event", "at", "timestamp", "time"}
        }
        return cls(type=event_type, at=float(at_value or 0.0), data=dict(data))


@dataclass
class Scenario:
    name: str = "fsdp-shard-scenario"
    numel: int = 64
    param_version: int = 1
    values: Optional[Tuple[int, ...]] = None
    events: List[TimelineEvent] = field(default_factory=list)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "Scenario":
        if not isinstance(obj, Mapping):
            raise ScenarioFormatError("scenario must be a JSON object")
        parameter = obj.get("parameter") or {}
        if not isinstance(parameter, Mapping):
            raise ScenarioFormatError("parameter must be an object")
        values = obj.get("values") or parameter.get("values")
        if values is not None:
            values = tuple(int(value) for value in values)
        numel = int(obj.get("numel") or parameter.get("numel") or (len(values) if values else 64))
        version = int(obj.get("param_version") or parameter.get("version") or 1)
        raw_events = obj.get("events") or []
        if not isinstance(raw_events, list):
            raise ScenarioFormatError("events must be a list")
        return cls(
            name=str(obj.get("name") or obj.get("title") or "fsdp-shard-scenario"),
            numel=numel,
            param_version=version,
            values=values,
            events=[TimelineEvent.from_dict(event) for event in raw_events],
        )


def load_scenario_file(path: str) -> Scenario:
    if path == "-":
        obj = json.loads(sys.stdin.read())
    else:
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
    return Scenario.from_dict(obj)


class FSDPShardValidator:
    """Replay a declarative timeline and verify version/membership consistency."""

    def analyze(self, scenario: Scenario | Mapping[str, Any]) -> AnalysisReport:
        if isinstance(scenario, Mapping):
            scenario = Scenario.from_dict(scenario)
        if not isinstance(scenario, Scenario):
            raise ScenarioFormatError("unsupported scenario input")
        return self._analyze_scenario(scenario)

    def _analyze_scenario(self, scenario: Scenario) -> AnalysisReport:
        expected_parameter = (
            ParameterSnapshot(
                name="scenario.parameter",
                version=scenario.param_version,
                values=scenario.values,
                checksum=checksum_values(scenario.values),
                numel=len(scenario.values) if scenario.values else scenario.numel,
            )
            if scenario.values is not None
            else ParameterSnapshot.deterministic(
                numel=scenario.numel,
                version=scenario.param_version,
                seed=17,
                name="scenario.parameter",
            )
        )
        groups: Dict[str, Dict[int, Dict[str, Any]]] = {}
        current_generation: Dict[str, int] = {}
        member_status: Dict[Tuple[str, str], str] = {}
        violations: List[Violation] = []
        actions: List[RecoveryAction] = []
        action_keys: set = set()
        healthy_unshards = 0
        stale_unshards = 0

        def add_violation(
            code: str,
            message: str,
            event_index: Optional[int] = None,
            group_id: Optional[str] = None,
            generation: Optional[int] = None,
            severity: str = "critical",
            **details: Any,
        ) -> None:
            violations.append(
                Violation(code, severity, message, event_index, group_id, generation, details)
            )

        def add_action(action: str, target: str, reason: str, **details: Any) -> None:
            key = (action, target)
            if key in action_keys:
                return
            action_keys.add(key)
            actions.append(
                RecoveryAction(action, target, reason, len(actions) + 1, details)
            )

        def register_group(event: TimelineEvent, index: int) -> Optional[str]:
            data = event.data
            group_id = str(data.get("group_id") or data.get("group") or "").strip()
            if not group_id:
                add_violation("missing_group_id", "group event lacks group_id", index)
                add_action("BIND_GROUP_IDENTITY", "unknown-group", "unshard identity must include group id")
                return None
            generation = int(data.get("generation", data.get("group_generation", 0)))
            members = tuple(str(member) for member in (data.get("members") or data.get("member_order") or []))
            if not members:
                add_violation("empty_group_members", f"group {group_id} generation {generation} has no members", index, group_id, generation)
                return group_id
            param_version = int(data.get("param_version", scenario.param_version))
            layout_version = int(data.get("layout_version", generation))
            numel = int(data.get("numel", scenario.numel))
            communicator_id = str(data.get("communicator_id") or f"{group_id}:comm:{generation}")
            digest = str(data.get("membership_digest") or membership_digest(members))
            manifest = {
                "group_id": group_id,
                "generation": generation,
                "members": members,
                "param_version": param_version,
                "layout_version": layout_version,
                "numel": numel,
                "membership_digest": digest,
                "communicator_id": communicator_id,
            }
            groups.setdefault(group_id, {})
            if generation in groups[group_id] and groups[group_id][generation] != manifest:
                add_violation(
                    "group_generation_conflict",
                    f"{group_id} generation {generation} was registered with different metadata",
                    index,
                    group_id,
                    generation,
                )
            groups[group_id][generation] = manifest
            if group_id not in current_generation or generation >= current_generation[group_id]:
                current_generation[group_id] = generation
            return group_id

        def check_reports(
            reports: Sequence[Mapping[str, Any]],
            manifest: Mapping[str, Any],
            index: int,
            group_id: str,
            generation: int,
        ) -> None:
            canonical_keys = ("group_id", "generation", "communicator_id", "param_version", "layout_version", "membership_digest")
            for report_index, report in enumerate(reports):
                if not isinstance(report, Mapping):
                    add_violation("participant_report_invalid", "collective participant report is not an object", index, group_id, generation)
                    continue
                for key in canonical_keys:
                    if key in report and report[key] != manifest[key]:
                        add_violation(
                            "collective_members_mismatch",
                            f"participant {report_index} disagrees on {key}",
                            index,
                            group_id,
                            generation,
                            report=dict(report),
                            expected=manifest[key],
                        )
                if "members" in report and tuple(report["members"]) != tuple(manifest["members"]):
                    add_violation(
                        "collective_members_mismatch",
                        f"participant {report_index} member order differs",
                        index,
                        group_id,
                        generation,
                        actual=list(report["members"]),
                        expected=list(manifest["members"]),
                    )

        for index, event in enumerate(scenario.events):
            event_type = event.type
            data = event.data
            if event_type in {"parameter_init", "parameter_snapshot"}:
                if "version" in data:
                    scenario.param_version = int(data["version"])
                if "values" in data and data["values"] is not None:
                    scenario.values = tuple(int(value) for value in data["values"])
                    expected_parameter = ParameterSnapshot(
                        "scenario.parameter",
                        scenario.param_version,
                        scenario.values,
                        checksum_values(scenario.values),
                        len(scenario.values),
                    )
                    expected_values = scenario.values
                continue
            if event_type in {"group_init", "group_register", "group_reconfigure", "group_create"}:
                register_group(event, index)
                continue
            if event_type == "shard_assign":
                group_id = str(data.get("group_id") or "")
                generation = int(data.get("generation", 0))
                member = str(data.get("member") or data.get("rank") or "")
                member_status[(group_id, member)] = "assigned"
                continue
            if event_type in {"member_fail", "rank_fail", "worker_terminate"}:
                group_id = str(data.get("group_id") or "")
                member = str(data.get("member") or data.get("rank") or data.get("worker") or "")
                member_status[(group_id, member)] = "failed"
                add_action(
                    "DEREGISTER_FAILED_MEMBER",
                    f"{group_id}:{member}",
                    "terminated member must leave the collective and its old shard generation must be fenced",
                    event_index=index,
                )
                continue
            if event_type in {"member_rejoin", "rank_rejoin", "worker_rejoin"}:
                group_id = str(data.get("group_id") or "")
                member = str(data.get("member") or data.get("rank") or data.get("worker") or "")
                member_status[(group_id, member)] = "rejoined"
                add_action(
                    "REJOIN_AND_RESHARD",
                    f"{group_id}:{member}",
                    "rejoined member must receive a shard from the new group generation",
                    event_index=index,
                )
                continue
            if event_type in {"unshard", "unshard_attempt", "all_gather", "allgather"}:
                before_violation_count = len(violations)
                group_id = str(data.get("group_id") or data.get("group") or "").strip()
                if not group_id:
                    add_violation("missing_group_id", "unshard event lacks group_id", index)
                    add_action("BIND_GROUP_IDENTITY", "unshard", "unshard must carry a versioned group reference")
                    continue
                if group_id not in groups:
                    add_violation("unknown_group_id", f"unshard references unknown group {group_id}", index, group_id)
                    add_action("REGISTER_VERSIONED_GROUP", group_id, "register current generation before unshard")
                    continue
                current_generation_value = current_generation[group_id]
                requested_raw = data.get("generation", data.get("group_generation"))
                requested_generation = None if requested_raw is None else int(requested_raw)
                is_stale = requested_generation is None or requested_generation != current_generation_value
                manifest = groups[group_id].get(
                    requested_generation if requested_generation in groups[group_id] else current_generation_value
                )
                if requested_generation is None:
                    stale_unshards += 1
                    add_violation(
                        "stale_group_id_without_generation",
                        f"unshard on {group_id} used only the stable group ID after reconfiguration",
                        index,
                        group_id,
                        current_generation_value,
                        current_generation=current_generation_value,
                    )
                    add_action("FENCE_STALE_GROUP_HANDLE", group_id, "stable group ID must not enter unshard without epoch")
                    add_action("REBIND_FSDP_HANDLE", group_id, "rebind the FSDP parameter to the current GroupRef")
                elif requested_generation not in groups[group_id]:
                    stale_unshards += 1
                    add_violation(
                        "unknown_group_generation",
                        f"unshard references unknown generation {requested_generation}",
                        index,
                        group_id,
                        requested_generation,
                        current_generation=current_generation_value,
                    )
                    add_action("FENCE_STALE_GROUP_HANDLE", group_id, "unknown generation must fail closed")
                    add_action("REBUILD_GROUP_GENERATION", group_id, "create and publish a new versioned group")
                elif requested_generation != current_generation_value:
                    stale_unshards += 1
                    add_violation(
                        "stale_group_generation",
                        f"old generation {requested_generation} entered unshard; current is {current_generation_value}",
                        index,
                        group_id,
                        requested_generation,
                        current_generation=current_generation_value,
                    )
                    add_action("FENCE_STALE_GROUP_HANDLE", group_id, "old communicator/handle must be fenced before collective")
                    add_action("REBIND_FSDP_HANDLE", group_id, "use the new generation's GroupRef and communicator")
                event_param_version = data.get("param_version")
                if event_param_version is not None and manifest and int(event_param_version) != int(manifest["param_version"]):
                    add_violation(
                        "parameter_version_mismatch",
                        "unshard ticket parameter version differs from group generation",
                        index,
                        group_id,
                        requested_generation,
                        actual=int(event_param_version),
                        expected=int(manifest["param_version"]),
                    )
                    add_action("SYNC_PARAMETER_VERSION", group_id, "broadcast and verify the committed parameter version")
                event_layout_version = data.get("layout_version")
                if event_layout_version is not None and manifest and int(event_layout_version) != int(manifest["layout_version"]):
                    add_violation(
                        "layout_version_mismatch",
                        "unshard layout version differs from shard plan",
                        index,
                        group_id,
                        requested_generation,
                        actual=int(event_layout_version),
                        expected=int(manifest["layout_version"]),
                    )
                    add_action("RESHARD_PARAMETER", group_id, "rebuild shard ranges from the current layout")
                event_members = data.get("members") or data.get("member_order")
                if event_members is not None and manifest and tuple(str(m) for m in event_members) != manifest["members"]:
                    add_violation(
                        "collective_members_mismatch",
                        "unshard member order/set differs from the current collective membership",
                        index,
                        group_id,
                        requested_generation,
                        actual=list(event_members),
                        expected=list(manifest["members"]),
                    )
                    add_action("REBUILD_COLLECTIVE_COMMUNICATOR", group_id, "collective members and shard assignment must be the same generation")
                if data.get("communicator_id") is not None and manifest and data["communicator_id"] != manifest["communicator_id"]:
                    add_violation(
                        "communicator_mismatch",
                        "unshard used a communicator from a different group generation",
                        index,
                        group_id,
                        requested_generation,
                        actual=data["communicator_id"],
                        expected=manifest["communicator_id"],
                    )
                    add_action("REBUILD_COLLECTIVE_COMMUNICATOR", group_id, "create a generation-specific communicator")
                reports = data.get("participant_reports") or data.get("reports")
                if reports and manifest:
                    check_reports(reports, manifest, index, group_id, requested_generation or current_generation_value)
                shape = data.get("shape", data.get("numel"))
                expected_shape = expected_parameter.numel
                shape_ok = shape is None or int(shape) == expected_shape
                if not shape_ok:
                    add_violation(
                        "shape_mismatch",
                        f"assembled shape {shape} != parameter numel {expected_shape}",
                        index,
                        group_id,
                        requested_generation,
                        actual_shape=int(shape),
                        expected_shape=expected_shape,
                    )
                    add_action("RESHARD_PARAMETER", group_id, "fix partition bounds before unshard")
                assembled_checksum = data.get("assembled_checksum", data.get("checksum"))
                expected_checksum = data.get("expected_checksum", expected_parameter.checksum)
                if assembled_checksum is not None and int(assembled_checksum) != int(expected_checksum):
                    assembled_values = data.get("assembled_values")
                    positions = (
                        diff_positions(tuple(assembled_values), expected_parameter.values)
                        if assembled_values is not None and len(assembled_values) == len(expected_parameter.values)
                        else []
                    )
                    code = "shape_correct_wrong_content" if shape_ok else "content_checksum_mismatch"
                    add_violation(
                        code,
                        "unshard produced a checksum mismatch; stable shape does not imply correct parameter content",
                        index,
                        group_id,
                        requested_generation,
                        assembled_checksum=int(assembled_checksum),
                        expected_checksum=int(expected_checksum),
                        mismatch_positions=positions[:128],
                        mismatch_count=len(positions),
                    )
                    add_action("DISCARD_ASSEMBLED_PARAMETER", group_id, "never train on a mismatched unshard result")
                    add_action("RESHARD_AND_REUNSHARD", group_id, "rebuild current-generation shards and repeat verified all-gather")
                if str(data.get("status", "completed")).lower() in {"failed", "error", "timeout", "interrupted"}:
                    add_violation(
                        "collective_failed",
                        f"unshard status is {data.get('status')}",
                        index,
                        group_id,
                        requested_generation,
                        severity="warning",
                    )
                    add_action("RETRY_AFTER_BARRIER", group_id, "barrier all current members and retry with the same generation")
                if not is_stale and len(violations) == before_violation_count:
                    healthy_unshards += 1
                continue
            if event_type in {"training_step", "step", "throughput_sample", "memory_sample"}:
                continue
            add_violation(
                "unknown_event_type",
                f"unknown event type {event_type!r}",
                index,
                severity="warning",
            )

        critical_count = sum(1 for item in violations if item.severity == "critical")
        summary = {
            "event_count": len(scenario.events),
            "group_count": len(groups),
            "current_generations": current_generation,
            "violation_count": len(violations),
            "critical_count": critical_count,
            "stale_unshards": stale_unshards,
            "healthy_unshards": healthy_unshards,
            "recovery_action_count": len(actions),
            "consistent": critical_count == 0,
        }
        return AnalysisReport(
            ok=critical_count == 0,
            violations=violations,
            actions=actions,
            group_states=groups,
            summary=summary,
        )


def format_analysis_report(report: AnalysisReport) -> str:
    lines = ["FSDP Shard Group 时间线校验", f"结论: {'一致' if report.ok else '发现一致性缺陷'}"]
    summary = report.summary
    lines.append(
        "事件 {event_count} | group {group_count} | 陈旧 unshard {stale_unshards} | "
        "健康 unshard {healthy_unshards} | 违规 {violation_count} | 恢复动作 {recovery_action_count}".format(
            **summary
        )
    )
    if report.violations:
        lines.append("违规明细:")
        for violation in report.violations:
            location = f"event#{violation.event_index}" if violation.event_index is not None else "event?"
            group = f" {violation.group_id} g{violation.generation}" if violation.group_id else ""
            lines.append(f"- [{violation.code}] {location}{group}: {violation.message}")
    if report.actions:
        lines.append("恢复动作:")
        for action in report.actions:
            lines.append(f"{action.order}. {action.action} -> {action.target}: {action.reason}")
    if not report.violations:
        lines.append("所有 unshard 的 group generation、参数版本、成员和校验和均一致。")
    return "\n".join(lines)


def build_stale_group_scenario(seed: int = 20261209) -> Scenario:
    parameter = ParameterSnapshot.deterministic(numel=64, version=1, seed=seed)
    group_id = "fsdp-shard-group-0"
    initial_members = tuple(f"rank-{index}" for index in range(8))
    old_ref = make_group_ref(group_id, 0, initial_members, 1, 0, parameter.numel)
    initial_shards = build_shards(parameter, old_ref)
    initial_assembled = assemble_shards_in_member_order(initial_shards, old_ref.members)
    rejoined_order = (
        "rank-0",
        "rank-1",
        "rank-2",
        "rank-4",
        "rank-5",
        "rank-6",
        "rank-7",
        "rank-3",
    )
    new_ref = make_group_ref(group_id, 1, rejoined_order, 1, 1, parameter.numel)
    new_shards = build_shards(parameter, new_ref)
    legacy = reproduce_legacy_stale_unshard(parameter, old_ref, new_shards)
    safe_values = assemble_shards_in_member_order(new_shards, new_ref.members)
    events = [
        TimelineEvent("parameter_init", 0.0, {"numel": parameter.numel, "version": parameter.version}),
        TimelineEvent("group_init", 1.0, old_ref.to_dict()),
        TimelineEvent(
            "unshard",
            2.0,
            {
                "group_id": group_id,
                "generation": 0,
                "param_version": 1,
                "layout_version": 0,
                "members": list(old_ref.members),
                "communicator_id": old_ref.communicator_id,
                "shape": parameter.numel,
                "assembled_checksum": checksum_values(initial_assembled),
                "expected_checksum": parameter.checksum,
            },
        ),
        TimelineEvent("member_fail", 3.0, {"group_id": group_id, "member": "rank-3"}),
        TimelineEvent("member_rejoin", 4.0, {"group_id": group_id, "member": "rank-3"}),
        TimelineEvent("group_reconfigure", 5.0, new_ref.to_dict()),
        TimelineEvent(
            "unshard",
            6.0,
            {
                "group_id": group_id,
                "generation": 0,
                "param_version": 1,
                "layout_version": 0,
                "members": list(old_ref.members),
                "communicator_id": old_ref.communicator_id,
                "shape": legacy["shape"],
                "assembled_values": legacy["assembled_values"],
                "assembled_checksum": legacy["assembled_checksum"],
                "expected_checksum": legacy["expected_checksum"],
            },
        ),
        TimelineEvent(
            "unshard",
            7.0,
            {
                "group_id": group_id,
                "generation": 1,
                "param_version": 1,
                "layout_version": 1,
                "members": list(new_ref.members),
                "communicator_id": new_ref.communicator_id,
                "shape": parameter.numel,
                "assembled_values": list(safe_values),
                "assembled_checksum": checksum_values(safe_values),
                "expected_checksum": parameter.checksum,
                "participant_reports": [
                    {"rank": member, **new_ref.to_dict()} for member in new_ref.members
                ],
            },
        ),
    ]
    return Scenario(
        name="member-rejoin-stale-group-id",
        numel=parameter.numel,
        param_version=parameter.version,
        values=parameter.values,
        events=events,
    )


def run_fault_drill(config: Optional[DrillConfig] = None) -> Dict[str, Any]:
    cfg = config or DrillConfig()
    cfg.validate()
    parameter = ParameterSnapshot.deterministic(cfg.numel, version=1, seed=cfg.seed)
    rng = random.Random(cfg.seed ^ 0x5F3759DF)
    group_id = "fsdp-shard-group-0"
    initial_members = tuple(f"rank-{index}" for index in range(cfg.world_size))
    initial_ref = make_group_ref(
        group_id,
        generation=0,
        members=initial_members,
        param_version=parameter.version,
        layout_version=0,
        numel=parameter.numel,
        communicator_id=f"{group_id}:comm:0",
    )
    registry = VersionedGroupRegistry(group_id)
    registry.register(initial_ref, build_shards(parameter, initial_ref))
    baseline_memory = baseline_memory_peak_bytes(cfg)
    recovery_memory = recovery_memory_peak_bytes(cfg)
    baseline_tps = baseline_throughput_steps_per_second(cfg)
    cycles: List[Dict[str, Any]] = []
    safe_unshard_count = 0
    legacy_wrong_count = 0
    stale_blocked_total = 0
    wall_start = time.perf_counter()

    for cycle_index in range(cfg.cycles):
        old_ref = registry.current_ref()
        old_shards = registry.current_shards()
        fail_count = min(cfg.max_failures_per_cycle, cfg.world_size - 1)
        failed_members = tuple(rng.sample(list(old_ref.members), fail_count))

        phases: Dict[str, float] = {}
        recovery_seconds = 0.0

        def charge(name: str, seconds: float) -> None:
            nonlocal recovery_seconds
            phases[name] = round(float(seconds), 6)
            recovery_seconds += float(seconds)

        charge("failure_detection", cfg.detection_seconds)
        charge("stale_group_fence", cfg.fence_seconds)
        charge("member_deregister", cfg.deregister_seconds * len(failed_members))
        rejoin_delay = rng.uniform(cfg.rejoin_delay_min, cfg.rejoin_delay_max)
        charge("member_rejoin_delay", rejoin_delay)
        charge("rejoin_handshake", cfg.rejoin_handshake_seconds * len(failed_members))

        shift = 1 + cycle_index % max(1, cfg.world_size - 1)
        new_members = rotate_left(old_ref.members, shift)
        new_generation = old_ref.generation + 1
        new_layout = old_ref.layout_version + 1
        new_ref = make_group_ref(
            group_id,
            generation=new_generation,
            members=new_members,
            param_version=parameter.version,
            layout_version=new_layout,
            numel=parameter.numel,
            communicator_id=f"{group_id}:comm:{new_generation}",
        )
        charge("generation_commit", cfg.generation_commit_seconds)
        new_shards = build_shards(parameter, new_ref)
        charge("reshard_distribution", cfg.reshard_seconds)

        legacy = reproduce_legacy_stale_unshard(parameter, old_ref, new_shards)
        if legacy["wrong_content"]:
            legacy_wrong_count += 1

        registry.register(new_ref, new_shards)
        try:
            safe_unshard(registry, old_ref, parameter)
        except StaleGroupGenerationError:
            stale_blocked_total += 1
        except ConsistencyError:
            stale_blocked_total += 1

        charge("membership_barrier", cfg.barrier_seconds)
        participant_reports = [{"rank": member, **new_ref.to_dict()} for member in new_ref.members]
        result = safe_unshard(
            registry,
            new_ref,
            expected_parameter=parameter,
            participant_reports=participant_reports,
        )
        charge("unshard_checksum_verify", cfg.verify_seconds)
        charge("handle_rebind", cfg.rebind_seconds)
        registry.retire_before(new_generation)

        safe_correct = result.values == parameter.values and result.checksum == parameter.checksum
        if safe_correct:
            safe_unshard_count += 1

        recovered_tps = recovered_throughput_steps_per_second(cfg)
        throughput_ratio = recovered_tps / baseline_tps
        memory_ratio = recovery_memory / baseline_memory if baseline_memory else 1.0
        recovery_deadline_ok = recovery_seconds <= cfg.deadline_seconds
        throughput_ok = throughput_ratio + 1e-12 >= cfg.min_throughput_ratio
        memory_ok = recovery_memory <= baseline_memory
        injection_effective = bool(legacy["shape_correct"] and legacy["wrong_content"])
        cycle_passed = (
            recovery_deadline_ok
            and safe_correct
            and injection_effective
            and throughput_ok
            and memory_ok
        )
        actions = [
            {
                "action": "FENCE_OLD_GROUP_GENERATION",
                "target": f"{group_id}:g{old_ref.generation}",
                "reason": "old stable group ID must not enter unshard after remap",
            },
            {
                "action": "DEREGISTER_TERMINATED_MEMBERS",
                "target": ",".join(failed_members),
                "reason": "remove terminated ranks from the active collective membership",
            },
            {
                "action": "REJOIN_AND_RESHARD",
                "target": f"{group_id}:g{new_generation}",
                "reason": "publish a new membership order and contiguous shard ranges",
            },
            {
                "action": "BIND_VERSIONED_UNSHARD_TICKET",
                "target": f"{group_id}:g{new_generation}",
                "reason": "require generation, parameter version, layout and communicator to match",
            },
            {
                "action": "BARRIER_AND_VERIFY_CHECKSUM",
                "target": f"{group_id}:g{new_generation}",
                "reason": "all current members must complete the same verified all-gather",
            },
            {
                "action": "RELEASE_OLD_GENERATION_BUFFERS",
                "target": f"{group_id}:g{old_ref.generation}",
                "reason": "reuse shard/unshard buffers to keep per-rank memory at baseline",
            },
        ]
        cycles.append(
            {
                "cycle": cycle_index + 1,
                "failed_members": list(failed_members),
                "member_order_before": list(old_ref.members),
                "member_order_after": list(new_members),
                "old_generation": old_ref.generation,
                "new_generation": new_generation,
                "recovery_seconds": round(recovery_seconds, 6),
                "phase_seconds": phases,
                "deadline_seconds": cfg.deadline_seconds,
                "recovery_deadline_ok": recovery_deadline_ok,
                "legacy_shape_correct": legacy["shape_correct"],
                "legacy_wrong_content": legacy["wrong_content"],
                "legacy_mismatch_positions": legacy["mismatch_positions"],
                "legacy_mismatch_count": legacy["mismatch_count"],
                "injection_effective": injection_effective,
                "safe_correct": safe_correct,
                "stale_calls_blocked": 1,
                "baseline_throughput_steps_per_second": round(baseline_tps, 6),
                "recovered_throughput_steps_per_second": round(recovered_tps, 6),
                "throughput_ratio": round(throughput_ratio, 6),
                "throughput_ok": throughput_ok,
                "baseline_memory_peak_bytes": baseline_memory,
                "recovery_memory_peak_bytes": recovery_memory,
                "memory_ratio": round(memory_ratio, 6),
                "memory_ok": memory_ok,
                "actions": actions,
                "passed": cycle_passed,
            }
        )

    wall_seconds = time.perf_counter() - wall_start
    max_recovery = max(item["recovery_seconds"] for item in cycles)
    min_ratio = min(item["throughput_ratio"] for item in cycles)
    max_memory_ratio = max(item["memory_ratio"] for item in cycles)
    all_correct = all(item["safe_correct"] for item in cycles)
    all_effective = all(item["injection_effective"] for item in cycles)
    recovery_slo_ok = max_recovery <= cfg.deadline_seconds
    throughput_slo_ok = min_ratio + 1e-12 >= cfg.min_throughput_ratio
    memory_slo_ok = max_memory_ratio <= MAX_MEMORY_RATIO + 1e-12
    passed = bool(
        cycles
        and all(item["passed"] for item in cycles)
        and all_correct
        and all_effective
        and recovery_slo_ok
        and throughput_slo_ok
        and memory_slo_ok
    )
    return {
        "tool": "fsdp_shard_validator",
        "version": "1.0.0",
        "passed": passed,
        "config": asdict(cfg),
        "summary": {
            "cycles": cfg.cycles,
            "passed": passed,
            "max_recovery_seconds": round(max_recovery, 6),
            "deadline_seconds": cfg.deadline_seconds,
            "recovery_slo_ok": recovery_slo_ok,
            "min_throughput_ratio": round(min_ratio, 6),
            "min_throughput_ratio_threshold": cfg.min_throughput_ratio,
            "throughput_slo_ok": throughput_slo_ok,
            "max_memory_ratio": round(max_memory_ratio, 6),
            "memory_limit_ratio": MAX_MEMORY_RATIO,
            "memory_slo_ok": memory_slo_ok,
            "safe_unshards": safe_unshard_count,
            "legacy_wrong_assemblies": legacy_wrong_count,
            "stale_calls_blocked": stale_blocked_total,
            "baseline_memory_peak_bytes": baseline_memory,
            "recovery_memory_peak_bytes": recovery_memory,
            "validator_wall_seconds": round(wall_seconds, 6),
        },
        "cycles": cycles,
    }


def format_drill_report(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    config = report["config"]
    lines = [
        "FSDP Shard Group 故障注入与恢复验收",
        f"总体结论: {'PASS' if report['passed'] else 'FAIL'}",
        (
            f"轮次={summary['cycles']} seed={config['seed']} world_size={config['world_size']} "
            f"numel={config['numel']}"
        ),
        (
            f"恢复时间: max={summary['max_recovery_seconds']:.3f}s / 限制={summary['deadline_seconds']:.1f}s "
            f"({'OK' if summary['recovery_slo_ok'] else 'FAIL'})"
        ),
        (
            f"吞吐比例: min={summary['min_throughput_ratio']:.3f} / 门槛="
            f"{summary['min_throughput_ratio_threshold']:.2f} ({'OK' if summary['throughput_slo_ok'] else 'FAIL'})"
        ),
        (
            f"显存峰值: baseline={summary['baseline_memory_peak_bytes']}B "
            f"recovery={summary['recovery_memory_peak_bytes']}B ratio={summary['max_memory_ratio']:.3f} "
            f"({'OK' if summary['memory_slo_ok'] else 'FAIL'})"
        ),
        (
            f"正确 unshard={summary['safe_unshards']}/{summary['cycles']} | "
            f"复现旧路径错误={summary['legacy_wrong_assemblies']} | "
            f"拦截陈旧调用={summary['stale_calls_blocked']} | "
            f"校验器实际耗时={summary['validator_wall_seconds']:.3f}s"
        ),
        "每轮结果:",
    ]
    for cycle in report["cycles"]:
        lines.append(
            "#{cycle:02d} fail={failed} g{old}->g{new} rec={rec:.3f}s "
            "legacy_mismatch={legacy_mismatch} safe={safe} ratio={ratio:.3f} "
            "mem={mem:.3f} pass={passed}".format(
                cycle=cycle["cycle"],
                failed=",".join(cycle["failed_members"]),
                old=cycle["old_generation"],
                new=cycle["new_generation"],
                rec=cycle["recovery_seconds"],
                legacy_mismatch=cycle["legacy_mismatch_count"],
                safe="yes" if cycle["safe_correct"] else "NO",
                ratio=cycle["throughput_ratio"],
                mem=cycle["memory_ratio"],
                passed="yes" if cycle["passed"] else "no",
            )
        )
    lines.append("")
    lines.append(
        "说明: 本工具是纯标准库确定性模拟器；恢复耗时、吞吐代价和显存峰值为可审计模型，"
        "不连接 PyTorch/NCCL 或真实 GPU。生产修复必须以 group generation、参数版本和通信成员三元组作为 unshard 栅栏。"
    )
    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate versioned FSDP shard groups and run repeated recovery drills."
    )
    parser.add_argument("--cycles", type=int, default=16, help="number of fault-injection cycles")
    parser.add_argument("--seed", type=int, default=20261209, help="deterministic RNG seed")
    parser.add_argument("--world-size", type=int, default=8, help="number of members/ranks")
    parser.add_argument("--numel", type=int, default=64, help="logical parameter element count")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--strict", action="store_true", help="exit non-zero when validation/SLO fails")
    parser.add_argument("--audit", metavar="SCENARIO_JSON", help="audit a timeline JSON file (- for stdin)")
    parser.add_argument("--demo-scenario", action="store_true", help="print the built-in stale-group timeline audit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    validator = FSDPShardValidator()
    if args.demo_scenario:
        report = validator.analyze(build_stale_group_scenario(seed=args.seed))
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(format_analysis_report(report))
        return 0 if report.ok or not args.strict else 1
    if args.audit:
        scenario = load_scenario_file(args.audit)
        report = validator.analyze(scenario)
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(format_analysis_report(report))
        return 0 if report.ok or not args.strict else 1
    config = DrillConfig(
        cycles=args.cycles,
        seed=args.seed,
        world_size=args.world_size,
        numel=args.numel,
    )
    report = run_fault_drill(config)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_drill_report(report))
    return 0 if report["passed"] or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
