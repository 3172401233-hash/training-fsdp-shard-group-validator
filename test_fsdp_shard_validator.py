#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

from fsdp_shard_validator import (
    AnalysisReport,
    DrillConfig,
    FSDPShardValidator,
    MemoryLedger,
    ParameterSnapshot,
    Scenario,
    TimelineEvent,
    VersionedGroupRegistry,
    baseline_memory_peak_bytes,
    build_shards,
    build_stale_group_scenario,
    check_unshard_ticket,
    checksum_values,
    diff_positions,
    load_scenario_file,
    make_group_ref,
    main,
    partition_bounds,
    reproduce_legacy_stale_unshard,
    recovery_memory_peak_bytes,
    run_fault_drill,
    safe_unshard,
    StaleGroupGenerationError,
    ConsistencyError,
)


def make_eight_member_parameter(seed=20261209):
    return ParameterSnapshot.deterministic(numel=64, version=1, seed=seed)


def eight_members():
    return tuple("rank-{}".format(index) for index in range(8))


class PartitionAndChecksumTests(unittest.TestCase):
    def test_equal_partition_bounds_are_contiguous(self):
        bounds = partition_bounds(64, 8)
        self.assertEqual(bounds, tuple((index * 8, (index + 1) * 8) for index in range(8)))
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], 64)

    def test_remainder_is_distributed_to_first_shards(self):
        self.assertEqual(partition_bounds(10, 3), ((0, 4), (4, 7), (7, 10)))

    def test_invalid_partition_arguments(self):
        with self.assertRaises(Exception):
            partition_bounds(64, 0)
        with self.assertRaises(Exception):
            partition_bounds(-1, 4)

    def test_checksum_is_stable_and_order_sensitive(self):
        self.assertEqual(checksum_values([1, 2, 3]), checksum_values([1, 2, 3]))
        self.assertNotEqual(checksum_values([1, 2, 3]), checksum_values([3, 2, 1]))

    def test_shards_reconstruct_parameter_exactly(self):
        parameter = make_eight_member_parameter()
        ref = make_group_ref("g0", 0, eight_members(), parameter.version, 0, parameter.numel)
        shards = build_shards(parameter, ref)
        assembled = tuple(value for member in ref.members for value in shards[member].values)
        self.assertEqual(assembled, parameter.values)
        for member in ref.members:
            shard = shards[member]
            self.assertEqual(shard.checksum, checksum_values(shard.values))
            self.assertEqual(len(shard.values), shard.end - shard.start)


class LegacyStaleGroupTests(unittest.TestCase):
    def test_stale_layout_has_right_shape_but_wrong_content(self):
        parameter = make_eight_member_parameter()
        old_members = eight_members()
        old_ref = make_group_ref("fsdp-group", 0, old_members, 1, 0, parameter.numel)
        new_members = (
            "rank-0",
            "rank-1",
            "rank-2",
            "rank-4",
            "rank-5",
            "rank-6",
            "rank-7",
            "rank-3",
        )
        new_ref = make_group_ref("fsdp-group", 1, new_members, 1, 1, parameter.numel)
        new_shards = build_shards(parameter, new_ref)

        legacy = reproduce_legacy_stale_unshard(parameter, old_ref, new_shards)
        self.assertTrue(legacy["shape_correct"])
        self.assertEqual(legacy["shape"], parameter.numel)
        self.assertTrue(legacy["wrong_content"])
        self.assertEqual(legacy["mismatch_positions"], list(range(24, 64)))
        self.assertEqual(legacy["mismatch_count"], 40)

        safe_values = tuple(value for member in new_ref.members for value in new_shards[member].values)
        self.assertEqual(safe_values, parameter.values)
        self.assertEqual(diff_positions(safe_values, parameter.values), [])

    def test_builtin_scenario_captures_exact_failure_and_recovery_actions(self):
        report = FSDPShardValidator().analyze(build_stale_group_scenario())
        self.assertIsInstance(report, AnalysisReport)
        self.assertFalse(report.ok)
        codes = [violation.code for violation in report.violations]
        self.assertIn("stale_group_generation", codes)
        self.assertIn("shape_correct_wrong_content", codes)
        content = next(item for item in report.violations if item.code == "shape_correct_wrong_content")
        self.assertEqual(content.details["mismatch_positions"], list(range(24, 64)))
        self.assertEqual(report.summary["stale_unshards"], 1)
        self.assertEqual(report.summary["healthy_unshards"], 2)
        actions = {action.action for action in report.actions}
        self.assertIn("FENCE_STALE_GROUP_HANDLE", actions)
        self.assertIn("REBIND_FSDP_HANDLE", actions)
        self.assertIn("DISCARD_ASSEMBLED_PARAMETER", actions)
        self.assertIn("RESHARD_AND_REUNSHARD", actions)
        json.dumps(report.to_dict(), ensure_ascii=False)


class VersionedGateTests(unittest.TestCase):
    def setUp(self):
        self.parameter = make_eight_member_parameter()
        self.members = eight_members()
        self.ref0 = make_group_ref("g", 0, self.members, 1, 0, self.parameter.numel)
        self.shards0 = build_shards(self.parameter, self.ref0)
        self.registry = VersionedGroupRegistry("g")
        self.registry.register(self.ref0, self.shards0)

    def test_current_generation_unshard_passes(self):
        result = safe_unshard(self.registry, self.ref0, self.parameter)
        self.assertEqual(result.values, self.parameter.values)
        self.assertEqual(result.checksum, self.parameter.checksum)
        self.assertEqual(result.numel, 64)

    def test_stale_generation_is_fenced_after_reconfiguration(self):
        new_members = tuple(reversed(self.members))
        ref1 = make_group_ref("g", 1, new_members, 1, 1, self.parameter.numel)
        shards1 = build_shards(self.parameter, ref1)
        self.registry.register(ref1, shards1)
        with self.assertRaises(StaleGroupGenerationError):
            safe_unshard(self.registry, self.ref0, self.parameter)
        result = safe_unshard(self.registry, ref1, self.parameter)
        self.assertEqual(result.values, self.parameter.values)

    def test_unknown_generation_is_rejected(self):
        missing = make_group_ref("g", 9, self.members, 1, 9, self.parameter.numel)
        with self.assertRaises(Exception):
            safe_unshard(self.registry, missing, self.parameter)

    def test_parameter_version_mismatch_is_detected(self):
        wrong_version_ref = make_group_ref("g", 1, self.members, 2, 1, self.parameter.numel)
        wrong_shards = build_shards(self.parameter, wrong_version_ref)
        problems = check_unshard_ticket(wrong_version_ref, wrong_shards, self.parameter)
        self.assertTrue(any(code == "parameter-version" for code, _ in problems))
        self.registry.register(wrong_version_ref, wrong_shards)
        with self.assertRaises(ConsistencyError):
            safe_unshard(self.registry, wrong_version_ref, self.parameter)

    def test_participant_membership_report_mismatch_is_rejected(self):
        report = [{"rank": "rank-0", **self.ref0.to_dict(), "members": ["rank-0"]}]
        with self.assertRaises(ConsistencyError):
            safe_unshard(self.registry, self.ref0, self.parameter, report)

    def test_corrupt_shard_checksum_is_rejected(self):
        corrupted = dict(self.shards0)
        first_member = self.members[0]
        corrupted[first_member] = replace(corrupted[first_member], checksum=123456)
        registry = VersionedGroupRegistry("g")
        registry.register(self.ref0, corrupted)
        with self.assertRaises(ConsistencyError):
            safe_unshard(registry, self.ref0, self.parameter)

    def test_retired_generation_becomes_tombstone(self):
        new_members = rotate_for_test(self.members)
        ref1 = make_group_ref("g", 1, new_members, 1, 1, self.parameter.numel)
        self.registry.register(ref1, build_shards(self.parameter, ref1))
        retired = self.registry.retire_before(1)
        self.assertEqual(retired, [0])
        with self.assertRaises(StaleGroupGenerationError):
            self.registry.record(0)
        self.assertIs(self.registry.current_ref(), ref1)


def rotate_for_test(members):
    return tuple(members[1:] + members[:1])


class TimelineAnalyzerTests(unittest.TestCase):
    def test_healthy_versioned_timeline_passes(self):
        parameter = make_eight_member_parameter()
        ref = make_group_ref("healthy", 0, eight_members(), parameter.version, 0, parameter.numel)
        shards = build_shards(parameter, ref)
        values = tuple(value for member in ref.members for value in shards[member].values)
        scenario = Scenario(
            name="healthy",
            numel=parameter.numel,
            param_version=parameter.version,
            values=parameter.values,
            events=[
                TimelineEvent("group_init", 1.0, ref.to_dict()),
                TimelineEvent(
                    "unshard",
                    2.0,
                    {
                        "group_id": ref.group_id,
                        "generation": ref.generation,
                        "param_version": ref.param_version,
                        "layout_version": ref.layout_version,
                        "members": list(ref.members),
                        "communicator_id": ref.communicator_id,
                        "shape": parameter.numel,
                        "assembled_checksum": checksum_values(values),
                        "expected_checksum": parameter.checksum,
                    },
                ),
            ],
        )
        report = FSDPShardValidator().analyze(scenario)
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(report.summary["healthy_unshards"], 1)
        self.assertEqual(report.actions, [])

    def test_unshard_without_generation_after_reconfigure_is_flagged(self):
        parameter = make_eight_member_parameter()
        old_ref = make_group_ref("g", 0, eight_members(), 1, 0, parameter.numel)
        new_members = tuple(reversed(eight_members()))
        new_ref = make_group_ref("g", 1, new_members, 1, 1, parameter.numel)
        scenario = Scenario(
            events=[
                TimelineEvent("group_init", 1.0, old_ref.to_dict()),
                TimelineEvent("group_reconfigure", 2.0, new_ref.to_dict()),
                TimelineEvent(
                    "unshard",
                    3.0,
                    {"group_id": "g", "shape": parameter.numel, "assembled_checksum": 1, "expected_checksum": 2},
                ),
            ]
        )
        report = FSDPShardValidator().analyze(scenario)
        codes = [item.code for item in report.violations]
        self.assertIn("stale_group_id_without_generation", codes)
        self.assertIn("shape_correct_wrong_content", codes)

    def test_unknown_group_and_bad_event_are_reported(self):
        scenario = Scenario(events=[TimelineEvent("unshard", data={"group_id": "missing"})])
        report = FSDPShardValidator().analyze(scenario)
        self.assertFalse(report.ok)
        self.assertIn("unknown_group_id", [item.code for item in report.violations])
        self.assertTrue(any(action.action == "REGISTER_VERSIONED_GROUP" for action in report.actions))

    def test_dict_scenario_and_file_loader(self):
        payload = {
            "name": "json-scenario",
            "numel": 8,
            "param_version": 3,
            "events": [
                {"type": "group_init", "group_id": "g", "generation": 0, "members": ["a", "b"], "param_version": 3},
                {"type": "unshard", "group_id": "g", "generation": 0, "param_version": 3,
                 "members": ["a", "b"], "shape": 8, "assembled_checksum": 7, "expected_checksum": 8},
            ],
        }
        scenario = Scenario.from_dict(payload)
        self.assertEqual(scenario.param_version, 3)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(payload, handle)
            path = handle.name
        try:
            loaded = load_scenario_file(path)
            report = FSDPShardValidator().analyze(loaded)
            self.assertFalse(report.ok)
        finally:
            os.unlink(path)


class FaultDrillSLOTests(unittest.TestCase):
    def test_default_repeated_drill_meets_all_contracts(self):
        report = run_fault_drill(DrillConfig(cycles=12))
        self.assertTrue(report["passed"], json.dumps(report["summary"], ensure_ascii=False))
        summary = report["summary"]
        self.assertLessEqual(summary["max_recovery_seconds"], 30.0)
        self.assertGreaterEqual(summary["min_throughput_ratio"], 0.75)
        self.assertLessEqual(summary["max_memory_ratio"], 1.0)
        self.assertEqual(summary["safe_unshards"], 12)
        self.assertEqual(summary["legacy_wrong_assemblies"], 12)
        self.assertEqual(summary["stale_calls_blocked"], 12)
        for cycle in report["cycles"]:
            self.assertTrue(cycle["recovery_deadline_ok"])
            self.assertTrue(cycle["safe_correct"])
            self.assertTrue(cycle["injection_effective"])
            self.assertTrue(cycle["throughput_ok"])
            self.assertTrue(cycle["memory_ok"])
            self.assertTrue(cycle["passed"])
            self.assertGreater(cycle["legacy_mismatch_count"], 0)
            self.assertEqual(len(cycle["actions"]), 6)

    def test_multiple_seeds_and_topologies_remain_correct(self):
        for seed in (1, 42, 20261209):
            with self.subTest(seed=seed):
                config = DrillConfig(cycles=6, seed=seed, world_size=6, numel=48)
                report = run_fault_drill(config)
                self.assertTrue(report["passed"], json.dumps(report["summary"], ensure_ascii=False))
                self.assertLessEqual(report["summary"]["max_recovery_seconds"], 30.0)
                self.assertGreaterEqual(report["summary"]["min_throughput_ratio"], 0.75)
                self.assertLessEqual(report["summary"]["max_memory_ratio"], 1.0)

    def test_recovery_deadline_failure_is_reported_not_raised(self):
        report = run_fault_drill(DrillConfig(cycles=2, deadline_seconds=0.001))
        self.assertFalse(report["passed"])
        self.assertFalse(report["summary"]["recovery_slo_ok"])
        self.assertFalse(all(cycle["recovery_deadline_ok"] for cycle in report["cycles"]))
        self.assertTrue(all(cycle["safe_correct"] for cycle in report["cycles"]))

    def test_throughput_threshold_failure_is_reported(self):
        report = run_fault_drill(DrillConfig(cycles=2, min_throughput_ratio=0.999))
        self.assertFalse(report["passed"])
        self.assertFalse(report["summary"]["throughput_slo_ok"])
        self.assertFalse(all(cycle["throughput_ok"] for cycle in report["cycles"]))

    def test_memory_ledger_and_model_do_not_exceed_baseline(self):
        config = DrillConfig(world_size=8, numel=64)
        baseline = baseline_memory_peak_bytes(config)
        recovery = recovery_memory_peak_bytes(config)
        self.assertGreater(baseline, 0)
        self.assertLessEqual(recovery, baseline)
        ledger = MemoryLedger()
        with ledger.region("persistent", baseline):
            self.assertEqual(ledger.peak_bytes, baseline)
        self.assertEqual(ledger.current_bytes, 0)

    def test_report_serializes_and_renders_chinese_text(self):
        report = run_fault_drill(DrillConfig(cycles=2))
        encoded = json.dumps(report, ensure_ascii=False)
        self.assertIn("fsdp-shard-group-0", encoded)
        from fsdp_shard_validator import format_drill_report

        text = format_drill_report(report)
        self.assertIn("总体结论: PASS", text)
        self.assertIn("恢复时间", text)
        self.assertIn("吞吐比例", text)
        self.assertIn("显存峰值", text)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(list(argv))
        return code, output.getvalue()

    def test_json_drill_cli(self):
        code, output = self.run_cli("--cycles", "2", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["passed"])
        self.assertEqual(len(payload["cycles"]), 2)

    def test_text_drill_cli(self):
        code, output = self.run_cli("--cycles", "1")
        self.assertEqual(code, 0)
        self.assertIn("总体结论: PASS", output)

    def test_demo_scenario_strict_returns_failure_for_known_bug(self):
        code, output = self.run_cli("--demo-scenario", "--strict")
        self.assertEqual(code, 1)
        self.assertIn("发现一致性缺陷", output)

    def test_audit_healthy_json_cli(self):
        parameter = make_eight_member_parameter()
        ref = make_group_ref("cli-g", 0, eight_members(), parameter.version, 0, parameter.numel)
        payload = {
            "name": "cli-healthy",
            "numel": parameter.numel,
            "param_version": parameter.version,
            "values": list(parameter.values),
            "events": [
                {"type": "group_init", **ref.to_dict()},
                {
                    "type": "unshard",
                    "group_id": ref.group_id,
                    "generation": ref.generation,
                    "param_version": ref.param_version,
                    "layout_version": ref.layout_version,
                    "members": list(ref.members),
                    "communicator_id": ref.communicator_id,
                    "shape": parameter.numel,
                    "assembled_checksum": parameter.checksum,
                    "expected_checksum": parameter.checksum,
                },
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(payload, handle)
            path = handle.name
        try:
            code, output = self.run_cli("--audit", path, "--json", "--strict")
            self.assertEqual(code, 0, output)
            report = json.loads(output)
            self.assertTrue(report["ok"])
        finally:
            os.unlink(path)

    def test_shipped_example_scenario_is_healthy(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "scenario.json")
        report = FSDPShardValidator().analyze(load_scenario_file(path))
        self.assertTrue(report.ok, json.dumps(report.to_dict(), ensure_ascii=False))
        self.assertEqual(report.summary["healthy_unshards"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
