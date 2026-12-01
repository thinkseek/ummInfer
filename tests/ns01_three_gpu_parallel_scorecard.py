#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compact paired scorecard for the frozen NS-01 three-device topology."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import ns01_streaming_opening_scorecard as legacy  # noqa: E402

NAMES = tuple(f"{case}-r{rep}-{arm}" for case in ("chinese", "english")
              for rep in (1, 2) for arm in ("before", "after"))
METRICS = ("ttft_ms", "first_tts_submit_ms", "ttfa_ms", "first_image_ms",
           "i2v_first_public_chunk_ms", "i2v_playable_ms")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")


def load(path):
    return json.loads(Path(path).read_text())


def median(values):
    values = [value for value in values if value is not None]
    return None if not values else round(statistics.median(values), 3)


def relative(ticks, origin, key):
    if not ticks:
        return None
    return round((ticks[0][key] - origin) / 1e6, 3)


def interval(start, end):
    if start is None or end is None:
        return None
    return [start, end]


def overlap(left, right):
    if left is None or right is None:
        return 0.0
    return round(max(0.0, min(left[1], right[1]) - max(left[0], right[0])), 3)


def topology_summary(arm_dir, arm, legacy_arm):
    taps = load(Path(arm_dir) / "native-taps.json")
    timings = arm["interactive_timings"]
    origin = timings["capture_origin_monotonic_ns"]
    first = {}
    for stage in ("vlm", "image", "tts", "video"):
        submits = [row for row in taps[stage] if row.get("message_type") == "submit"]
        first[stage + "_submit_ms"] = relative(submits, origin, "observed_monotonic_ns")
    native_streams = [row for row in taps["tts_output"] if row.get("message_type") == "stream"]
    native_terminals = [row for row in taps["tts_output"] if row.get("message_type") == "complete"]
    first["first_native_pcm_ms"] = relative(native_streams, origin, "observed_monotonic_ns")
    first["last_native_tts_terminal_ms"] = None if not native_terminals else round(
        (max(row["observed_monotonic_ns"] for row in native_terminals) - origin) / 1e6, 3)
    vlm = interval(legacy_arm["measurements"]["ttft_ms"],
                   legacy_arm["measurements"]["last_vlm_text_ms"])
    tts = interval(first["first_native_pcm_ms"], first["last_native_tts_terminal_ms"])
    image = interval(first["image_submit_ms"], legacy_arm["measurements"]["first_image_ms"])
    video = interval(first["video_submit_ms"], legacy_arm["measurements"]["i2v_playable_ms"])
    overlaps = {"vlm_tts_ms": overlap(vlm, tts), "vlm_image_ms": overlap(vlm, image),
                "tts_image_ms": overlap(tts, image), "tts_video_ms": overlap(tts, video),
                "image_video_ms": overlap(image, video)}
    processes = arm["stage_lifecycle"]["processes"]
    process_counts = {}
    for proc in processes:
        process_counts[proc["name"]] = process_counts.get(proc["name"], 0) + 1
    return {
        "topology": arm["topology"], "physical_mapping": arm["physical_mapping"],
        "request_temperature": arm["request_temperature"],
        "stage_switch_count": arm["stage_switch_count"], "stage_switches": arm["manager"]["switches"],
        "native_stage_timings_ms": first, "stage_overlap_ms": overlaps,
        "total_complete_ms": arm["total_complete_ms"], "process_start_counts": process_counts,
        "processes": [{"name": p["name"], "pid": p["pid"], "argv_sha256": p["argv_sha256"],
                       "start_monotonic_ns": p["start_monotonic_ns"],
                       "ready_monotonic_ns": p["ready_monotonic_ns"],
                       "stop_monotonic_ns": p["stop_monotonic_ns"], "returncode": p["returncode"]}
                      for p in processes],
        "gpu": arm["gpu"], "health_final": arm["health_final"],
        "raw": {"native_taps_sha256": legacy.file_sha(Path(arm_dir) / "native-taps.json"),
                "processes_sha256": sha(processes),
                "stage_events_sha256": sha(arm["stage_lifecycle"]["events"])},
    }


def semantic_slots(raw):
    fields = ("slot_id", "slot_index", "media_type", "stage", "prompt", "text_offset",
              "continuity_mode", "anchor_slot_index", "anchor_explicit")
    return [{key: slot.get(key) for key in fields} for slot in raw["visual_slots"]]


def content_identity(raw, arm):
    return {
        "clean_text_sha256": raw["clean_text_sha256"],
        "visual_slots_sha256": sha(semantic_slots(raw)),
        "source_sha256": None if raw["source"] is None else raw["source"]["sha256"],
        "video_sha256": None if raw["video"] is None else raw["video"]["sha256"],
        "video_anchor_sha256": None if raw["video"] is None else raw["video"].get("anchor_sha256"),
        "public_pcm_sha256": arm["pcm"]["public_sha256"],
        "per_leg_pcm_sha256": sha([{"request_ordinal": row["ordinal"],
                                    "pcm_sha256": row["pcm_sha256"],
                                    "natural_eos": row["natural_eos"]}
                                   for row in arm["tts_legs"]]),
    }


def exact_integrity(before_raw, after_raw, before, after):
    failures = []
    before_identity = content_identity(before_raw, before)
    after_identity = content_identity(after_raw, after)
    differences = [key for key in before_identity if before_identity[key] != after_identity[key]]
    for key in differences:
        failures.append("NONDETERMINISTIC_OR_TOPOLOGY_CONTENT_DIFFERENCE:" + key)
    new_failures = sorted(set(after["failures"]) - set(before["failures"]))
    failures.extend("AFTER_ONLY:" + item for item in new_failures)
    ordering = []
    for left, right in zip(before_raw["visual_slots"], after_raw["visual_slots"]):
        if left.get("slot_id") == right.get("slot_id") and \
                (left.get("seq") != right.get("seq") or
                 left.get("server_seq") != right.get("server_seq")):
            ordering.append({"slot_id": left.get("slot_id"),
                             "before_seq": left.get("seq"), "after_seq": right.get("seq"),
                             "before_server_seq": left.get("server_seq"),
                             "after_server_seq": right.get("server_seq"),
                             "reason": "parallel PCM events precede the same fallback visual"})
    for arm in (before, after):
        if arm["terminal_state"] != "completed":
            failures.append("PUBLIC_TERMINAL_NOT_COMPLETE:" + arm["case"])
        if arm["health_final"] is None or arm["health_final"].get("in_flight") != 0:
            failures.append("FINAL_IN_FLIGHT_NONZERO:" + arm["case"])
        if arm["content"]["tag_leaks"] != 0 or arm["pcm"]["native_tts_tag_leaks"] != 0:
            failures.append("TAG_OR_DIRECTIVE_LEAK:" + arm["case"])
        for leg in arm["tts_legs"]:
            for key in ("natural_eos", "native_chunk_order_exact", "public_pcm_exact",
                        "native_terminal_success", "terminal_wav_exact", "producer_join_exact"):
                if not leg[key]:
                    failures.append(f"TTS_{key.upper()}:{leg['request_id']}")
            if leg["native_terminal_count"] != 1:
                failures.append(f"TTS_TERMINAL_COUNT:{leg['request_id']}")
        if arm["pcm"]["unowned_public_chunks"] != 0:
            failures.append("UNOWNED_PUBLIC_PCM:" + arm["case"])
    return {"pass": not failures, "failures": sorted(set(failures)),
            "nondeterministic_or_topology_differences": differences,
            "before_identity": before_identity, "after_identity": after_identity,
            "after_only_failures": new_failures,
            "expected_ordering_differences": ordering}


def negative_attempts(root):
    if root is None or not Path(root).exists():
        return []
    result = []
    for directory in sorted(path for path in Path(root).iterdir() if path.is_dir()):
        files = {path.relative_to(directory).as_posix(): legacy.file_sha(path)
                 for path in sorted(directory.rglob("*")) if path.is_file()}
        arm_path = directory / "arm.json"
        failures = load(arm_path).get("failures", []) if arm_path.exists() else [
            "pre-request or incomplete capture; see retained raw logs"]
        result.append({"name": directory.name, "file_count": len(files),
                       "tree_sha256": sha(files), "failures": failures,
                       "accepted_measurement": False})
    return result


def build(args):
    bundle = Path(args.bundle)
    golden = load(args.golden_preregistration)
    prereg = load(args.preregistration)
    candidate = load(args.candidate)
    legacy_arms = {}
    topology_arms = {}
    for name in NAMES:
        arm_dir = bundle / name
        raw_arm = load(arm_dir / "arm.json")
        legacy_arm = legacy.arm_summary(arm_dir, golden)
        legacy_arms[name] = legacy_arm
        topology_arms[name] = topology_summary(arm_dir, raw_arm, legacy_arm)
        expected_topology = "serial" if raw_arm["arm"] == "before" else "parallel"
        expected_temp = "cold-first" if raw_arm["repetition"] == 1 else "warm-second"
        if raw_arm["topology"] != expected_topology or raw_arm["request_temperature"] != expected_temp:
            raise AssertionError(f"topology/temperature mismatch: {name}")
    pairs = []
    for case in ("chinese", "english"):
        for rep in (1, 2):
            before = legacy_arms[f"{case}-r{rep}-before"]
            after = legacy_arms[f"{case}-r{rep}-after"]
            timing = {}
            for metric in METRICS:
                old = before["measurements"].get(metric)
                new = after["measurements"].get(metric)
                timing[metric] = {"before_ms": old, "after_ms": new,
                                  "after_minus_before_ms": None if old is None or new is None
                                  else round(new - old, 3)}
            integrity = exact_integrity(load(bundle / f"{case}-r{rep}-before" / "arm.json"),
                                        load(bundle / f"{case}-r{rep}-after" / "arm.json"),
                                        before, after)
            pairs.append({"case": case, "repetition": rep,
                          "request_temperature": "cold-first" if rep == 1 else "warm-second",
                          "timing": timing, "integrity": integrity,
                          "before_stage_switches": topology_arms[f"{case}-r{rep}-before"]["stage_switch_count"],
                          "after_stage_switches": topology_arms[f"{case}-r{rep}-after"]["stage_switch_count"]})
    aggregates = {}
    for case in ("chinese", "english", "pooled"):
        for temp in ("cold-first", "warm-second", "pooled"):
            for arm_name in ("before", "after"):
                selected = []
                for name, arm in legacy_arms.items():
                    if case != "pooled" and arm["case"] != case:
                        continue
                    rep_temp = "cold-first" if arm["repetition"] == 1 else "warm-second"
                    if temp != "pooled" and rep_temp != temp:
                        continue
                    if arm["arm"] == arm_name:
                        selected.append(arm)
                key = f"{case}-{temp}-{arm_name}"
                aggregates[key] = {metric: median([arm["measurements"].get(metric)
                                                   for arm in selected]) for metric in METRICS}
                aggregates[key]["total_complete_ms"] = median([
                    topology_arms[name]["total_complete_ms"] for name, arm in legacy_arms.items()
                    if (case == "pooled" or arm["case"] == case) and arm["arm"] == arm_name
                    and (temp == "pooled" or topology_arms[name]["request_temperature"] == temp)])
    old_ttfa = aggregates["pooled-pooled-before"]["ttfa_ms"]
    new_ttfa = aggregates["pooled-pooled-after"]["ttfa_ms"]
    old_image = aggregates["pooled-pooled-before"]["first_image_ms"]
    new_image = aggregates["pooled-pooled-after"]["first_image_ms"]
    ttfa_gain = None if old_ttfa in (None, 0) or new_ttfa is None else (old_ttfa-new_ttfa)/old_ttfa
    image_gain = None if old_image in (None, 0) or new_image is None else (old_image-new_image)/old_image
    rule = prereg["promotion_rule"]
    every_ttfa = all(pair["timing"]["ttfa_ms"]["after_ms"] is not None and
                     pair["timing"]["ttfa_ms"]["before_ms"] is not None and
                     pair["timing"]["ttfa_ms"]["after_ms"] < pair["timing"]["ttfa_ms"]["before_ms"]
                     for pair in pairs)
    image_nonreg = all(pair["timing"]["first_image_ms"]["after_ms"] is not None and
                       pair["timing"]["first_image_ms"]["before_ms"] is not None and
                       pair["timing"]["first_image_ms"]["after_minus_before_ms"] <=
                       rule["first_image_must_not_regress_in_any_pair_by_more_than_ms"] for pair in pairs)
    integrity_pass = all(pair["integrity"]["pass"] for pair in pairs)
    controls = load(args.controls) if args.controls else {"all_required_pass": False,
                                                         "missing": "controls not supplied"}
    latency_pass = (ttfa_gain is not None and ttfa_gain >=
                    rule["minimum_pooled_median_ttfa_reduction_fraction"] and
                    image_gain is not None and image_gain >=
                    rule["minimum_pooled_median_first_image_reduction_fraction"] and
                    every_ttfa and image_nonreg)
    promotion = ("PROMOTED_ENGINEERING_GAIN" if latency_pass and integrity_pass and
                 controls.get("all_required_pass") is True else "NOT_PROMOTED_DIAGNOSTIC")
    all_differences = sorted({difference for pair in pairs
                              for difference in pair["integrity"]["nondeterministic_or_topology_differences"]})
    hard = {}
    for metric, threshold_key in (("ttft_ms", "ttft_strictly_below"),
                                  ("ttfa_ms", "ttfa_strictly_below"),
                                  ("first_image_ms", "first_image_strictly_below"),
                                  ("i2v_playable_ms", "i2v_playable_strictly_below")):
        value = aggregates[f"pooled-pooled-after"][metric]
        threshold = prereg["hard_latency_thresholds_ms"][threshold_key]
        hard[metric] = {"value_ms": value, "strictly_below_ms": threshold,
                        "result": "MET" if value is not None and value < threshold else "NOT_MET"}
    scorecard = {
        "format": "umminfer-ns01-three-gpu-parallel-scorecard-v1",
        "official_base_commit": prereg["official_base_commit"],
        "candidate": candidate,
        "preregistration_sha256": legacy.file_sha(args.preregistration),
        "golden_preregistration_sha256": legacy.file_sha(args.golden_preregistration),
        "topology": prereg["topologies"], "arms": topology_arms, "legacy_arms": legacy_arms,
        "pairs": pairs, "aggregates": aggregates,
        "paired_improvement": {
            "pooled_median_ttfa_reduction_fraction": ttfa_gain,
            "pooled_median_first_image_reduction_fraction": image_gain,
            "every_pair_ttfa_improved": every_ttfa, "first_image_nonregression": image_nonreg,
            "latency_gate_pass": latency_pass, "content_media_lifecycle_integrity_pass": integrity_pass,
            "required_controls_pass": controls.get("all_required_pass") is True,
            "nondeterministic_or_topology_differences": all_differences,
            "expected_ordering_differences": [dict(item, case=pair["case"], repetition=pair["repetition"])
                                               for pair in pairs
                                               for item in pair["integrity"]["expected_ordering_differences"]],
        },
        "controls": controls, "promotion_decision": promotion,
        "hard_thresholds_after": hard, "full_ns01": "NOT_MET",
        "human_perceptual_evaluation": "NOT_RUN", "resident_service": "NOT_CONTACTED",
        "deployment": "NOT_RUN", "all_outliers_retained": True,
        "retained_negative_attempts": negative_attempts(args.negative_root),
        "all_failure_count": sum(len(arm["failures"]) for arm in legacy_arms.values()),
    }
    write_json(args.out, scorecard)
    print(json.dumps({"promotion_decision": promotion,
                      "paired_improvement": scorecard["paired_improvement"],
                      "hard_thresholds_after": hard, "all_failure_count": scorecard["all_failure_count"]},
                     sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--golden-preregistration", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--controls")
    parser.add_argument("--negative-root")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
