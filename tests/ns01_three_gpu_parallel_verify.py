#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent raw-evidence verifier for the NS-01 three-device paired bundle.

This process imports only the earlier independent NS-01 transport/PCM verifier,
never either topology producer. It redecodes every arm and recomputes topology,
content identity, overlap, latency, threshold, promotion, controls, and manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import ns01_streaming_opening_verify as legacy_verify  # noqa: E402

NAMES = tuple(f"{case}-r{rep}-{arm}" for case in ("chinese", "english")
              for rep in (1, 2) for arm in ("before", "after"))
METRICS = ("ttft_ms", "first_tts_submit_ms", "ttfa_ms", "first_image_ms",
           "i2v_first_public_chunk_ms", "i2v_playable_ms")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def median(values):
    values = [value for value in values if value is not None]
    return None if not values else round(statistics.median(values), 3)


def interval(start, end):
    return None if start is None or end is None else [start, end]


def overlap(left, right):
    if left is None or right is None:
        return 0.0
    return round(max(0.0, min(left[1], right[1]) - max(left[0], right[0])), 3)


def relative(rows, origin):
    return None if not rows else round((rows[0]["observed_monotonic_ns"] - origin) / 1e6, 3)


def verify_topology(bundle, name, raw, legacy, expected):
    require(raw["topology"] == expected["topology"] ==
            ("serial" if raw["arm"] == "before" else "parallel"), f"topology mismatch: {name}")
    require(raw["physical_mapping"] == expected["physical_mapping"], f"mapping mismatch: {name}")
    require(raw["request_temperature"] == expected["request_temperature"] ==
            ("cold-first" if raw["repetition"] == 1 else "warm-second"), f"cold/warm mismatch: {name}")
    require(raw["stage_switch_count"] == expected["stage_switch_count"] ==
            len(raw["manager"]["switches"]), f"switch count mismatch: {name}")
    require(raw["manager"]["switches"] == expected["stage_switches"], f"switch list mismatch: {name}")
    taps = load(bundle / name / "native-taps.json")
    require(legacy_verify.file_sha(bundle / name / "native-taps.json") ==
            expected["raw"]["native_taps_sha256"], f"native tap hash mismatch: {name}")
    processes = raw["stage_lifecycle"]["processes"]
    require(processes == load(bundle / name / "processes.json"), f"process binding mismatch: {name}")
    require(sha(processes) == expected["raw"]["processes_sha256"], f"process hash mismatch: {name}")
    events = raw["stage_lifecycle"]["events"]
    require(events == load(bundle / name / "stage-events.json"), f"stage-event binding mismatch: {name}")
    require(sha(events) == expected["raw"]["stage_events_sha256"], f"stage-event hash mismatch: {name}")
    require(raw["gpu"] == expected["gpu"] == load(bundle / name / "gpu.json"), f"GPU evidence mismatch: {name}")
    for gpu in ("0", "1", "7"):
        require(raw["gpu"][gpu]["before"]["memory_used_mib"] <= 16 and
                raw["gpu"][gpu]["before"]["utilization_percent"] == 0, f"GPU {gpu} not idle before: {name}")
        samples = raw["gpu"][gpu]["after_cleanup_samples"]
        require(len(samples) >= 3 and all(row["memory_used_mib"] <= 16 and
                row["utilization_percent"] == 0 for row in samples[-3:]),
                f"GPU {gpu} not idle after: {name}")
    for proc in processes:
        require(proc["stop_monotonic_ns"] is not None and
                (proc["returncode"] == 0 or (proc["name"] == "server" and proc["returncode"] == -15)),
                f"owned process did not stop cleanly: {name}:{proc['name']}")
    projected_processes = [{"name": p["name"], "pid": p["pid"], "argv_sha256": p["argv_sha256"],
                            "start_monotonic_ns": p["start_monotonic_ns"],
                            "ready_monotonic_ns": p["ready_monotonic_ns"],
                            "stop_monotonic_ns": p["stop_monotonic_ns"], "returncode": p["returncode"]}
                           for p in processes]
    require(projected_processes == expected["processes"], f"process projection mismatch: {name}")
    counts = {}
    for proc in processes:
        counts[proc["name"]] = counts.get(proc["name"], 0) + 1
    require(counts == expected["process_start_counts"], f"process start counts mismatch: {name}")
    origin = raw["interactive_timings"]["capture_origin_monotonic_ns"]
    native = {}
    for stage in ("vlm", "image", "tts", "video"):
        submits = [row for row in taps[stage] if row.get("message_type") == "submit"]
        native[stage + "_submit_ms"] = relative(submits, origin)
    streams = [row for row in taps["tts_output"] if row.get("message_type") == "stream"]
    terminals = [row for row in taps["tts_output"] if row.get("message_type") == "complete"]
    native["first_native_pcm_ms"] = relative(streams, origin)
    native["last_native_tts_terminal_ms"] = None if not terminals else round(
        (max(row["observed_monotonic_ns"] for row in terminals) - origin) / 1e6, 3)
    require(native == expected["native_stage_timings_ms"], f"native timing mismatch: {name}")
    require(native["first_native_pcm_ms"] == round(raw["first_native_pcm_ms"], 3),
            f"first native PCM mismatch: {name}")
    vlm = interval(legacy["measurements"]["ttft_ms"], legacy["measurements"]["last_vlm_text_ms"])
    tts = interval(native["first_native_pcm_ms"], native["last_native_tts_terminal_ms"])
    image = interval(native["image_submit_ms"], legacy["measurements"]["first_image_ms"])
    video = interval(native["video_submit_ms"], legacy["measurements"]["i2v_playable_ms"])
    overlaps = {"vlm_tts_ms": overlap(vlm, tts), "vlm_image_ms": overlap(vlm, image),
                "tts_image_ms": overlap(tts, image), "tts_video_ms": overlap(tts, video),
                "image_video_ms": overlap(image, video)}
    require(overlaps == expected["stage_overlap_ms"], f"stage overlap mismatch: {name}")
    completes = [event for event in load(bundle / name / "public-record.json")["events"]
                 if event.get("type") == "complete"]
    require(len(completes) == 1, f"public terminal count mismatch: {name}")
    total = completes[0].get("source_event_tick") / 1e6
    require(total == raw["total_complete_ms"] == expected["total_complete_ms"],
            f"total completion mismatch: {name}")
    require(raw["health_final"] == expected["health_final"] and
            raw["health_final"].get("in_flight") == 0, f"health mismatch: {name}")
    return {"stage_switches": raw["stage_switch_count"],
            "processes": len(processes), "vlm_tts_overlap_ms": overlaps["vlm_tts_ms"]}


def semantic_slots(raw):
    fields = ("slot_id", "slot_index", "media_type", "stage", "prompt", "text_offset",
              "continuity_mode", "anchor_slot_index", "anchor_explicit")
    return [{key: slot.get(key) for key in fields} for slot in raw["visual_slots"]]


def identity(raw, arm):
    return {"clean_text_sha256": raw["clean_text_sha256"], "visual_slots_sha256": sha(semantic_slots(raw)),
            "source_sha256": None if raw["source"] is None else raw["source"]["sha256"],
            "video_sha256": None if raw["video"] is None else raw["video"]["sha256"],
            "video_anchor_sha256": None if raw["video"] is None else raw["video"].get("anchor_sha256"),
            "public_pcm_sha256": arm["pcm"]["public_sha256"],
            "per_leg_pcm_sha256": sha([{"request_ordinal": row["ordinal"],
                                        "pcm_sha256": row["pcm_sha256"], "natural_eos": row["natural_eos"]}
                                       for row in arm["tts_legs"]])}


def verify_pairs(bundle, scorecard):
    pairs = []
    for case in ("chinese", "english"):
        for rep in (1, 2):
            before_raw = load(bundle / f"{case}-r{rep}-before" / "arm.json")
            after_raw = load(bundle / f"{case}-r{rep}-after" / "arm.json")
            before = scorecard["legacy_arms"][f"{case}-r{rep}-before"]
            after = scorecard["legacy_arms"][f"{case}-r{rep}-after"]
            timing = {}
            for metric in METRICS:
                old, new = before["measurements"].get(metric), after["measurements"].get(metric)
                timing[metric] = {"before_ms": old, "after_ms": new,
                                  "after_minus_before_ms": None if old is None or new is None else round(new-old, 3)}
            old_id, new_id = identity(before_raw, before), identity(after_raw, after)
            differences = [key for key in old_id if old_id[key] != new_id[key]]
            failures = ["NONDETERMINISTIC_OR_TOPOLOGY_CONTENT_DIFFERENCE:" + key for key in differences]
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
            for raw, arm in ((before_raw, before), (after_raw, after)):
                if arm["terminal_state"] != "completed":
                    failures.append("PUBLIC_TERMINAL_NOT_COMPLETE:" + case)
                if raw["health_final"].get("in_flight") != 0:
                    failures.append("FINAL_IN_FLIGHT_NONZERO:" + case)
                if arm["content"]["tag_leaks"] or arm["pcm"]["native_tts_tag_leaks"]:
                    failures.append("TAG_OR_DIRECTIVE_LEAK:" + case)
                for leg in arm["tts_legs"]:
                    for key in ("natural_eos", "native_chunk_order_exact", "public_pcm_exact",
                                "native_terminal_success", "terminal_wav_exact", "producer_join_exact"):
                        if not leg[key]:
                            failures.append(f"TTS_{key.upper()}:{leg['request_id']}")
                    if leg["native_terminal_count"] != 1:
                        failures.append(f"TTS_TERMINAL_COUNT:{leg['request_id']}")
                if arm["pcm"]["unowned_public_chunks"]:
                    failures.append("UNOWNED_PUBLIC_PCM:" + case)
            integrity = {"pass": not failures, "failures": sorted(set(failures)),
                         "nondeterministic_or_topology_differences": differences,
                         "before_identity": old_id, "after_identity": new_id,
                         "after_only_failures": new_failures,
                         "expected_ordering_differences": ordering}
            pairs.append({"case": case, "repetition": rep,
                          "request_temperature": "cold-first" if rep == 1 else "warm-second",
                          "timing": timing, "integrity": integrity,
                          "before_stage_switches": before_raw["stage_switch_count"],
                          "after_stage_switches": after_raw["stage_switch_count"]})
    require(pairs == scorecard["pairs"], "paired content/timing/integrity mismatch")
    return pairs


def verify_decisions(scorecard, prereg, pairs):
    arms, topology = scorecard["legacy_arms"], scorecard["arms"]
    aggregates = {}
    for case in ("chinese", "english", "pooled"):
        for temp in ("cold-first", "warm-second", "pooled"):
            for arm_name in ("before", "after"):
                selected = []
                for name, arm in arms.items():
                    if case != "pooled" and arm["case"] != case:
                        continue
                    rep_temp = "cold-first" if arm["repetition"] == 1 else "warm-second"
                    if temp != "pooled" and rep_temp != temp:
                        continue
                    if arm["arm"] == arm_name:
                        selected.append((name, arm))
                key = f"{case}-{temp}-{arm_name}"
                aggregates[key] = {metric: median([arm["measurements"].get(metric)
                                                   for _, arm in selected]) for metric in METRICS}
                aggregates[key]["total_complete_ms"] = median([topology[name]["total_complete_ms"]
                    for name, arm in selected])
    require(aggregates == scorecard["aggregates"], "aggregate mismatch")
    old_ttfa = aggregates["pooled-pooled-before"]["ttfa_ms"]
    new_ttfa = aggregates["pooled-pooled-after"]["ttfa_ms"]
    old_image = aggregates["pooled-pooled-before"]["first_image_ms"]
    new_image = aggregates["pooled-pooled-after"]["first_image_ms"]
    ttfa_gain = None if old_ttfa in (None, 0) or new_ttfa is None else (old_ttfa-new_ttfa)/old_ttfa
    image_gain = None if old_image in (None, 0) or new_image is None else (old_image-new_image)/old_image
    rule = prereg["promotion_rule"]
    every_ttfa = all(pair["timing"]["ttfa_ms"]["after_ms"] is not None and
                     pair["timing"]["ttfa_ms"]["before_ms"] is not None and
                     pair["timing"]["ttfa_ms"]["after_ms"] < pair["timing"]["ttfa_ms"]["before_ms"] for pair in pairs)
    image_nonreg = all(pair["timing"]["first_image_ms"]["after_ms"] is not None and
                       pair["timing"]["first_image_ms"]["before_ms"] is not None and
                       pair["timing"]["first_image_ms"]["after_minus_before_ms"] <=
                       rule["first_image_must_not_regress_in_any_pair_by_more_than_ms"] for pair in pairs)
    integrity = all(pair["integrity"]["pass"] for pair in pairs)
    controls_pass = scorecard["controls"].get("all_required_pass") is True
    latency = (ttfa_gain is not None and ttfa_gain >= rule["minimum_pooled_median_ttfa_reduction_fraction"]
               and image_gain is not None and image_gain >=
               rule["minimum_pooled_median_first_image_reduction_fraction"] and every_ttfa and image_nonreg)
    differences = sorted({item for pair in pairs for item in
                          pair["integrity"]["nondeterministic_or_topology_differences"]})
    improvement = {"pooled_median_ttfa_reduction_fraction": ttfa_gain,
                   "pooled_median_first_image_reduction_fraction": image_gain,
                   "every_pair_ttfa_improved": every_ttfa, "first_image_nonregression": image_nonreg,
                   "latency_gate_pass": latency, "content_media_lifecycle_integrity_pass": integrity,
                   "required_controls_pass": controls_pass,
                   "nondeterministic_or_topology_differences": differences,
                   "expected_ordering_differences": [dict(item, case=pair["case"], repetition=pair["repetition"])
                                                      for pair in pairs
                                                      for item in pair["integrity"]["expected_ordering_differences"]]}
    require(improvement == scorecard["paired_improvement"], "promotion inputs mismatch")
    decision = "PROMOTED_ENGINEERING_GAIN" if latency and integrity and controls_pass else "NOT_PROMOTED_DIAGNOSTIC"
    require(decision == scorecard["promotion_decision"], "promotion decision mismatch")
    hard = {}
    for metric, threshold_key in (("ttft_ms", "ttft_strictly_below"), ("ttfa_ms", "ttfa_strictly_below"),
                                  ("first_image_ms", "first_image_strictly_below"),
                                  ("i2v_playable_ms", "i2v_playable_strictly_below")):
        value = aggregates["pooled-pooled-after"][metric]
        threshold = prereg["hard_latency_thresholds_ms"][threshold_key]
        hard[metric] = {"value_ms": value, "strictly_below_ms": threshold,
                        "result": "MET" if value is not None and value < threshold else "NOT_MET"}
    require(hard == scorecard["hard_thresholds_after"], "hard thresholds mismatch")
    require(scorecard["full_ns01"] == "NOT_MET", "full NS-01 overclaim")
    require(sum(len(arm["failures"]) for arm in arms.values()) == scorecard["all_failure_count"],
            "failure count mismatch")


def verify_negative_attempts(bundle, scorecard):
    root = bundle / "negative"
    expected = []
    if root.exists():
        for directory in sorted(path for path in root.iterdir() if path.is_dir()):
            files = {path.relative_to(directory).as_posix(): legacy_verify.file_sha(path)
                     for path in sorted(directory.rglob("*")) if path.is_file()}
            arm_path = directory / "arm.json"
            failures = load(arm_path).get("failures", []) if arm_path.exists() else [
                "pre-request or incomplete capture; see retained raw logs"]
            expected.append({"name": directory.name, "file_count": len(files),
                             "tree_sha256": sha(files), "failures": failures,
                             "accepted_measurement": False})
    require(expected == scorecard["retained_negative_attempts"], "negative-attempt projection mismatch")
    return len(expected)


def write_manifest(bundle):
    rows = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rows.append(f"{legacy_verify.file_sha(path)}  {path.relative_to(bundle).as_posix()}\n")
    (bundle / "SHA256SUMS").write_text("".join(rows))
    return len(rows)


def verify_manifest(bundle):
    bound = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        bound[name] = digest
    files = {p.relative_to(bundle).as_posix(): p for p in bundle.rglob("*")
             if p.is_file() and p.name != "SHA256SUMS"}
    require(set(bound) == set(files), "manifest file set mismatch")
    for name, path in files.items():
        require(legacy_verify.file_sha(path) == bound[name], f"manifest mismatch: {name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.write_manifest:
        count = write_manifest(args.bundle)
        print(json.dumps({"manifest_files": count, "manifest_sha256":
                          legacy_verify.file_sha(args.bundle / "SHA256SUMS")}, sort_keys=True))
        return 0
    bundle = args.bundle
    scorecard = load(bundle / "scorecard.json")
    prereg = load(bundle / "topology-preregistration.json")
    golden = load(bundle / "preregistration.json")
    candidate = load(bundle / "candidate.json")
    require(scorecard["format"] == "umminfer-ns01-three-gpu-parallel-scorecard-v1", "scorecard format")
    require(candidate == scorecard["candidate"], "candidate binding")
    require(legacy_verify.file_sha(bundle / "topology-preregistration.json") ==
            scorecard["preregistration_sha256"], "topology preregistration binding")
    require(legacy_verify.file_sha(bundle / "preregistration.json") ==
            scorecard["golden_preregistration_sha256"], "golden preregistration binding")
    cache = {"models": None, "binaries": {}}
    counts = {}
    for name in NAMES:
        expected = scorecard["legacy_arms"][name]
        counts[name] = legacy_verify.verify_arm(bundle, name, expected, golden, candidate, cache)
        raw = load(bundle / name / "arm.json")
        counts[name].update(verify_topology(bundle, name, raw, expected, scorecard["arms"][name]))
    binary_identities = [json.dumps(arm["binary_identity"], sort_keys=True)
                         for arm in scorecard["legacy_arms"].values()]
    require(len(set(binary_identities)) == 1, "paired binary identities differ")
    model_identities = [json.dumps(arm["model_identity"], sort_keys=True)
                        for arm in scorecard["legacy_arms"].values()]
    require(len(set(model_identities)) == 1, "paired model identities differ")
    pairs = verify_pairs(bundle, scorecard)
    verify_decisions(scorecard, prereg, pairs)
    negative_count = verify_negative_attempts(bundle, scorecard)
    controls = scorecard["controls"]
    entries = controls.get("entries", {})
    require(entries and controls.get("all_required_pass") ==
            all(control.get("pass") is True for control in entries.values()), "control aggregate mismatch")
    for name, control in entries.items():
        require(legacy_verify.file_sha(bundle / control["path"]) == control["sha256"],
                f"control raw hash mismatch: {name}")
        require(isinstance(control.get("pass"), bool), f"control outcome missing: {name}")
    file_count = verify_manifest(bundle)
    report = {"format": "umminfer-ns01-three-gpu-parallel-independent-verification-v1",
              "result": "PASS", "manifest_files": file_count,
              "manifest_sha256": legacy_verify.file_sha(bundle / "SHA256SUMS"),
              "scorecard_sha256": legacy_verify.file_sha(bundle / "scorecard.json"),
              "arms": counts, "promotion_decision": scorecard["promotion_decision"],
              "retained_negative_attempts": negative_count,
              "full_ns01": scorecard["full_ns01"],
              "nondeterministic_or_topology_differences":
                  scorecard["paired_improvement"]["nondeterministic_or_topology_differences"],
              "expected_ordering_differences":
                  scorecard["paired_improvement"]["expected_ordering_differences"],
              "all_required_controls_pass": controls.get("all_required_pass"),
              "human_perceptual_evaluation": "NOT_RUN"}
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        require(not args.out.exists(), f"verification output exists: {args.out}")
        args.out.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
