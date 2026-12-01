#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent raw NS-03 routing/history scorer for the three-device control."""
import argparse
import re
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import ns03_routing_verify as raw  # noqa: E402

BASELINE = {
    "development": {"routing_correct": 15, "followup_correct": 5, "redundant_visual_cases": 1,
                    "classes": {"text": 5, "static": 2, "dynamic": 3, "followup": 5}},
    "heldout": {"routing_correct": 17, "followup_correct": 5, "redundant_visual_cases": 0,
                "classes": {"text": 5, "static": 4, "dynamic": 3, "followup": 5}},
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")


def compute(suite_path, development, heldout, candidate_path):
    suite = raw.read_json(suite_path)
    require(suite.get("format") == "umminfer-ns03-routing-suite-v1" and
            len(suite.get("cases", [])) == 40 and
            len({case.get("id") for case in suite["cases"]}) == 40,
            "frozen NS-03 suite identity mismatch")
    candidate = raw.read_json(candidate_path)
    results = []
    identities = {}
    raw_hashes = {}
    native_non_eos = {}
    for population, run_dir in (("development", development), ("heldout", heldout)):
        report = raw.read_json(run_dir / "report.json")
        identity = raw.read_json(run_dir / "run-identity.json")
        require(identity["execution_commit"] == candidate["execution_commit"] and
                identity["source_sha256"] == candidate["source_sha256"] and
                identity["arm"] == "after" and identity["initial_history"] is True and
                identity["three_gpu_residency"] is True and
                identity["topology"] == candidate["topology"], f"identity mismatch: {population}")
        require(report["health_final"]["in_flight"] == 0, f"health not settled: {population}")
        for device in ("0", "1", "7"):
            for point in ("before", "after_cleanup"):
                observed = report["gpu_devices"][device][point]
                require(observed["index"] == int(device) and observed["memory_used_mib"] <= 16 and
                        observed["utilization_percent"] == 0, f"GPU {device} not idle: {population}:{point}")
        for item in identity["binaries"].values():
            require(raw.sha_file(item["path"]) == item["sha256"] and
                    Path(item["path"]).stat().st_size == item["bytes"], "binary identity changed")
        identities[population] = raw.sha_file(run_dir / "run-identity.json")
        raw_hashes[population] = raw.sha_file(run_dir / "report.json")
        cap_rows = []
        cap_pattern = re.compile(
            r"tts request request_id=(\S+).*?codec_frames=(\d+) natural_eos=0"
            r" samples=(\d+).*?elapsed_ms=(\d+)")
        for line in (run_dir / "tts.log").read_text(errors="replace").splitlines():
            match = cap_pattern.search(line)
            if match:
                cap_rows.append({"request_id": match.group(1),
                                 "codec_frames": int(match.group(2)),
                                 "pcm_bytes": int(match.group(3)) * 2,
                                 "native_elapsed_ms": int(match.group(4))})
        native_non_eos[population] = {"log_sha256": raw.sha_file(run_dir / "tts.log"),
                                      "count": len(cap_rows), "legs": cap_rows}
        reported = {row["case_id"]: row for row in report["cases"]}
        native_bindings = {}
        for case in suite["cases"]:
            if case["population"] != population:
                continue
            case = dict(case)
            case["_expected"] = [suite["classes"][case["class"]]["images"],
                                 suite["classes"][case["class"]]["videos"]]
            setup = None
            if case["class"] == "followup":
                setup = raw.raw_case(case, run_dir, "setup", "ffmpeg", initial_history=True,
                                     require_capture=True,
                                     reported_record=reported[case["id"]]["setup"],
                                     native_request_bindings=native_bindings)
                raw.compare_public_record(setup, reported[case["id"]]["setup"],
                                          f"{population}/{case['id']}/setup")
            answer = raw.raw_case(case, run_dir, "answer", "ffmpeg", initial_history=True,
                                  require_capture=True, setup_record=setup,
                                  reported_record=reported[case["id"]],
                                  native_request_bindings=native_bindings)
            raw.compare_public_record(answer, reported[case["id"]], f"{population}/{case['id']}")
            evaluated = raw.evaluate(case, answer, setup)
            evaluated.update({"population": population, "class": case["class"],
                              "_case": case, "_record": answer})
            results.append(evaluated)
    require(len(results) == 40, "frozen NS-03 case count mismatch")
    aggregates = {}
    failures = []
    for population in ("development", "heldout", "all"):
        overall = raw.aggregate(results, population)
        classes = {kind: raw.aggregate(results, population, kind)
                   for kind in ("text", "static", "dynamic", "followup")}
        aggregates[population] = {"overall": overall, "classes": classes}
        if population != "all":
            baseline = BASELINE[population]
            if overall["routing_correct"] < baseline["routing_correct"]:
                failures.append(population + ":routing_regressed")
            if overall["followup_correct"] < baseline["followup_correct"]:
                failures.append(population + ":followup_context_regressed")
            if overall["redundant_visual_cases"] > baseline["redundant_visual_cases"]:
                failures.append(population + ":redundant_visual_regressed")
            for kind, minimum in baseline["classes"].items():
                if classes[kind]["routing_correct"] < minimum:
                    failures.append(f"{population}:{kind}:routing_regressed")
    overall = aggregates["all"]["overall"]
    if overall["media_error_cases"] != 0:
        failures.append("all:media_decode_failures")
    misses = [{key: value for key, value in row.items() if not key.startswith("_")}
              for row in results if not row["routing_correct"] or not row["end_to_end_correct"]
              or row["redundant_visual_case"] or row.get("followup_correct") is False]
    scorecard = {
        "format": "umminfer-ns01-three-gpu-ns03-control-v1",
        "candidate_execution_commit": candidate["execution_commit"],
        "topology": candidate["topology"], "run_identity_sha256": identities,
        "raw_report_sha256": raw_hashes,
        "native_tts_non_eos": native_non_eos,
        "case_results": [{key: value for key, value in row.items() if not key.startswith("_")}
                         for row in results],
        "aggregates": aggregates, "accepted_current_baseline": BASELINE,
        "failures": failures, "pass": not failures, "misses": misses,
        "routing_accuracy": overall["routing_accuracy"],
        "redundant_visual_rate": overall["redundant_visual_rate"],
        "followup_accuracy": overall["followup_accuracy"],
        "rubric_hard_ideal_90_percent": overall["routing_accuracy"] >= 0.9,
        "physical_perceptual_quality": "NOT_RUN", "deployment": "NOT_RUN",
    }
    return scorecard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--scorecard", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    computed = compute(args.suite, args.development, args.heldout, args.candidate)
    if args.scorecard:
        recorded = raw.read_json(args.scorecard)
        require(recorded == computed, "recorded NS-03 scorecard differs from independent raw reconstruction")
        report = {"format": "umminfer-ns01-three-gpu-ns03-independent-v1", "status": "PASS",
                  "scorecard_sha256": raw.sha_file(args.scorecard),
                  "routing_accuracy": computed["routing_accuracy"],
                  "redundant_visual_rate": computed["redundant_visual_rate"],
                  "followup_accuracy": computed["followup_accuracy"],
                  "non_regression_pass": computed["pass"],
                  "native_tts_non_eos_counts": {name: value["count"]
                                                for name, value in computed["native_tts_non_eos"].items()},
                  "rubric_hard_ideal_90_percent": computed["rubric_hard_ideal_90_percent"],
                  "physical_perceptual_quality": "NOT_RUN"}
        write_json(args.out, report)
        print(json.dumps(report, sort_keys=True))
    else:
        write_json(args.out, computed)
        print(json.dumps({"pass": computed["pass"], "routing_accuracy": computed["routing_accuracy"],
                          "redundant_visual_rate": computed["redundant_visual_rate"],
                          "followup_accuracy": computed["followup_accuracy"],
                          "failures": computed["failures"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
