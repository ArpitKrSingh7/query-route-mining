"""Check frozen measurements, nested support thresholds and nonuniform path supports."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3

PROJECT = Path(__file__).resolve().parents[2]


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(project=PROJECT, source="artifacts/mining/v4"):
    project = Path(project).resolve()
    folder = (project / source).resolve()
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if audit["pilot"]:
        raise ValueError("A final campaign, not a pilot, is required")
    for relative, expected in audit["input_sha256"].items():
        if file_sha(project / relative) != expected:
            raise ValueError("Input/code checksum mismatch: " + relative)
    for relative, expected in audit["output_sha256"].items():
        if file_sha(folder / relative) != expected:
            raise ValueError("Output checksum mismatch: " + relative)
    runs = json.loads((folder / "runs.json").read_text(encoding="utf-8"))
    expected_count = len(audit["config"]["algorithms"]) * len(audit["config"]["support_counts"]) * audit["config"]["repetitions"]
    resource_statuses = {"timeout", "output_limit", "out_of_memory"}
    if any(run["status"] not in resource_statuses | {"complete"} for run in runs):
        raise ValueError("Unexpected miner failure remains unresolved")
    for support in audit["config"]["support_counts"]:
        completed_algorithms = set()
        for algorithm in audit["config"]["algorithms"]:
            group = [run for run in runs if run["support_count"] == support and run["algorithm"] == algorithm]
            if len(group) == audit["config"]["repetitions"] and all(run["status"] == "complete" for run in group):
                completed_algorithms.add(algorithm)
            elif not group or group[-1]["status"] not in resource_statuses or len(group) > audit["config"]["repetitions"]:
                raise ValueError("Incomplete measurement configuration without a recorded resource limit")
        if len(completed_algorithms) < 2:
            raise ValueError("Fewer than two full independent implementations agree at a threshold")
    for run in runs:
        if run["status"] != "complete":
            continue
        common = audit["common_outputs"][str(run["support_count"])]
        if run["canonical_sha256"] != common["canonical_sha256"] or run["patterns"] != common["patterns"]:
            raise ValueError("A measured run differs from the common output")
        if run["peak_working_set_bytes"] is None:
            raise ValueError("OS peak process memory was not measured")
    thresholds = sorted(audit["config"]["support_counts"], reverse=True)
    nested = []
    for high, low in zip(thresholds, thresholds[1:]):
        with closing(sqlite3.connect(folder / f"patterns-s{high}.sqlite")) as connection:
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute("ATTACH DATABASE ? AS lower", (str(folder / f"patterns-s{low}.sqlite"),))
            difference = connection.execute("SELECT a,b,c,support FROM main.patterns EXCEPT SELECT a,b,c,support FROM lower.patterns LIMIT 1").fetchone()
            if difference is not None:
                raise ValueError(f"Support pools are not nested consistently: {high} -> {low}")
        nested.append([high, low])
    api = runpy.run_path(str(project / "scripts/phase_5/benchmark_miners.py"))
    config, _, tool, _, _ = api["load_inputs"](project)
    out = project / "artifacts/mining" / ("checks-" + folder.name)
    out.mkdir(exist_ok=False)
    # Unlike identical-row fixtures, this path has decreasing counts down the tree.
    # It checks the corrected FP-Growth support calculation as well as enumeration.
    transactions = [tuple(range(1, last + 1)) for last in (32, 24, 16, 8)]
    input_path = out / "nested-path.txt"
    input_path.write_text("".join(" ".join(map(str, row)) + "\n" for row in transactions), encoding="utf-8")
    expected = api["apriori_reference"](transactions, 1, 3)
    fixture_checks = []
    for algorithm in config["algorithms"]:
        record, raw = api["run_miner"](project, tool, config, out, algorithm, 1, input_path, len(transactions), "nested-path-" + algorithm)
        if record["status"] != "complete":
            raise ValueError("Nonuniform path regression failed: " + algorithm)
        database = out / (algorithm + ".sqlite")
        normalized = api["normalize_output"](raw, database, 1, len(transactions), 3, set(range(1, 33)))
        if api["fixture_patterns"](database) != expected:
            raise ValueError("Nonuniform path support/count mismatch: " + algorithm)
        fixture_checks.append({"algorithm": algorithm, **normalized})
    result = {"source_audit_sha256": file_sha(folder / "audit.json"), "requested_measurements": expected_count,
              "successful_measurements_checked": sum(run["status"] == "complete" for run in runs),
              "resource_limited_measurements": sum(run["status"] in resource_statuses for run in runs),
              "nested_threshold_pairs_checked": nested, "nonuniform_path_regressions": fixture_checks,
              "validation_data_read": False, "test_data_read": False,
              "verification_script_sha256": file_sha(Path(__file__)),
              "output_sha256": {p.relative_to(out).as_posix(): file_sha(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "verification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/mining/v4")
    args = parser.parse_args()
    verify(source=args.source)
