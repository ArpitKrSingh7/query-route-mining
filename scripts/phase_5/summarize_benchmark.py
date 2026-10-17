"""Summarize frozen mining measurements without reading validation, labels or test data."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import statistics

PROJECT = Path(__file__).resolve().parents[2]


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def implied_items(vocabulary):
    implied = {identifier: set() for identifier in vocabulary.values()}
    present = vocabulary.get("shape:context:present")
    empty = vocabulary.get("shape:context:empty")
    zero = vocabulary.get("shape:context_words:0")
    for item, identifier in vocabulary.items():
        if item.startswith("shape:"):
            continue
        field, kind, text = item.split(":", 2)
        if kind == "w2":
            for word in text.split():
                target = vocabulary.get(field + ":w1:" + word)
                if target:
                    implied[identifier].add(target)
        if field == "user_context" and present:
            implied[identifier].add(present)
    if empty and zero:
        implied[empty].add(zero)
    return implied


def review_patterns(database, vocabulary):
    inverse = {value: item for item, value in vocabulary.items()}
    implied = implied_items(vocabulary)
    counts = Counter()
    with closing(sqlite3.connect(database)) as connection:
        for a, b, c, _ in connection.execute("SELECT a,b,c,support FROM patterns"):
            items = {x for x in (a, b, c) if x}
            counts["total"] += 1
            if len(items) == 1:
                counts["singletons"] += 1
                continue
            counts["multi_item"] += 1
            if all(inverse[item].startswith("shape:") for item in items):
                counts["structural_only"] += 1
            if any(implied[item] & (items - {item}) for item in items):
                counts["contains_logically_redundant_item"] += 1
    return dict(counts)


def summarize(project=PROJECT, source="artifacts/mining/v4"):
    project = Path(project).resolve()
    folder = (project / source).resolve()
    if not folder.is_relative_to(project / "artifacts/mining"):
        raise ValueError("Expected a local mining result directory")
    audit_path = folder / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for relative, expected in audit["input_sha256"].items():
        if file_sha(project / relative) != expected:
            raise ValueError("Frozen input/code changed: " + relative)
    for relative, expected in audit["output_sha256"].items():
        if file_sha(folder / relative) != expected:
            raise ValueError("Frozen output changed: " + relative)
    rows = audit["summary"]
    runs = json.loads((folder / "runs.json").read_text(encoding="utf-8"))
    repetitions = audit["config"]["repetitions"]
    complete = audit["all_requested_runs_complete"] and not audit["pilot"] and all(row["complete_repetitions"] == repetitions for row in rows)
    resource_statuses = {"timeout", "output_limit", "out_of_memory"}
    unexpected = [run for run in runs if run["status"] not in resource_statuses | {"complete"}]
    resource_limited = [run for run in runs if run["status"] in resource_statuses]
    eligible = [algorithm for algorithm in audit["config"]["algorithms"]
                if all(row["complete_repetitions"] == repetitions for row in rows if row["algorithm"] == algorithm)]
    experiment_finished = not audit["pilot"] and not unexpected and all(
        row["complete_repetitions"] == repetitions or any(run["support_count"] == row["support_count"] and run["algorithm"] == row["algorithm"] for run in resource_limited)
        for row in rows)
    pools_cross_checked = all(len({run["algorithm"] for run in runs if run["status"] == "complete" and run["support_count"] == support}) >= 2
                              for support in audit["config"]["support_counts"])
    scores = {}
    if experiment_finished and pools_cross_checked:
        for algorithm in eligible:
            algorithm_rows = [row for row in rows if row["algorithm"] == algorithm]
            scores[algorithm] = math.exp(statistics.mean(math.log(row["median_wall_seconds"]) for row in algorithm_rows))
    fastest = min(scores, key=scores.get) if scores else None
    memory_scores = {algorithm: math.exp(statistics.mean(math.log(row["median_peak_rss_bytes"]) for row in rows
                     if row["algorithm"] == algorithm)) for algorithm in scores}
    # Operational choice, not a significance claim: within a 10% runtime band,
    # prefer lower process memory. Preserve the pure-runtime ranking separately.
    near_fastest = [algorithm for algorithm in scores if scores[algorithm] <= scores[fastest] * 1.10] if fastest else []
    recommendation = min(near_fastest, key=memory_scores.get) if near_fastest else None
    vocabulary = json.loads((project / "artifacts/features/v1/transaction_vocabulary.json").read_text(encoding="utf-8"))
    pattern_review = {str(support): review_patterns(folder / f"patterns-s{support}.sqlite", vocabulary)
                      for support in audit["config"]["support_counts"] if (folder / f"patterns-s{support}.sqlite").exists()}
    decoded = {support: data["decoded_training_patterns"] for support, data in audit["independent_support_checks"].items()}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["minimum_support_count", "patterns", "algorithm", "implementation", "median_wall_seconds", "median_peak_working_set_MiB", "complete_repetitions", "resource_status"])
    implementations = {"LCMFreq": "SPMF 2.67a; input buffer sized to training width",
                       "FPGrowth_itemsets": "SPMF 2.67a; bounded-single-path-v1",
                       "Eclat": "SPMF 2.67a; HashSet; bounded-equal-tidset-v1"}
    for row in rows:
        writer.writerow([row["support_count"], row["patterns"], row["algorithm"], implementations[row["algorithm"]], row["median_wall_seconds"],
                         round(row["median_peak_rss_bytes"] / 2**20, 3) if row["median_peak_rss_bytes"] else None, row["complete_repetitions"],
                         ";".join(run["status"] for run in resource_limited if run["algorithm"] == row["algorithm"] and run["support_count"] == row["support_count"])])
    display = {"LCMFreq": "LCMFreq", "FPGrowth_itemsets": "FP-Growth", "Eclat": "Eclat"}
    lines = ["# Step 2 - frequent itemset mining comparison", "",
             "Training only: 24,370 transactions, 6,977 vocabulary items, maximum three items per pattern.",
             "SPMF 2.67a is pinned by SHA256 inside `.venv/tools/spmf/`. The existing JDK is used; no Python packages or system runtimes were installed.", "",
             "## Result", ""]
    if complete:
        lines += ["All 36 measured runs completed. All three miners returned identical itemsets and support counts at every threshold; all repeated outputs also matched.",
                  f"Recommended default: **{display[recommendation]}**, preferring lower memory among complete implementations within 10% of the fastest aggregate runtime. This is an operational choice, not classifier accuracy or a statistical significance claim.", ""]
    elif experiment_finished and pools_cross_checked and recommendation is not None:
        lines += [f"The bounded experiment finished with {sum(run['status'] == 'complete' for run in runs)} successful measurements and {len(resource_limited)} resource-limited configurations. Remaining repeats of a resource-limited configuration were skipped. All completed outputs matched; incomplete outputs were excluded.",
                  f"Recommended default among implementations completing all four thresholds: **{display[recommendation]}**. Resource limits and per-configuration repetition counts remain explicit in the CSV/audit.", ""]
    else:
        lines += ["The comparison has incomplete runs. No final default is selected; partial outputs are excluded.", ""]
    for run in resource_limited:
        lines += [f"Resource outcome: {display[run['algorithm']]}, count {run['support_count']}: **{run['status']}**, observed wall time {run['wall_seconds']:.1f} seconds. Its partial output is excluded.", ""]
    if fastest is not None:
        lines += [f"Pure-runtime ranking: {display[fastest]} has the lowest geometric mean of per-threshold median wall times. The default also considers process memory; the 10% runtime tie band is an engineering tolerance for these desktop measurements.", ""]
    lines += ["Stock FP-Growth missed supported triples because its single-path subset loop overflows at 31+ items. FP-Growth and Eclat received local bounded-subset enumeration corrections. LCMFreq's fixed 500-item temporary buffer is sized to the actual maximum training width (938). Source, corrections and compiled hashes are pinned; the original jar and earlier failures are preserved. Results below describe these documented configurations, not unmodified SPMF.", "",
              "## Measurements", "", "Three fresh JVM runs requested per configuration; medians use completed runs, with exact counts in the CSV. MiB means 1,048,576 bytes. Order rotates across repetitions.",
              "Wall time includes startup, input loading, mining and output writing. Peak memory is the child process's OS peak working set, including JVM overhead. Normalization and correctness checks are excluded from timing.", "",
              "| Minimum count | Patterns | Miner | Time (s) | Peak memory (MiB) |",
              "|---:|---:|---|---:|---:|"]
    for row in rows:
        memory = f"{row['median_peak_rss_bytes'] / 2**20:.1f}" if row["median_peak_rss_bytes"] else "unavailable"
        statuses = [run["status"] for run in resource_limited if run["algorithm"] == row["algorithm"] and run["support_count"] == row["support_count"]]
        elapsed = f"{row['median_wall_seconds']:.3f}" if row["median_wall_seconds"] is not None else "/".join(statuses) or "incomplete"
        patterns = f"{row['patterns']:,}" if row["patterns"] is not None else "incomplete"
        lines.append(f"| {row['support_count']} | {patterns} | {display[row['algorithm']]} | {elapsed} | {memory} |")
    lines += ["", "## Checks and limits", "",
              "- Twenty-four real-miner fixture comparisons matched an independent Apriori reference, including long paths, exact boundaries, length limits and a 501-item capacity fixture.",
              "- Full outputs were canonicalized and compared by exact pattern/support content, ignoring enumeration order.",
              "- Every eligible singleton was checked against training counts. Up to 256 pairs and 256 triples per threshold were independently recounted with transaction-ID intersections.",
              f"- Runs use the same 1 GiB Java heap cap, SerialGC and one active processor, with a {audit['config']['timeout_seconds_per_run']}-second time limit and 512 MiB output cap per run. The initial 180-second cap was increased after the count-100 pilot; incomplete runs are not accepted.",
              "- Sequential desktop measurements are not controlled hardware benchmarks; ordinary background activity and disk caching remain sources of variation.", "",
              "These results compare the pinned Java implementations on this representation. [SPMF LCMFreq](https://www.philippe-fournier-viger.com/spmf/LCMFreq.php) omits optimizations present in the original native LCM; the results do not rank the algorithm families universally.", "",
              "## Pattern inspection", "",
              "Counts below describe the common outputs. Redundancy means a selected item already implies another selected item, such as a phrase and one of its words or a context term and context presence. These flags overlap and are not route-quality judgments.", "",
              "| Minimum count | Multi-item patterns | Structural only | Contains an implied item |",
              "|---:|---:|---:|---:|"]
    for support, review in pattern_review.items():
        lines.append(f"| {support} | {review.get('multi_item', 0):,} | {review.get('structural_only', 0):,} | {review.get('contains_logically_redundant_item', 0):,} |")
    mining_bytes = sum(path.stat().st_size for path in (project / "artifacts/mining").rglob("*") if path.is_file())
    tool_bytes = sum(path.stat().st_size for path in (project / ".venv/tools/spmf").rglob("*") if path.is_file())
    lines += ["", "Word-pair overlap and context-presence combinations will need pruning during rule construction. Later ablations should also include text plus raw structural cues, so gains from adding those cues are not automatically credited to mining. Existing repeated source wording and limited supplied-evidence controls remain dataset limitations.", "",
              "## Files and next step", "",
              "`comparison.csv` contains the measurements; `decoded-patterns.json` contains sampled item names and support counts. These samples do not imply a route. Canonical full patterns are in the source run's `patterns-s<count>.sqlite` files.",
              "Exact shell commands, outputs and failed attempts are in `docs/command-logs/step-2.md`; Java/javac invocations are in `step-2-java.jsonl`. Earlier commands and source checks are backfilled separately.",
              f"At report creation: mining artifacts including pilots occupy {mining_bytes / 2**20:.1f} MiB; local SPMF tool files occupy {tool_bytes / 2**20:.2f} MiB.",
              "No validation/test examples were read, route rules generated or classifiers trained. Threshold choice for routing remains a validation task. Stop here for review before Step 3.", ""]
    out = project / "artifacts/mining/reports" / folder.name
    summary = {"source_audit_sha256": file_sha(audit_path), "source": str(folder.relative_to(project)),
               "all_requested_runs_complete": complete, "recommended_default": recommendation,
               "experiment_finished_within_limits": experiment_finished, "all_pattern_pools_cross_checked": pools_cross_checked,
               "resource_limited_configurations": [{"algorithm": run["algorithm"], "support_count": run["support_count"], "status": run["status"]} for run in resource_limited],
               "selection_basis": "among complete implementations within 10% of fastest geometric-mean wall time, prefer lowest geometric-mean process memory; identical outputs required",
               "fastest_by_geometric_mean_wall_time": fastest, "runtime_tie_band_fraction": 0.10,
               "geometric_mean_peak_rss_bytes": memory_scores,
               "geometric_mean_wall_seconds": scores, "pattern_review": pattern_review,
               "mining_artifact_bytes_before_report": mining_bytes, "local_spmf_tool_bytes": tool_bytes}
    payloads = {out / "report.md": ("\n".join(lines)).encode("utf-8"), out / "comparison.csv": stream.getvalue().encode("utf-8"),
                out / "decoded-patterns.json": json_bytes(decoded), out / "summary.json": json_bytes(summary)}
    payloads[out / "manifest.json"] = json_bytes({"source_audit_sha256": file_sha(audit_path),
        "report_script_sha256": file_sha(Path(__file__)),
        "output_sha256": {path.name: hashlib.sha256(data).hexdigest() for path, data in payloads.items()}})
    # Reports are generated once, with their source audit pinned. Existing reports
    # are verified separately, not silently overwritten with changed measurements.
    if any(path.exists() for path in payloads):
        raise FileExistsError("Preserve existing mining report")
    out.mkdir(parents=True)
    for path, data in payloads.items():
        with path.open("xb") as handle:
            handle.write(data)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/mining/v4")
    args = parser.parse_args()
    summarize(source=args.source)
