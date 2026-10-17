"""Compare pinned SPMF miners on training only; never generate route rules or fit classifiers.

Wall time includes JVM startup, input loading, mining and output writing. Windows
peak working set is read from the child process independently of SPMF's own heap
statistics. Output normalization and independent checks are outside timed mining.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import ctypes
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[2]


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def log_command(project, record):
    path = project / "docs/command-logs/step-2-java.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def read_transactions(path):
    result = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            items = tuple(map(int, line.split()))
            if not items or items != tuple(sorted(set(items))) or items[0] < 1:
                raise ValueError("Transactions must be nonempty, unique, sorted positive IDs")
            result.append(items)
    if not result:
        raise ValueError("Empty transaction database")
    return result


def support_fraction(support_count, rows):
    if not 1 <= support_count <= rows:
        raise ValueError("Support must be between 1 and the transaction count")
    # SPMF uses ceil(fraction*N). A half-count midpoint avoids floating-point
    # rounding accidentally turning the requested integer threshold into s+1.
    fraction = (support_count - 0.5) / rows
    text = format(fraction, ".17g")
    if math.ceil(float(text) * rows) != support_count:
        raise ValueError("Cannot represent the requested exact support cutoff")
    return text


def miner_arguments(algorithm, support_count, rows, max_length):
    support = support_fraction(support_count, rows)
    if algorithm == "LCMFreq":
        return [support, str(max_length)]
    if algorithm == "FPGrowth_itemsets":
        return [support, str(max_length), "1"]
    if algorithm == "Eclat":
        return [support, "false", str(max_length)]
    raise ValueError("Unexpected algorithm: " + algorithm)


def apriori_reference(transactions, support, max_length=3):
    """Small independent level-wise reference; not intended for the full corpus."""
    transactions = [set(row) for row in transactions]
    counts = Counter(item for row in transactions for item in row)
    level = {(item,): count for item, count in counts.items() if count >= support}
    found = dict(level)
    for size in range(2, max_length + 1):
        previous = sorted(level)
        candidates = set()
        for i, left in enumerate(previous):
            for right in previous[i + 1:]:
                if left[:-1] != right[:-1]:
                    continue
                candidate = tuple(sorted(set(left) | set(right)))
                if len(candidate) == size and all(tuple(part) in level for part in combinations(candidate, size - 1)):
                    candidates.add(candidate)
        next_level = {}
        for candidate in sorted(candidates):
            count = sum(set(candidate).issubset(row) for row in transactions)
            if count >= support:
                next_level[candidate] = count
        found.update(next_level)
        level = next_level
        if not level:
            break
    return found


def peak_working_set(process):
    """OS lifetime peak RSS, not Python memory or an SPMF heap snapshot."""
    if os.name == "nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        data = Counters()
        data.cb = ctypes.sizeof(data)
        fn = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(wintypes.HANDLE(int(process._handle)), ctypes.byref(data), data.cb):
            return int(data.PeakWorkingSetSize)
        return None
    try:
        status = Path(f"/proc/{process.pid}/status").read_text()
        return int(re.search(r"^VmHWM:\s+(\d+)", status, re.M).group(1)) * 1024
    except (OSError, AttributeError):
        return None


def folder_bytes(folder):
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def run_miner(project, tool, config, folder, algorithm, support, transactions_path, rows, name):
    output = folder / "runs" / (name + ".patterns.txt")
    console = output.with_suffix(".log")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or console.exists():
        raise FileExistsError("Preserve an existing mining run: " + name)
    classpath = tool["jar"] + os.pathsep + tool["runner"]
    if tool.get("fpgrowth_patch"):
        classpath = tool["fpgrowth_patch"]["classpath_dir"] + os.pathsep + classpath
    capacity = str(tool.get("max_transaction_items", 500))
    args = [tool["java"], *config["java_options"], "-Dqueryroute.maxTransactionItems=" + capacity, "-cp", classpath, "MiningRunner", algorithm,
            str(transactions_path), str(output), *miner_arguments(algorithm, support, rows, config["max_itemset_length"])]
    record = {"started_utc": datetime.now(timezone.utc).isoformat(), "command": args,
              "cwd": str(project), "algorithm": algorithm, "support_count": support, "rows": rows,
              "output": str(output), "console": str(console), "status": "started"}
    log_command(project, record)
    start = time.perf_counter()
    peak = 0
    status = "complete"
    with console.open("x", encoding="utf-8") as handle:
        process = subprocess.Popen(args, cwd=project, stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            while True:
                peak = max(peak, peak_working_set(process) or 0)
                if time.perf_counter() - start > config["timeout_seconds_per_run"]:
                    status = "timeout"
                elif output.exists() and output.stat().st_size > config["max_output_bytes_per_run"]:
                    status = "output_limit"
                if status != "complete":
                    process.kill()
                    process.wait()
                    break
                try:
                    process.wait(timeout=config["memory_poll_seconds"])
                    peak = max(peak, peak_working_set(process) or 0)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            process.kill()
            process.wait()
            raise
    elapsed = time.perf_counter() - start
    text = console.read_text(encoding="utf-8", errors="replace")
    if status == "complete" and (process.returncode != 0 or not output.exists() or "Exception" in text or "OutOfMemoryError" in text):
        status = "out_of_memory" if "OutOfMemoryError" in text else "failed"
    record.update({"status": status, "exit_code": process.returncode, "wall_seconds": round(elapsed, 6),
                   "peak_working_set_bytes": peak or None, "output_bytes": output.stat().st_size if output.exists() else 0,
                   "finished_utc": datetime.now(timezone.utc).isoformat(), "stdout": text})
    if output.exists():
        record["raw_sha256"] = file_sha(output)
    log_command(project, record)
    return record, output


def normalize_output(path, database, support, rows, max_length, item_ids):
    """Canonicalize to a disk-backed unique table; ordering differences are harmless."""
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA cache_size=-16384")
        connection.execute("CREATE TABLE patterns(a INTEGER,b INTEGER,c INTEGER,support INTEGER,PRIMARY KEY(a,b,c)) WITHOUT ROWID")
        batch = []
        count = 0
        lengths = Counter()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith(("@", "%")):
                    continue
                left, separator, right = line.partition("#SUP:")
                if not separator:
                    raise ValueError("Missing support in miner output")
                items = tuple(sorted(map(int, left.split())))
                value = int(right.strip())
                if not 1 <= len(items) <= max_length or len(set(items)) != len(items):
                    raise ValueError("Output contains duplicate items or exceeds length limit")
                if not set(items).issubset(item_ids) or not support <= value <= rows:
                    raise ValueError("Invalid item ID or support in miner output")
                batch.append((*items, *([0] * (3 - len(items))), value))
                count += 1
                lengths[len(items)] += 1
                if len(batch) == 10000:
                    connection.executemany("INSERT INTO patterns VALUES(?,?,?,?)", batch)
                    batch.clear()
        connection.executemany("INSERT INTO patterns VALUES(?,?,?,?)", batch)
        connection.commit()
        digest = hashlib.sha256()
        for row in connection.execute("SELECT a,b,c,support FROM patterns ORDER BY a,b,c"):
            digest.update(struct.pack(">IIII", *row))
        return {"canonical_sha256": digest.hexdigest(), "patterns": count, "by_length": dict(lengths)}
    finally:
        connection.close()


def fixture_patterns(database):
    with closing(sqlite3.connect(database)) as connection:
        return {tuple(x for x in row[:3] if x): row[3] for row in connection.execute("SELECT a,b,c,support FROM patterns")}


def correctness_fixtures(project, tool, config, folder):
    fixture_dir = folder / "fixtures"
    fixture_dir.mkdir()
    cases = [
        ("boundary", [(1, 2, 3, 4), (1, 2, 3, 4), (1, 2), (1, 3, 5), (2, 3, 5), (3, 5, 6)], 2),
        ("all_frequent", [(1, 2, 3, 4)] * 4, 1),
        ("threshold_exact", [(1, 2)] * 3 + [(1, 3)] * 2 + [(4,)], 3),
        ("long_path_31", [tuple(range(1, 32))] * 2, 2),
        ("long_path_32", [tuple(range(1, 33))] * 2, 2),
        ("long_path_64", [tuple(range(1, 65))] * 2, 2),
        ("wide_transaction_501", [tuple(range(1, 502))] * 2, 2),
    ]
    rng = random.Random(1710)
    random_rows = [tuple(sorted(rng.sample(range(1, 9), rng.randint(1, 6)))) for _ in range(24)]
    cases.append(("random", random_rows, 5))
    results = []
    for name, transactions, support in cases:
        path = fixture_dir / (name + ".txt")
        path.write_text("".join(" ".join(map(str, row)) + "\n" for row in transactions), encoding="utf-8")
        max_length = 1 if name == "wide_transaction_501" else config["max_itemset_length"]
        fixture_config = {**config, "max_itemset_length": max_length}
        expected = apriori_reference(transactions, support, max_length)
        for algorithm in config["algorithms"]:
            run, output = run_miner(project, tool, fixture_config, folder, algorithm, support, path, len(transactions), "fixture-" + name + "-" + algorithm)
            if run["status"] != "complete":
                raise RuntimeError("Miner fixture failed: " + algorithm + "/" + name)
            database = fixture_dir / (name + "-" + algorithm + ".sqlite")
            normalized = normalize_output(output, database, support, len(transactions), max_length, {x for row in transactions for x in row})
            if fixture_patterns(database) != expected:
                raise ValueError("Apriori reference disagreement: " + algorithm + "/" + name)
            results.append({"fixture": name, "algorithm": algorithm, "maximum_length": max_length, "reference_patterns": len(expected), **normalized})
    return results


def independent_check(database, transactions, support, samples, vocabulary):
    counts = Counter(item for row in transactions for item in row)
    tidsets = defaultdict(int)
    for index, transaction in enumerate(transactions):
        mask = 1 << index
        for item in transaction:
            tidsets[item] |= mask
    rng = random.Random("support-check-" + str(support))
    reservoir = {2: [], 3: []}
    seen = Counter()
    preview = []
    with closing(sqlite3.connect(database)) as connection:
        singles = {a: value for a, value in connection.execute("SELECT a,support FROM patterns WHERE b=0 AND c=0")}
        if singles != {item: count for item, count in counts.items() if count >= support}:
            raise ValueError("Full-corpus singleton support/completeness mismatch")
        for a, b, c, value in connection.execute("SELECT a,b,c,support FROM patterns WHERE b>0 ORDER BY a,b,c"):
            items = tuple(x for x in (a, b, c) if x)
            length = len(items)
            seen[length] += 1
            sample = reservoir[length]
            candidate = (items, value)
            if len(sample) < samples:
                sample.append(candidate)
            else:
                position = rng.randrange(seen[length])
                if position < samples:
                    sample[position] = candidate
        for length, sample in reservoir.items():
            for items, expected in sample:
                bits = tidsets[items[0]]
                for item in items[1:]:
                    bits &= tidsets[item]
                if bits.bit_count() != expected:
                    raise ValueError("Independent full-corpus support mismatch")
            for items, value in sample[:5]:
                preview.append({"items": [vocabulary[item] for item in items], "support_count": value,
                                "support_fraction": value / len(transactions)})
    return {"all_singletons_checked": len(singles), "sampled_combinations_checked": {str(k): len(v) for k, v in reservoir.items()},
            "decoded_training_patterns": preview}


def load_inputs(project):
    config_path = project / "scripts/phase_5/spmf_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["max_itemset_length"] != 3:
        raise ValueError("This comparison is configured for maximum length three")
    if Path(sys.prefix).resolve() != (project / ".venv").resolve():
        raise RuntimeError("Use this project's .venv Python")
    folder = project / "artifacts/features/v1"
    audit_path = folder / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    hashes = {audit_path.relative_to(project).as_posix(): file_sha(audit_path),
              config_path.relative_to(project).as_posix(): file_sha(config_path),
              Path(__file__).resolve().relative_to(project).as_posix(): file_sha(Path(__file__))}
    for name in ("train.transactions.txt", "transaction_vocabulary.json"):
        path = folder / name
        if file_sha(path) != audit["output_sha256"][name]:
            raise ValueError("Frozen training feature checksum mismatch: " + name)
        hashes[path.relative_to(project).as_posix()] = file_sha(path)
    transactions = read_transactions(folder / "train.transactions.txt")
    if len(transactions) != audit["splits"]["train"]["rows"]:
        raise ValueError("Training transaction count mismatch")
    vocabulary = json.loads((folder / "transaction_vocabulary.json").read_text(encoding="utf-8"))
    if not {item for row in transactions for item in row}.issubset(set(vocabulary.values())):
        raise ValueError("Unknown training item IDs")
    tool_folder = project / ".venv/tools/spmf"
    runtime = json.loads((tool_folder / config["runtime_manifest"]).read_text(encoding="utf-8"))
    jar = tool_folder / config["spmf_jar_name"]
    if file_sha(jar) != config["spmf_sha256"] or file_sha(Path(runtime["java"])) != runtime["java_sha256"]:
        raise ValueError("Toolchain changed; inspect before benchmarking")
    source = project / "scripts/phase_5/MiningRunner.java"
    if file_sha(source) != runtime["runner_source_sha256"] or file_sha(Path(runtime["runner"]) / "MiningRunner.class") != runtime["runner_class_sha256"]:
        raise ValueError("Mining launcher changed; inspect before benchmarking")
    hashes[source.relative_to(project).as_posix()] = file_sha(source)
    patch = runtime["fpgrowth_patch"]
    patch_script = project / "scripts/phase_5/patch_fpgrowth.py"
    patched_class = Path(patch["classpath_dir"]) / "ca/pfv/spmf/algorithms/frequentpatterns/fpgrowth/AlgoFPGrowth.class"
    if file_sha(patch_script) != patch["patch_script_sha256"] or file_sha(patched_class) != patch["patched_class_sha256"]:
        raise ValueError("FP-Growth correction changed; inspect before benchmarking")
    hashes[patch_script.relative_to(project).as_posix()] = file_sha(patch_script)
    eclat_patch = runtime["eclat_patch"]
    eclat_script = project / "scripts/phase_5/patch_eclat.py"
    eclat_class = Path(eclat_patch["classpath_dir"]) / "ca/pfv/spmf/algorithms/frequentpatterns/eclat/AlgoEclat.class"
    if file_sha(eclat_script) != eclat_patch["patch_script_sha256"] or file_sha(eclat_class) != eclat_patch["patched_class_sha256"]:
        raise ValueError("Eclat correction changed; inspect before benchmarking")
    hashes[eclat_script.relative_to(project).as_posix()] = file_sha(eclat_script)
    tool = {**runtime, "jar": str(jar), "max_transaction_items": max(map(len, transactions))}
    return config, hashes, tool, transactions, {value: item for item, value in vocabulary.items()}


def build(project=PROJECT, pilot=False, output=None):
    project = Path(project).resolve()
    config, hashes, tool, transactions, vocabulary = load_inputs(project)
    relative = output or ("artifacts/mining/pilot-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") if pilot else "artifacts/mining/" + config["version"].removeprefix("mining-"))
    folder = (project / relative).resolve()
    if not folder.is_relative_to(project / "artifacts/mining"):
        raise ValueError("Benchmark output must stay inside artifacts/mining")
    if folder.exists():
        raise FileExistsError("Preserve existing mining results; choose another --output")
    folder.mkdir(parents=True)
    manifest = {"input_sha256": hashes, "toolchain": tool, "config": config, "pilot": pilot,
                "rows": len(transactions), "started_utc": datetime.now(timezone.utc).isoformat(),
                "measurement": "fresh JVM wall time including startup/load/output; OS peak working set; normalization excluded",
                "support_conversion": "ceil(((requested_count-0.5)/N)*N) equals requested_count",
                "validation_data_read": False, "test_data_read": False, "rules_generated": False, "classifiers_fitted": False}
    write_json(folder / "settings.json", manifest)
    print("Checking eight fixtures against independent Apriori, including long paths and a 501-item input...", flush=True)
    fixtures = correctness_fixtures(project, tool, config, folder)
    write_json(folder / "fixture_checks.json", fixtures)
    print(f"Passed {len(fixtures)} miner/reference fixture comparisons.", flush=True)
    records, identity, common, checks = [], {}, {}, {}
    thresholds = config["support_counts"][:1] if pilot else config["support_counts"]
    repetitions = 1 if pilot else config["repetitions"]
    (folder / "normalization").mkdir()
    failures = set()
    for support in thresholds:
        for repetition in range(repetitions):
            algorithms = config["algorithms"]
            order = algorithms[repetition % len(algorithms):] + algorithms[:repetition % len(algorithms)]
            for algorithm in order:
                if (support, algorithm) in failures:
                    continue
                if folder_bytes(folder) >= config["max_artifact_bytes"]:
                    raise RuntimeError("Mining artifact storage budget reached; outputs preserved")
                name = f"s{support}-r{repetition + 1}-{algorithm}"
                print("Mining " + name + "...", flush=True)
                record, raw = run_miner(project, tool, config, folder, algorithm, support,
                                        project / "artifacts/features/v1/train.transactions.txt", len(transactions), name)
                if record["status"] == "complete":
                    previous = identity.get((support, algorithm))
                    if previous and record["raw_sha256"] == previous["raw_sha256"]:
                        normalized = {key: previous[key] for key in ("canonical_sha256", "patterns", "by_length")}
                    else:
                        with tempfile.TemporaryDirectory(dir=folder / "normalization") as scratch:
                            database = Path(scratch) / "patterns.sqlite"
                            normalized = normalize_output(raw, database, support, len(transactions), 3, set(vocabulary))
                            if support not in common:
                                database.rename(folder / f"patterns-s{support}.sqlite")
                    record.update(normalized)
                    if support in common and normalized["canonical_sha256"] != common[support]["canonical_sha256"]:
                        record["status"] = "disagreement"
                        records.append(record)
                        write_json(folder / "runs.json", records)
                        write_json(folder / "disagreement.json", {"run": record, "reference": common[support]})
                        raise ValueError("Miners disagree on itemsets or support counts; preserve outputs for inspection")
                    if support not in common:
                        common[support] = normalized
                        checks[support] = independent_check(folder / f"patterns-s{support}.sqlite", transactions, support,
                                                            config["independent_support_samples_per_length"], vocabulary)
                    identity[(support, algorithm)] = record
                    print(f"  {record['patterns']:,} patterns; {record['wall_seconds']:.3f}s; peak RSS "
                          + (f"{record['peak_working_set_bytes'] / 2**20:.1f} MiB" if record["peak_working_set_bytes"] else "unavailable"), flush=True)
                else:
                    failures.add((support, algorithm))
                    print("  Run incomplete: " + record["status"] + "; output excluded.", flush=True)
                records.append(record)
                write_json(folder / "runs.json", records)
    summaries = []
    for support in thresholds:
        for algorithm in config["algorithms"]:
            complete = [r for r in records if r["algorithm"] == algorithm and r["support_count"] == support and r["status"] == "complete"]
            memory = [r["peak_working_set_bytes"] for r in complete if r["peak_working_set_bytes"] is not None]
            summaries.append({"support_count": support, "algorithm": algorithm, "complete_repetitions": len(complete),
                              "patterns": complete[0]["patterns"] if complete else None,
                              "median_wall_seconds": round(statistics.median(r["wall_seconds"] for r in complete), 6) if complete else None,
                              "median_peak_rss_bytes": statistics.median(memory) if memory else None})
    if any(file_sha(project / name) != expected for name, expected in hashes.items()):
        raise ValueError("Inputs or code changed during benchmarking; results are not frozen")
    audit = {**manifest, "finished_utc": datetime.now(timezone.utc).isoformat(), "fixture_comparisons": len(fixtures),
             "summary": summaries, "common_outputs": common, "independent_support_checks": checks,
             "incomplete_algorithm_thresholds": sorted([list(x) for x in failures]), "all_requested_runs_complete": not failures,
             "output_sha256": {p.relative_to(folder).as_posix(): file_sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}}
    write_json(folder / "audit.json", audit)
    print(json.dumps({"output": str(folder), "summary": summaries, "all_requested_runs_complete": not failures}, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Fixture checks and one run per miner at support 250")
    parser.add_argument("--output", help="New output directory inside artifacts/mining")
    args = parser.parse_args()
    build(pilot=args.pilot, output=args.output)
