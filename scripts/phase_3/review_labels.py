"""Validate recorded semantic reviews; apply them only with --apply."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

PROJECT = Path(__file__).resolve().parents[2]
POLICY_VERSION = "2026-10-16-initial-route-v1"
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
REVIEW_FIELDS = ["source", "id", "input_sha256", "previous_route", "previous_reason",
                 "route", "review_status", "label_reason"]
ROUTES = {"direct", "internet", "rag"}


def input_key(row):
    text = json.dumps([row["prompt"], row["user_context"]], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def duplicate_key(row):
    return tuple(" ".join(unicodedata.normalize("NFC", row[k]).casefold().split())
                 for k in ("prompt", "user_context"))


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected schema: {path}")
        rows = list(reader)
    if any(set(r) != set(fields) or any(v is None for v in r.values()) for r in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs: {path}")
    return rows


def load_reviews(project):
    path = Path(project) / "scripts" / "phase_3" / "label_reviews.csv"
    reviews = read_csv(path, REVIEW_FIELDS)
    for r in reviews:
        if r["source"] not in {"integrated", "synthetic"}:
            raise ValueError(f"Unknown source: {r['id']}")
        if not re.fullmatch(r"[0-9a-f]{64}", r["input_sha256"]):
            raise ValueError(f"Invalid input fingerprint: {r['id']}")
        if r["previous_route"] not in ROUTES | {""} or not r["label_reason"].strip():
            raise ValueError(f"Invalid review: {r['id']}")
        if (r["review_status"] == "model_reviewed" and r["route"] not in ROUTES
                or r["review_status"] == "excluded" and r["route"] != ""
                or r["review_status"] not in {"model_reviewed", "excluded"}):
            raise ValueError(f"Invalid route/status: {r['id']}")
    return reviews


def prepare(project=PROJECT):
    project = Path(project)
    reviews = load_reviews(project)
    sources = {}
    for name in ("integrated", "synthetic"):
        folder = project / "data" / name
        originals = {folder / filename: (folder / filename).read_bytes()
                     for filename in ("queries.csv", "metadata.jsonl")}
        rows = read_csv(folder / "queries.csv", FIELDS)
        metadata = [json.loads(line) for line in (folder / "metadata.jsonl")
                    .read_text(encoding="utf-8").splitlines() if line.strip()]
        lookup = {m["id"]: m for m in metadata}
        if len(lookup) != len(metadata) or set(lookup) != {r["id"] for r in rows}:
            raise ValueError(f"Annotation/metadata IDs differ: {name}")
        if any(r["route"] not in ROUTES | {""} or not r["prompt"].strip() for r in rows):
            raise ValueError(f"Invalid annotation row: {name}")
        sources[name] = {"rows": rows, "metadata": metadata, "lookup": lookup,
                         "row_lookup": {r["id"]: r for r in rows}, "originals": originals}
        if any(path.read_bytes() != data for path, data in originals.items()):
            raise RuntimeError(f"Source changed while reading: {name}")
    if set(sources["integrated"]["row_lookup"]) & set(sources["synthetic"]["row_lookup"]):
        raise ValueError("IDs overlap across source tables")
    changes = 0
    for review in reviews:
        source = sources[review["source"]]
        identifier = review["id"]
        if identifier not in source["row_lookup"]:
            raise ValueError(f"Missing reviewed ID: {identifier}")
        row = source["row_lookup"][identifier]
        meta = source["lookup"][identifier]
        if input_key(row) != review["input_sha256"]:
            raise ValueError(f"Reviewed input changed: {identifier}")
        old = (review["previous_route"], review["previous_reason"])
        new = (review["route"], review["label_reason"])
        current = (row["route"], row["label_reason"])
        if current not in {old, new, ("", "")}:
            raise ValueError(f"Annotation changed since review: {identifier}")
        if meta.get("review_status") == "human_reviewed":
            raise ValueError(f"Preserving later human review: {identifier}")
        updates = {"review_status": review["review_status"],
                   "review_policy_version": POLICY_VERSION,
                   "review_method": "LLM semantic review; not human-verified"}
        changes += current != new or any(meta.get(k) != v for k, v in updates.items())
        row.update(route=review["route"], label_reason=review["label_reason"])
        meta.update(updates)
    groups = defaultdict(list)
    for source in sources.values():
        for row in source["rows"]:
            groups[duplicate_key(row)].append(row)
    conflicts = [v for v in groups.values() if len({r["route"] for r in v if r["route"]}) > 1]
    if conflicts:
        raise ValueError("Conflicting duplicate routes: " + repr([[r["id"] for r in v] for v in conflicts]))
    return sources, reviews, changes


def audit(sources, reviews, changes):
    result = {"policy_version": POLICY_VERSION, "recorded_reviews": len(reviews),
              "records_needing_application": changes,
              "review_outcomes": dict(Counter(r["route"] or "excluded" for r in reviews)),
              "route_changes": dict(Counter((r["previous_route"] or "unlabelled") + " -> "
                                             + (r["route"] or "excluded")
                                             for r in reviews if r["previous_route"] != r["route"]
                                             or r["review_status"] == "excluded")),
              "sources": {}}
    for name, source in sources.items():
        rows, lookup = source["rows"], source["lookup"]
        reviewed = [r for r in rows if lookup[r["id"]].get("review_status") in {"model_reviewed", "excluded"}]
        groups = Counter(duplicate_key(r) for r in rows)
        result["sources"][name] = {
            "records": len(rows), "route_counts": dict(Counter(r["route"] or "unassigned" for r in rows)),
            "reviewed_or_excluded": len(reviewed), "remaining_semantic_review": len(rows) - len(reviewed),
            "excluded": sum(lookup[r["id"]].get("review_status") == "excluded" for r in rows),
            "unresolved": sum(not r["route"] and lookup[r["id"]].get("review_status") != "excluded" for r in rows),
            "exact_input_duplicate_groups": sum(n > 1 for n in groups.values()),
            "duplicate_extra_rows": sum(n - 1 for n in groups.values()),
            "context_counts_by_route": {label: {"present": sum(r["route"] == label and bool(r["user_context"].strip()) for r in rows),
                                               "absent": sum(r["route"] == label and not r["user_context"].strip() for r in rows)}
                                        for label in sorted(ROUTES)}}
    synthetic = sources["synthetic"]
    families = Counter(m["scenario_family_id"] for m in synthetic["metadata"])
    result["synthetic_families"] = {"count": len(families), "family_sizes": dict(Counter(families.values()))}
    result["synthetic_wording_counts"] = {}
    cues = {"document_words": r"\b(upload\w*|attach\w*|stored|saved|our|my)\b|\.pdf\b",
            "public_or_freshness_words": r"\b(current\w*|latest|official|public|today|newest|recent\w*|right now|check|verify)\b",
            "negation_or_restriction": r"\b(not|without|never|only|rather than)\b"}
    for label in sorted(ROUTES):
        rows = [r for r in synthetic["rows"] if r["route"] == label]
        result["synthetic_wording_counts"][label] = {
            "records": len(rows),
            **{name: sum(bool(re.search(pattern, r["prompt"] + " " + r["user_context"], re.I)) for r in rows)
               for name, pattern in cues.items()},
            "top_two_word_openings": Counter(" ".join(r["prompt"].lower().split()[:2]) for r in rows).most_common(5)}
    result["wording_note"] = "Diagnostic word counts only; these expressions never assign or validate route labels."
    return result


def replace_bytes(path, data):
    """Replace one file atomically using a temporary file in the same directory."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".review-", suffix=".tmp")
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_reviews(sources, project=PROJECT):
    """Validate all payloads first; preserve originals if a write fails."""
    payloads = {}
    for name, source in sources.items():
        folder = Path(project) / "data" / name
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(source["rows"])
        payloads[folder / "queries.csv"] = stream.getvalue().encode("utf-8")
        payloads[folder / "metadata.jsonl"] = "".join(json.dumps(m, ensure_ascii=False) + "\n"
                                                     for m in source["metadata"]).encode("utf-8")
    # Refuse a stale in-memory view, including updates to unreviewed records.
    originals = {path: data for source in sources.values()
                 for path, data in source["originals"].items()}
    if any(path.read_bytes() != originals[path] for path in payloads):
        raise RuntimeError("Source files changed after review validation; rerun the review command.")
    for name, source in sources.items():
        on_disk = read_csv(Path(project) / "data" / name / "queries.csv", FIELDS)
        assert [(r["id"], r["prompt"], r["user_context"]) for r in on_disk] == [
            (r["id"], r["prompt"], r["user_context"]) for r in source["rows"]]
    changed = [p for p, content in payloads.items() if originals[p] != content]
    written = []
    try:
        for path in changed:
            if path.read_bytes() != originals[path]:
                raise RuntimeError(f"File changed during application: {path}")
            replace_bytes(path, payloads[path])
            written.append(path)
    except BaseException:
        for path in reversed(written):
            if path.read_bytes() == payloads[path]:
                replace_bytes(path, originals[path])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Apply only the recorded reviews to existing tables.")
    args = parser.parse_args()
    sources, reviews, changes = prepare()
    result = audit(sources, reviews, changes)
    if args.apply:
        apply_reviews(sources)
    result["mode"] = "applied" if args.apply else "dry_run"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
