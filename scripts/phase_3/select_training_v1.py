"""Select a reproducible v1 training pool; preserve all source pools and split later."""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import tarfile
import unicodedata

PROJECT = Path(__file__).resolve().parents[2]
VERSION = "training-v1-2026-10-17"
SEED = "query-route-mining-v1-context-selection"
TATQA_CONTEXT_TARGET = 500
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
ROUTES = ("direct", "internet", "rag")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def input_key(row):
    return digest(json.dumps([text_key(row[k]) for k in ("prompt", "user_context")], ensure_ascii=False).encode("utf-8"))


def input_hash(row):
    return digest(json.dumps([row[k] for k in ("prompt", "user_context")], ensure_ascii=False).encode("utf-8"))


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def load_sources(project=PROJECT):
    old_api = runpy.run_path(str(project / "scripts/phase_3/review_labels.py"))
    old, _, changes = old_api["prepare"](project)
    if changes:
        raise ValueError("Apply the existing-source reviews before selecting v1")
    new_api = runpy.run_path(str(project / "scripts/phase_3/annotate_additional_sources.py"))
    new, before, pending = new_api["prepare"](project)
    if any(before[p] != payload for p, payload in pending.items()):
        raise ValueError("Apply additional-source annotations before selecting v1")
    records, inputs = [], {}
    for source, data in {**old, **new}.items():
        if source in old:
            inputs.update({p.relative_to(project).as_posix(): digest(b) for p, b in data["originals"].items()})
        else:
            for suffix in ("annotation.csv", "metadata.jsonl"):
                path = project / f"data/prepared/{source}.{suffix}"
                inputs[path.relative_to(project).as_posix()] = file_hash(path)
        lookup = {m["id"]: m for m in data["metadata"]}
        for row in data["rows"]:
            meta = lookup[row["id"]]
            if row["route"] not in {*ROUTES, ""}:
                raise ValueError("Unexpected route")
            if row["route"]:
                records.append((row, meta))
            elif meta["review_status"] != "excluded":
                raise ValueError("Unresolved source annotation")
    for name in ("label_reviews.csv", "additional_route_reviews.csv"):
        relative = "scripts/phase_3/" + name
        inputs[relative] = file_hash(project / relative)
    if len({r["id"] for r, _ in records}) != len(records):
        raise ValueError("Source IDs overlap")
    return records, inputs


def stratum(group):
    values = [m["source_metadata"] for _, m in group]
    counts = Counter(m.get("answer_from", "unknown") for m in values)
    majority = min(counts, key=lambda k: (-counts[k], k))
    return (group[0][1]["source_split"], majority,
            any(m.get("answer_type") == "count" for m in values),
            any(m.get("answer_type") == "multi-span" for m in values),
            any(m.get("req_comparison") for m in values),
            any("answer_type" not in m for m in values))


def select_tatqa(records):
    groups, owners = defaultdict(list), defaultdict(set)
    for row, meta in records:
        if meta["source_dataset"] == "tatqa":
            groups[meta["source_group_id"]].append((row, meta))
            owners[input_key(row)].add(meta["source_group_id"])
    eligible, omitted = {}, {}
    for identifier, group in groups.items():
        reasons = []
        if any(m["cleaning_flags"] for _, m in group):
            reasons.append("flagged_repetition_or_reference_annotation_difference")
        if any(len(owners[input_key(r)]) > 1 for r, _ in group):
            reasons.append("identical_router_input_in_another_context")
        if reasons:
            omitted[identifier] = reasons
        else:
            eligible[identifier] = group
    buckets = defaultdict(list)
    for identifier, group in eligible.items():
        buckets[stratum(group)].append(identifier)
    if not len(buckets) <= TATQA_CONTEXT_TARGET <= len(eligible):
        raise ValueError("Insufficient eligible contexts or target below stratum coverage")
    ideal = {k: TATQA_CONTEXT_TARGET * len(v) / len(eligible) for k, v in buckets.items()}
    quotas = {k: 1 for k in buckets}
    while sum(quotas.values()) < TATQA_CONTEXT_TARGET:
        chosen = min((k for k in buckets if quotas[k] < len(buckets[k])),
                     key=lambda k: (-(ideal[k] - quotas[k]), k))
        quotas[chosen] += 1
    selected = set()
    for bucket, identifiers in buckets.items():
        ranked = sorted(identifiers, key=lambda k: (digest((SEED + k).encode("utf-8")), k))
        selected.update(ranked[:quotas[bucket]])
    def values(items, field):
        return dict(Counter(m["source_metadata"].get(field, "unknown") for group in items for _, m in group))
    audit = {"target_contexts": TATQA_CONTEXT_TARGET, "selected_contexts": len(selected),
             "selected_questions": sum(len(groups[k]) for k in selected),
             "eligible_contexts": len(eligible), "source_contexts": len(groups),
             "omitted_before_sampling": omitted,
             "strata": [{"key": list(k), "eligible_contexts": len(buckets[k]), "selected_contexts": quotas[k]}
                        for k in sorted(buckets)],
             "selected_group_ids": sorted(selected),
             "answer_types_full": values(groups.values(), "answer_type"),
             "answer_types_selected": values([groups[k] for k in selected], "answer_type"),
             "answer_from_full": values(groups.values(), "answer_from"),
             "answer_from_selected": values([groups[k] for k in selected], "answer_from"),
             "original_report_identity_available": False}
    return selected, audit


def supplied_controls(selected, specs, project, inputs):
    lookup = {r["id"]: (r, m) for r, m in selected}
    cache, controls = {}, []
    manifest_path = project / "data/raw/additional_sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs[manifest_path.relative_to(project).as_posix()] = file_hash(manifest_path)
    for spec in specs:
        parent, parent_meta = lookup[spec["parent_id"]]
        meta = copy.deepcopy(parent_meta)
        source, locator = meta["source_dataset"], meta["source_locator"]
        relative = "data/raw/" + locator["file"]
        path = project / relative
        if relative not in inputs:
            inputs[relative] = file_hash(path)
        if inputs[relative] != manifest[relative]["sha256"]:
            raise ValueError("Raw evidence differs from its downloaded checksum")
        if source == "qasper":
            cache_key = (relative, locator["member"])
            if cache_key not in cache:
                with tarfile.open(path, "r:gz") as archive:
                    cache[cache_key] = json.load(archive.extractfile(locator["member"]))
            paper = cache[cache_key][locator["paper_id"]]
            qa = paper["qas"][locator["question_index"]]
            if qa["question_id"] != meta["original_id"] or qa["question"] != parent["prompt"]:
                raise ValueError("Control question locator differs")
            paragraphs = [paper["full_text"][s]["paragraphs"][p] for s, p in spec["paragraphs"]]
            if not paragraphs or any(not p.strip() for p in paragraphs):
                raise ValueError("Missing supplied evidence")
            evidence = "\n\n".join(paragraphs)
        elif source == "tatqa":
            if relative not in cache:
                cache[relative] = json.loads(path.read_text(encoding="utf-8"))
            context = cache[relative][locator["context_index"]]
            qa = context["questions"][locator["question_index"]]
            if qa["uid"] != meta["original_id"] or qa["question"] != parent["prompt"]:
                raise ValueError("Control question locator differs")
            evidence = ("Table (rows):\n" + json.dumps(context["table"]["table"], ensure_ascii=False)
                        + "\n\n" + "\n\n".join(p["text"] for p in context["paragraphs"]))
        else:
            raise ValueError("Unsupported control source")
        row = {**parent, "id": "v1-supplied-" + parent["id"],
               "user_context": parent["user_context"] + "\n\nText supplied from the reference document:\n" + evidence,
               "route": "direct", "label_reason": spec["reason"]}
        meta.update(id=row["id"], review_status="model_reviewed", review_policy_version=VERSION,
                    review_method="Individually checked supplied-evidence adaptation; not human-verified",
                    review_input_sha256=input_hash(row), input_group_id=input_key(row), adapted=True)
        meta["training_v1"] = {"selection_reason": "checked_supplied_evidence_counterpart",
                               "parent_id": parent["id"], "parent_input_sha256": input_hash(parent),
                               "evidence_sha256": digest(evidence.encode("utf-8")), "coverage_case": spec["case"]}
        controls.append((row, meta))
    if len(controls) != 12 or len({m["training_v1"]["parent_id"] for _, m in controls}) != 12:
        raise ValueError("Expected twelve individually reviewed distinct control parents")
    return controls


def group_records(records):
    parent = {r["id"]: r["id"] for r, _ in records}
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    seen = {}
    for row, meta in records:
        identifier = row["id"]
        keys = [("full_input", input_key(row))]
        if meta.get("source_group_id"):
            keys.append(("source_document_or_context", meta["source_group_id"]))
        if meta.get("scenario_family_id"):
            keys.append(("authored_family", meta["scenario_family_id"]))
        if meta["source_dataset"] == "dolly" and row["user_context"].strip():
            keys.append(("supplied_passage", digest(text_key(row["user_context"]).encode("utf-8"))))
        for key in keys:
            if key in seen:
                union(identifier, seen[key])
            else:
                seen[key] = identifier
        original = meta["training_v1"].get("parent_id")
        if original and original != identifier:
            if original not in parent:
                raise ValueError("Counterpart parent is not selected")
            union(identifier, original)
    members = defaultdict(list)
    for identifier in parent:
        members[root(identifier)].append(identifier)
    identifiers = {k: "v1-group-" + digest(json.dumps(sorted(v)).encode("utf-8"))[:24] for k, v in members.items()}
    for row, meta in records:
        meta["training_group_id"] = identifiers[root(row["id"])]
    return {"groups": len(members), "largest_group_rows": max(map(len, members.values())),
            "multirow_groups": sum(len(v) > 1 for v in members.values()),
            "rules": ["identical normalized full input", "source paper/context", "synthetic scenario family",
                      "identical supplied Dolly passage", "counterpart and parent"],
            "limits": "Not exhaustive paraphrase, whole-report, shared-web-evidence or entity grouping; no split created"}


def build(project=PROJECT, preview=False):
    records, inputs = load_sources(project)
    inputs["scripts/phase_3/select_training_v1.py"] = file_hash(project / "scripts/phase_3/select_training_v1.py")
    chosen_groups, tatqa_audit = select_tatqa(records)
    selected = []
    for row, meta in records:
        if meta["source_dataset"] == "tatqa" and meta["source_group_id"] not in chosen_groups:
            continue
        row, meta = dict(row), copy.deepcopy(meta)
        meta["training_v1"] = {"selection_reason": "stratified_whole_context_sample" if meta["source_dataset"] == "tatqa"
                               else "retain_all_eligible_source_records", "parent_id": row["id"],
                               "parent_input_sha256": input_hash(row)}
        selected.append((row, meta))
    spec_path = project / "scripts/phase_3/training_v1_controls.json"
    specs = json.loads(spec_path.read_text(encoding="utf-8"))
    inputs[spec_path.relative_to(project).as_posix()] = file_hash(spec_path)
    selected.extend(supplied_controls(selected, specs, project, inputs))
    grouping = group_records(selected)
    selected.sort(key=lambda pair: (digest((SEED + pair[0]["id"]).encode("utf-8")), pair[0]["id"]))
    rows, metadata = [r for r, _ in selected], [m for _, m in selected]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate v1 IDs")
    labels, aliases = defaultdict(set), Counter()
    for row in rows:
        labels[input_key(row)].add(row["route"])
        aliases[input_key(row)] += 1
    if any(len(v) > 1 for v in labels.values()):
        raise ValueError("Conflicting full-input labels")
    counts = Counter(r["route"] for r in rows)
    by_source = defaultdict(Counter)
    for row, meta in selected:
        by_source[meta["source_dataset"]][row["route"]] += 1
    output = project / "data/training/v1"
    payloads = {output / "train.csv": csv_bytes(rows),
                output / "metadata.jsonl": "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metadata).encode("utf-8")}
    audit = {"version": VERSION, "seed": SEED, "status": "selected training pool; group split before fitting",
             "input_columns": ["prompt", "user_context"], "target_column": "route",
             "non_feature_columns": ["id", "label_reason", "all companion metadata"],
             "input_sha256": dict(sorted(inputs.items())), "rows": len(rows), "route_counts": dict(counts),
             "route_percent": {r: round(100 * counts[r] / len(rows), 2) for r in ROUTES},
             "by_source": {s: dict(c) for s, c in sorted(by_source.items())},
             "tatqa_selection": tatqa_audit, "grouping": grouping,
             "duplicate_input_groups_retained": sum(v > 1 for v in aliases.values()),
             "duplicate_extra_rows_retained": sum(v - 1 for v in aliases.values()),
             "supplied_evidence_controls": len(specs), "existing_exclusions_not_selected": 20,
             "source_pools_modified": False, "held_out_evaluation_created": False,
             "limitations": ["model/policy labels, not human ground truth", "source binding wording remains regular",
                             "only twelve checked evidence counterparts; source bias is not solved",
                             "TAT-QA report identities unavailable; context diversity is not whole-report diversity",
                             "original benchmark splits retained as provenance, not sealed evaluation partitions"],
             "output_sha256": {p.relative_to(project).as_posix(): digest(b) for p, b in payloads.items()}}
    payloads[output / "audit.json"] = (json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    if not preview:
        present = [p.exists() for p in payloads]
        if any(present):
            if not all(present) or any(p.read_bytes() != b for p, b in payloads.items()):
                raise FileExistsError("Existing v1 differs or is partial; preserve it and review before making a new version")
            print("Kept byte-identical v1 files.")
        else:
            # Check consumed inputs once more before creating the versioned output.
            if any(file_hash(project / p) != h for p, h in inputs.items()):
                raise ValueError("Input changed during selection")
            output.mkdir(parents=True, exist_ok=True)
            for path, data in payloads.items():
                with path.open("xb") as handle:
                    handle.write(data)
            print("Created data/training/v1: train.csv, metadata.jsonl, audit.json")
    print(json.dumps({k: audit[k] for k in ("rows", "route_counts", "route_percent", "by_source", "grouping")}, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    build(preview=parser.parse_args().preview)
