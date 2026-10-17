"""Apply recorded public-query reviews and explicit document-source adaptations."""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATASETS = ("qasper", "tatqa", "crag", "frames")
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
POLICY = "2026-10-17-source-bound-routing-v1"
ROUTES = ("direct", "internet", "rag")
REVIEW_FIELDS = ("review_policy_version", "review_method", "review_input_sha256")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def input_hash(row):
    return digest(json.dumps([row["prompt"], row["user_context"]], ensure_ascii=False).encode("utf-8"))


def group_hash(row):
    values = [" ".join(row[k].casefold().split()) for k in ("prompt", "user_context")]
    return digest(json.dumps(values, ensure_ascii=False).encode("utf-8"))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def metadata_bytes(records):
    return "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in records).encode("utf-8")


def read_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected schema: {path}")
        return list(reader)


def read_metadata(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_reviews(project):
    path = project / "scripts/phase_3/additional_route_reviews.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reviews = list(csv.DictReader(handle))
    lookup = {}
    for review in reviews:
        identifier = review["id"]
        if identifier in lookup or review["source"] not in {"crag", "frames"}:
            raise ValueError("Invalid or repeated public-query review")
        if review["route"] not in ROUTES or not review["label_reason"].strip():
            raise ValueError("Invalid route decision")
        lookup[identifier] = review
    return lookup, digest(path.read_bytes())


def original_record(row, meta):
    row, meta = dict(row), copy.deepcopy(meta)
    if meta.get("review_policy_version") == POLICY:
        if meta["adapted"]:
            adaptation = meta.pop("adaptation")
            row["user_context"] = adaptation["original_user_context"]
            meta["input_group_id"] = adaptation["original_input_group_id"]
            meta["source_metadata"]["requires_source_binding_review"] = True
        for field in REVIEW_FIELDS:
            meta.pop(field)
        meta["review_status"] = "pending_route_review"
        meta["adapted"] = False
        row["route"] = row["label_reason"] = ""
    elif meta.get("review_status") != "pending_route_review" or row["route"] or row["label_reason"]:
        raise ValueError(f"Preserving an unrecognized annotation: {row['id']}")
    return row, meta


def annotate(row, meta, reviews):
    row, meta = dict(row), copy.deepcopy(meta)
    source = meta["source_dataset"]
    if row["user_context"]:
        raise ValueError("Expected original benchmark questions without supplied user context")
    original_fingerprint = input_hash(row)
    if source in {"qasper", "tatqa"}:
        if source == "qasper":
            title = meta["source_metadata"]["paper_title"].strip()
            if not title:
                raise ValueError("Missing actual paper title")
            row["user_context"] = f'Reference document: "{title}". Answer using this paper in the document collection.'
            reason = "The explicit source reference requires the separate paper; its contents are not supplied."
        else:
            row["user_context"] = "Answer using the separately stored financial-report excerpt selected for this question."
            reason = "The explicit source restriction requires the selected financial-report excerpt; its contents are not supplied."
        row["route"], row["label_reason"] = "rag", reason
        meta["adaptation"] = {"version": POLICY, "kind": "explicit_document_reference",
                              "parent_id": row["id"], "original_input_sha256": original_fingerprint,
                              "original_user_context": "", "original_input_group_id": meta["input_group_id"],
                              "reference_target": meta["source_group_id"]}
        meta["adapted"] = True
        meta["input_group_id"] = group_hash(row)
        meta["source_metadata"]["requires_source_binding_review"] = False
        meta["review_status"] = "policy_labelled"
        meta["review_method"] = "Policy-derived from an explicit document-reference adaptation; not individual semantic review of every original question"
    else:
        review = reviews[row["id"]]
        if review["source"] != source or review["input_sha256"] != original_fingerprint:
            raise ValueError(f"Reviewed public input changed: {row['id']}")
        row["route"], row["label_reason"] = review["route"], review["label_reason"]
        meta["review_status"] = "model_reviewed"
        meta["review_method"] = "LLM prompt-level initial-route review; not human-verified or factual-answer verification"
    meta["review_policy_version"] = POLICY
    meta["review_input_sha256"] = input_hash(row)
    return row, meta


def prepare(project=PROJECT):
    output = project / "data/prepared"
    audit_path = output / "additional_sources_audit.json"
    before = {audit_path: audit_path.read_bytes()}
    audit = json.loads(before[audit_path])
    baseline = audit.get("pre_annotation_output_sha256", audit["output_sha256"])
    reviews, ledger_hash = read_reviews(project)
    previous = audit.get("annotation")
    if previous and (previous["policy_version"] != POLICY or previous["review_ledger_sha256"] != ledger_hash):
        raise ValueError("Recorded policy or review ledger changed; review existing annotations first")
    pending, sources, used = {}, {}, set()
    for source in DATASETS:
        csv_path, meta_path = (output / f"{source}.{suffix}" for suffix in ("annotation.csv", "metadata.jsonl"))
        for path in (csv_path, meta_path):
            before[path] = path.read_bytes()
            if digest(before[path]) != audit["output_sha256"][path.relative_to(project).as_posix()]:
                raise ValueError(f"Preserving file changed since its audit: {path}")
        rows, metadata = read_table(csv_path), read_metadata(meta_path)
        if len(rows) != len(metadata) or [r["id"] for r in rows] != [m["id"] for m in metadata]:
            raise ValueError("CSV and metadata joins differ")
        originals = [original_record(r, m) for r, m in zip(rows, metadata, strict=True)]
        original_rows, original_metadata = [r for r, _ in originals], [m for _, m in originals]
        for path, payload in ((csv_path, csv_bytes(original_rows)), (meta_path, metadata_bytes(original_metadata))):
            if digest(payload) != baseline[path.relative_to(project).as_posix()]:
                raise ValueError(f"Original prepared source cannot be reconstructed exactly: {source}")
        annotated = [annotate(r, m, reviews) for r, m in originals]
        result_rows, result_meta = [r for r, _ in annotated], [m for _, m in annotated]
        assert [r["prompt"] for r in rows] == [r["prompt"] for r in result_rows]
        assert [r["id"] for r in rows] == [r["id"] for r in result_rows]
        if source in {"crag", "frames"}:
            used.update(r["id"] for r in rows)
        pending[csv_path], pending[meta_path] = csv_bytes(result_rows), metadata_bytes(result_meta)
        sources[source] = {"rows": result_rows, "metadata": result_meta}
    if used != set(reviews):
        raise ValueError("Review ledger does not cover exactly all public-query inputs")
    audit.setdefault("pre_annotation_scope", audit["scope"])
    audit["scope"] = "cleaning, column alignment, explicit source adaptations and route annotation; no integration or splitting"
    audit["pre_annotation_output_sha256"] = baseline
    audit["annotation"] = {"policy_version": POLICY, "review_ledger_sha256": ledger_hash,
                           "public_questions_model_reviewed": len(reviews),
                           "document_questions_source_adapted": sum(len(sources[s]["rows"]) for s in ("qasper", "tatqa")),
                           "route_counts": {s: dict(Counter(r["route"] for r in data["rows"])) for s, data in sources.items()},
                           "human_verified": False, "merged": False}
    audit["output_sha256"] = {p.relative_to(project).as_posix(): digest(payload) for p, payload in pending.items()}
    pending[audit_path] = (json.dumps(audit, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return sources, before, pending


def apply_outputs(before, pending):
    for path, payload in before.items():
        if path.read_bytes() != payload:
            raise ValueError("Source changed during preparation; no writes made")
    changed = [p for p in pending if pending[p] != before[p]]
    staged = {}
    for path in changed:
        temp = path.with_name(path.name + ".routing.tmp")
        if temp.exists():
            raise FileExistsError(f"Inspect interrupted output first: {temp}")
        with temp.open("xb") as handle:
            handle.write(pending[path])
        staged[path] = temp
    replaced = []
    try:
        for path, temp in staged.items():
            temp.replace(path)
            replaced.append(path)
    except OSError:
        for path in reversed(replaced):
            path.write_bytes(before[path])
        raise
    return len(changed)


def distribution(rows):
    counts = Counter(r["route"] or "excluded" for r in rows)
    eligible = sum(counts[r] for r in ROUTES)
    if sum(counts.values()) != eligible + counts["excluded"]:
        raise ValueError("Unexpected route value")
    return {"rows": len(rows), "eligible": eligible, "excluded": counts["excluded"],
            "counts": {r: counts[r] for r in ROUTES},
            "percent": {r: round(100 * counts[r] / eligible, 2) if eligible else 0 for r in ROUTES}}


def composition(sources, project=PROJECT):
    separate = defaultdict(list)
    integrated = read_table(project / "data/integrated/queries.csv")
    metadata = read_metadata(project / "data/integrated/metadata.jsonl")
    if [r["id"] for r in integrated] != [m["id"] for m in metadata]:
        raise ValueError("Existing integrated metadata does not match")
    for row, meta in zip(integrated, metadata, strict=True):
        separate[meta["source_dataset"]].append(row)
    separate["synthetic"] = read_table(project / "data/synthetic/queries.csv")
    for source, data in sources.items():
        separate[source] = data["rows"]
    reports = {source: distribution(rows) for source, rows in separate.items()}
    totals = Counter()
    for report in reports.values():
        totals.update(report["counts"])
    eligible = sum(totals.values())
    # Count-only aggregation; no combined dataset is created or saved.
    all_sources = {"rows": sum(r["rows"] for r in reports.values()), "eligible": eligible,
                   "excluded": sum(r["excluded"] for r in reports.values()), "counts": dict(totals),
                   "percent": {r: round(100 * totals[r] / eligible, 2) for r in ROUTES}}
    for report in reports.values():
        report["share_of_all_eligible_percent"] = round(100 * report["eligible"] / eligible, 2)
    new_counts = Counter()
    for source in DATASETS:
        new_counts.update(reports[source]["counts"])
    new_eligible = sum(new_counts.values())
    new_sources = {"rows": sum(reports[s]["rows"] for s in DATASETS), "eligible": new_eligible,
                   "counts": dict(new_counts),
                   "percent": {r: round(100 * new_counts[r] / new_eligible, 2) for r in ROUTES}}
    duplicate_routes = defaultdict(set)
    duplicate_ids = defaultdict(list)
    for rows in separate.values():
        for row in rows:
            if row["route"]:
                group = group_hash(row)
                duplicate_routes[group].add(row["route"])
                duplicate_ids[group].append(row["id"])
    conflicts = [duplicate_ids[g] for g, routes in duplicate_routes.items() if len(routes) > 1]
    return {"separate": reports, "additional_sources": new_sources, "all_sources": all_sources, "conflicting_exact_input_groups": conflicts,
            "combined_dataset_written": False}


def run(project=PROJECT, apply=False):
    sources, before, pending = prepare(project)
    report = composition(sources, project)
    if report["conflicting_exact_input_groups"]:
        raise ValueError(f"Review conflicting inputs before applying: {report['conflicting_exact_input_groups']}")
    if apply:
        print("Files updated:", apply_outputs(before, pending))
    else:
        print("Preview only; use --apply to save the prepared annotations.")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    run(apply=parser.parse_args().apply)
