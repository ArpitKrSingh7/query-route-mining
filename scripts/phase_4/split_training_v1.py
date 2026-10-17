"""Partition the immutable v1 pool into grouped training and validation, never test."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import unicodedata

PROJECT = Path(__file__).resolve().parents[2]
VERSION = "development-v1-2026-10-17"
SEED = "query-route-mining-development-v1"
VALIDATION_FRACTION = 0.15
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
SIMILARITY = 0.85


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def csv_data(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def json_data(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def dependencies(rows, metadata):
    """Conservatively union known dependencies and repeated question wording.

    Near-duplicate search uses an exact prefix join over word-trigram sets;
    it is lexical screening, not a claim of exhaustive semantic paraphrase review.
    Numbers and negations remain tokens. No labels enter the matching operation.
    """
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen, prompt_members, links = {}, defaultdict(list), []
    for i, row in enumerate(rows):
        meta = metadata[row["id"]]
        prompt = " ".join(tokens(row["prompt"]))
        prompt_members[prompt].append(i)
        keys = [("v1_group", meta["training_group_id"]),
                ("full_input", (prompt, " ".join(tokens(row["user_context"])))),
                ("question_wording", prompt)]
        for field in ("source_group_id", "scenario_family_id"):
            if meta.get(field):
                keys.append((field, meta[field]))
        if meta["source_dataset"] == "dolly" and row["user_context"].strip():
            keys.append(("supplied_passage", " ".join(tokens(row["user_context"]))))
        for key in keys:
            if key in seen:
                j = seen[key]
                if key[0] == "question_wording":
                    links.append({"left_id": rows[j]["id"], "right_id": row["id"],
                                  "kind": "normalized_prompt", "jaccard": 1.0})
                union(i, j)
            else:
                seen[key] = i

    # Deduplicate exact prompt strings before the near-duplicate join.
    shingles = {}
    for prompt, members in prompt_members.items():
        words = prompt.split()
        if len(words) >= 6:
            shingles[members[0]] = {tuple(words[k:k + 3]) for k in range(len(words) - 2)}
    frequencies = Counter(s for values in shingles.values() for s in values)
    index = defaultdict(list)
    for i in sorted(shingles, key=lambda k: (len(shingles[k]), rows[k]["id"])):
        values = shingles[i]
        ordered = sorted(values, key=lambda s: (frequencies[s], s))
        prefix = ordered[:len(values) - math.ceil(SIMILARITY * len(values)) + 1]
        candidates = set()
        for shingle in prefix:
            candidates.update(j for j in index[shingle]
                              if len(shingles[j]) >= SIMILARITY * len(values))
        for j in sorted(candidates):
            other = shingles[j]
            score = len(values & other) / len(values | other)
            if score >= SIMILARITY:
                union(i, j)
                links.append({"left_id": rows[j]["id"], "right_id": rows[i]["id"],
                              "kind": "prompt_word_trigram", "jaccard": round(score, 6)})
        for shingle in prefix:
            index[shingle].append(i)

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    result = {}
    for members in groups.values():
        identifier = "dev-group-" + sha(json.dumps(sorted(rows[i]["id"] for i in members)).encode())[:24]
        result[identifier] = members
    return result, links, prompt_members


def row_strata(row, meta):
    source, route = meta["source_dataset"], row["route"]
    context = "nonempty" if row["user_context"].strip() else "empty"
    strata = {"rows": 1, "route/" + route: 1, f"source_route/{source}/{route}": 1,
              f"source_route_context/{source}/{route}/{context}": 1}
    if meta["training_v1"]["selection_reason"] == "checked_supplied_evidence_counterpart":
        strata["control/" + source] = 1
    if source == "synthetic":
        strata[f"authored_domain/{meta['domain']}/{route}"] = 1
    return strata


def partition(rows, metadata, groups):
    vectors = {g: sum((Counter(row_strata(rows[i], metadata[rows[i]["id"]])) for i in members), Counter())
               for g, members in groups.items()}
    totals = sum(vectors.values(), Counter())
    weights = {"rows": 2, "route": 4, "source_route": 2, "source_route_context": 1,
               "control": 4, "authored_domain": 0.5}
    coefficients = {k: weights[k.split("/")[0]] / max(1, n * VALIDATION_FRACTION)
                    for k, n in totals.items()}
    target = {k: n * VALIDATION_FRACTION for k, n in totals.items()}
    current, chosen = Counter(), set()
    # A repeated-question component can join hundreds of papers transitively.
    # Keep a component in training if it alone exceeds a route's entire holdout quota.
    forced_train = {g for g, vector in vectors.items()
                    if any(n > target[k] for k, n in vector.items() if k.startswith("route/"))}

    def delta(vector, sign):
        return sum(coefficients[k] * ((current[k] + sign * n - target[k]) ** 2
                                     - (current[k] - target[k]) ** 2) for k, n in vector.items())

    order = sorted(groups, key=lambda g: (-len(groups[g]), sha((SEED + g).encode()), g))
    order = [g for g in order if g not in forced_train]
    for g in order:
        if delta(vectors[g], 1) < -1e-12:
            chosen.add(g)
            current.update(vectors[g])
    # Deterministic local refinement; uses distribution balance, never performance.
    passes = 0
    while True:
        changes = 0
        for g in order:
            sign = -1 if g in chosen else 1
            if delta(vectors[g], sign) < -1e-12:
                if sign == 1:
                    chosen.add(g)
                else:
                    chosen.remove(g)
                current.update({k: sign * n for k, n in vectors[g].items()})
                changes += 1
        passes += 1
        if not changes:
            break
    assignments = {rows[i]["id"]: ("validation" if g in chosen else "train", g)
                   for g, members in groups.items() for i in members}
    return assignments, passes, sorted(forced_train)


def build(project=PROJECT, preview=False):
    pool = project / "data/training/v1"
    consumed = [pool / name for name in ("train.csv", "metadata.jsonl", "audit.json")]
    consumed.append(project / "scripts/phase_4/split_training_v1.py")
    input_hashes = {p.relative_to(project).as_posix(): file_sha(p) for p in consumed}
    with (pool / "train.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected v1 schema")
        rows = list(reader)
    metas = [json.loads(line) for line in (pool / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    metadata = {m["id"]: m for m in metas}
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(rows) or len(metadata) != len(metas) or set(ids) != set(metadata):
        raise ValueError("Nonunique IDs or mismatched metadata")
    upstream = json.loads((pool / "audit.json").read_text(encoding="utf-8"))
    for name, checksum in upstream["output_sha256"].items():
        if file_sha(project / name) != checksum:
            raise ValueError("v1 differs from its recorded checksum")
    labels = defaultdict(set)
    for row in rows:
        if not row["prompt"].strip() or row["route"] not in {"direct", "internet", "rag"} or not row["label_reason"].strip():
            raise ValueError("Unresolved or invalid training row")
        key = json.dumps([" ".join(unicodedata.normalize("NFC", row[k]).casefold().split())
                          for k in ("prompt", "user_context")])
        labels[key].add(row["route"])
    if any(len(value) > 1 for value in labels.values()):
        raise ValueError("Conflicting labels for identical inputs")
    groups, links, repeated = dependencies(rows, metadata)
    assignments, passes, forced_train = partition(rows, metadata, groups)
    grouped_splits = defaultdict(set)
    for row in rows:
        grouped_splits[metadata[row["id"]]["training_group_id"]].add(assignments[row["id"]][0])
    assert all(len(splits) == 1 for splits in grouped_splits.values())
    assert all(assignments[link["left_id"]][0] == assignments[link["right_id"]][0] for link in links)
    assert all(len({assignments[rows[i]["id"]][0] for i in members}) == 1 for members in repeated.values())

    out = project / "data/development/v1"
    payloads, summaries = {}, {}
    for split in ("train", "validation"):
        selected = sorted((r for r in rows if assignments[r["id"]][0] == split),
                          key=lambda r: (sha((SEED + r["id"]).encode()), r["id"]))
        counts = Counter(r["route"] for r in selected)
        if set(counts) != {"direct", "internet", "rag"}:
            raise ValueError("Missing route in partition")
        strata = sum((Counter(row_strata(r, metadata[r["id"]])) for r in selected), Counter())
        summaries[split] = {"rows": len(selected), "groups": len({assignments[r["id"]][1] for r in selected}),
                            "route_counts": dict(counts), "coverage": dict(strata)}
        payloads[out / f"{split}.csv"] = csv_data(selected, FIELDS)
        payloads[out / f"{split}.metadata.jsonl"] = "".join(
            json.dumps({**metadata[r["id"]], "development_split": split,
                        "development_group_id": assignments[r["id"]][1]}, ensure_ascii=False, sort_keys=True) + "\n"
            for r in selected).encode("utf-8")
    manifest = [{"id": r["id"], "training_group_id": metadata[r["id"]]["training_group_id"],
                 "development_group_id": assignments[r["id"]][1], "split": assignments[r["id"]][0]}
                for r in sorted(rows, key=lambda r: r["id"])]
    payloads[out / "assignments.csv"] = csv_data(manifest, ["id", "training_group_id", "development_group_id", "split"])
    payloads[out / "wording_links.csv"] = csv_data(links, ["left_id", "right_id", "kind", "jaccard"])
    warnings = [
        "Lexical duplicate screening is not exhaustive semantic paraphrase review.",
        "TAT-QA report identities are unavailable: excerpt groups do not guarantee whole-report independence.",
        "Shared public URLs and entities are not dependency groups; validation estimates in-source generalization.",
        "All 3,002 original TAT-QA rows repeat one explicit document-reference context; QASPER also uses regular source-binding wording.",
        "Only twelve checked supplied-evidence counterparts exist; broader sufficiency and boundary coverage remains limited.",
        "Labels are model/policy-derived, not human-verified.",
    ]
    repeated_groups = [v for v in repeated.values() if len(v) > 1]
    audit = {"version": VERSION, "seed": SEED, "validation_target": VALIDATION_FRACTION,
             "validation_actual": summaries["validation"]["rows"] / len(rows),
             "input_sha256": input_hashes, "splits": summaries, "input_features": ["prompt", "user_context"],
             "forbidden_features": ["id", "route", "label_reason", "all provenance, answers and companion metadata"],
             "grouping": {"original_groups": len(grouped_splits), "development_groups": len(groups),
                          "largest_group_rows": max(map(len, groups.values())),
                          "rules": ["all v1 dependency groups", "normalized identical prompt regardless of context",
                                    "prompt word-trigram Jaccard >= 0.85 with at least six words"],
                          "near_duplicate_links": sum(x["kind"] == "prompt_word_trigram" for x in links),
                          "repeated_prompt_groups": len(repeated_groups),
                          "repeated_prompt_extra_rows": sum(len(v) - 1 for v in repeated_groups)},
             "checks": {"rows_preserved": sum(s["rows"] for s in summaries.values()) == len(rows),
                        "original_groups_crossing_splits": 0, "detected_wording_links_crossing_splits": 0,
                        "identical_normalized_prompts_crossing_splits": 0, "identical_full_input_label_conflicts": 0,
                        "test_data_read": False, "features_fitted": False, "mining_or_training_run": False},
             "allocation": {"method": "deterministic whole-group greedy balance with single-group refinement",
                            "dimensions": ["route", "source/route", "source/route/context presence", "supplied-evidence controls", "authored domain/route"],
                            "refinement_passes": passes, "performance_used_for_assignment": False},
             "limitations": warnings,
             "output_sha256": {p.relative_to(project).as_posix(): sha(b) for p, b in payloads.items()}}
    audit["allocation"]["forced_training_groups_exceeding_route_validation_quota"] = forced_train
    payloads[out / "audit.json"] = json_data(audit)
    if not preview:
        present = [p.exists() for p in payloads]
        if any(present):
            if not all(present) or any(p.read_bytes() != b for p, b in payloads.items()):
                raise FileExistsError("Existing development v1 differs or is partial; preserve it and use a new version")
            print("Kept byte-identical development v1.")
        else:
            if any(file_sha(project / name) != checksum for name, checksum in input_hashes.items()):
                raise ValueError("Input changed during split")
            out.mkdir(parents=True, exist_ok=True)
            for path, payload in payloads.items():
                with path.open("xb") as handle:
                    handle.write(payload)
            print("Created data/development/v1 (training, validation, metadata, assignments, wording links and audit).")
    print(json.dumps({"splits": {s: {k: v for k, v in stats.items() if k != "coverage"} for s, stats in summaries.items()},
                      "grouping": audit["grouping"], "validation_percent": round(audit["validation_actual"] * 100, 3)}, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    build(preview=parser.parse_args().preview)
