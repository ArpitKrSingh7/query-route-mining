"""Prepare training-fitted text features and transactions; never mine or fit classifiers.

Only prompt and user_context enter the feature functions. Metadata and labels are
used separately for alignment, targets and descriptive coverage checks. Persisted
vectorizers expect normalize_text before transform, as transform_tfidf does.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import platform
import re
import tempfile
import unicodedata

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

PROJECT = Path(__file__).resolve().parents[2]
FIELDS = ("prompt", "user_context")
TOKEN_PATTERN = r"(?u)\b\w+(?:['’]\w+)*\b"


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def normalize_text(text):
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").casefold()


def words(text):
    return re.findall(TOKEN_PATTERN, normalize_text(text))


def inputs_only(rows):
    return [{field: row[field] for field in FIELDS} for row in rows]


def bin_name(count, bounds):
    if count == 0:
        return "0"
    lower = 1
    for upper in bounds:
        if count <= upper:
            return f"{lower}-{upper}"
        lower = upper + 1
    return f"{lower}+"


def transaction_items(row, config):
    """Distinct observable items: field prefixes prevent prompt/context collisions."""
    result = set()
    settings = config["transactions"]
    lengths = {}
    for field in FIELDS:
        tokens = words(row[field])
        lengths[field] = len(tokens)
        for size in range(settings["word_ngram_range"][0], settings["word_ngram_range"][1] + 1):
            for i in range(len(tokens) - size + 1):
                result.add(f"{field}:w{size}:" + " ".join(tokens[i:i + size]))
    result.add("shape:context:" + ("present" if row["user_context"].strip() else "empty"))
    result.add("shape:prompt_words:" + bin_name(lengths["prompt"], settings["prompt_word_bins"]))
    result.add("shape:context_words:" + bin_name(lengths["user_context"], settings["context_word_bins"]))
    return result


def fit_transactions(training_inputs, config):
    counts = Counter()
    for row in training_inputs:
        counts.update(transaction_items(row, config))
    minimum = config["transactions"]["min_training_document_count"]
    # Keep observed structural bins even when rare; the cutoff applies to lexical items.
    kept = sorted(item for item, count in counts.items() if count >= minimum or item.startswith("shape:"))
    vocabulary = {item: i + 1 for i, item in enumerate(kept)}
    return vocabulary, counts


def transform_transactions(rows, vocabulary, config):
    return [sorted(vocabulary[item] for item in transaction_items(row, config) if item in vocabulary) for row in rows]


def fit_tfidf(training_inputs, config):
    """Fit four nonnegative blocks using training text only; do not fit any estimator."""
    settings = config["tfidf"]
    vectorizers, blocks, columns, slices = {}, [], [], []
    for field in FIELDS:
        texts = [normalize_text(row[field]) for row in training_inputs]
        for channel in ("word", "char"):
            key = f"{field}:{channel}"
            options = {
                "lowercase": False, "sublinear_tf": settings["sublinear_tf"],
                "dtype": np.float32, "norm": "l2", "smooth_idf": True,
                "min_df": settings[f"{channel}_min_df"],
                "max_features": settings[f"{channel}_max_features_per_field"],
                "ngram_range": tuple(settings[f"{channel}_ngram_range"]),
            }
            options.update({"analyzer": "word", "token_pattern": TOKEN_PATTERN} if channel == "word"
                           else {"analyzer": "char_wb"})
            vectorizer = TfidfVectorizer(**options)
            block = vectorizer.fit_transform(texts).tocsr()
            names = [key + ":" + term for term in vectorizer.get_feature_names_out()]
            slices.append({"name": key, "start": len(columns), "stop": len(columns) + len(names)})
            columns.extend(names)
            blocks.append(block)
            vectorizers[key] = vectorizer
    matrix = normalize(sparse.hstack(blocks, format="csr", dtype=np.float32), copy=False)
    return vectorizers, matrix, columns, slices


def transform_tfidf(rows, vectorizers):
    blocks = []
    for key, vectorizer in vectorizers.items():
        field = key.split(":")[0]
        blocks.append(vectorizer.transform([normalize_text(row[field]) for row in rows]))
    return normalize(sparse.hstack(blocks, format="csr", dtype=np.float32), copy=False)


def read_development(project):
    folder = project / "data/development/v1"
    audit_path = folder / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    hashes = {audit_path.relative_to(project).as_posix(): file_sha(audit_path)}
    rows, metadata = {}, {}
    for split in ("train", "validation"):
        for suffix in ("csv", "metadata.jsonl"):
            path = folder / f"{split}.{suffix}"
            name = path.relative_to(project).as_posix()
            hashes[name] = file_sha(path)
            if hashes[name] != audit["output_sha256"][name]:
                raise ValueError("Development checksum mismatch: " + name)
        with (folder / f"{split}.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["id", "prompt", "user_context", "route", "label_reason"]:
                raise ValueError("Unexpected input schema")
            rows[split] = list(reader)
        metadata[split] = [json.loads(line) for line in (folder / f"{split}.metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        if [r["id"] for r in rows[split]] != [m["id"] for m in metadata[split]]:
            raise ValueError("Input/metadata alignment mismatch")
        if len({r["id"] for r in rows[split]}) != len(rows[split]):
            raise ValueError("Duplicate row IDs")
    if {r["id"] for r in rows["train"]} & {r["id"] for r in rows["validation"]}:
        raise ValueError("IDs overlap between partitions")
    if {m["development_group_id"] for m in metadata["train"]} & {m["development_group_id"] for m in metadata["validation"]}:
        raise ValueError("Dependency groups overlap between partitions")
    return rows, metadata, hashes


def percentiles(values):
    return {str(p): round(float(np.percentile(values, p)), 2) for p in (0, 25, 50, 75, 90, 95, 99, 100)}


def matrix_summary(matrix):
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Features must be finite and nonnegative")
    norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    if not np.allclose(norms[norms > 0], 1, atol=1e-5):
        raise ValueError("Nonempty feature rows must have unit L2 norm")
    return {"shape": list(matrix.shape), "nonzero_values": matrix.nnz,
            "empty_rows": int(np.count_nonzero(matrix.getnnz(axis=1) == 0)),
            "storage_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
            "dtype": str(matrix.dtype)}


def coverage(rows, metadata, transactions, vocabulary, config):
    by_source_route = Counter()
    by_route_context = Counter()
    controls = Counter()
    lexical_empty = Counter()
    context_counts = Counter()
    retained = Counter()
    total = Counter()
    for row, meta, items in zip(rows, metadata, transactions, strict=True):
        by_source_route[f"{meta['source_dataset']}/{row['route']}"] += 1
        by_route_context[f"{row['route']}/" + ("context" if row["user_context"].strip() else "empty")] += 1
        if meta["training_v1"]["selection_reason"] == "checked_supplied_evidence_counterpart":
            controls[meta["source_dataset"]] += 1
        candidates = transaction_items(row, config)
        lexical = {item for item in candidates if not item.startswith("shape:")}
        if not any(item in vocabulary for item in lexical):
            lexical_empty[row["route"]] += 1
        for field in FIELDS:
            terms = {item for item in lexical if item.startswith(field + ":")}
            retained[field] += sum(item in vocabulary for item in terms)
            total[field] += len(terms)
        if row["user_context"].strip():
            context_counts[normalize_text(row["user_context"]) ] += 1
    largest = context_counts.most_common(1)
    return {"rows": len(rows), "routes": dict(Counter(row["route"] for row in rows)),
            "by_source_route": dict(sorted(by_source_route.items())),
            "by_route_context": dict(sorted(by_route_context.items())),
            "checked_supplied_evidence_controls": dict(controls),
            "transaction_sizes": percentiles([len(items) for items in transactions]),
            "rows_without_retained_lexical_items_by_route": dict(lexical_empty),
            "retained_lexical_item_occurrence_fraction": {field: round(retained[field] / max(total[field], 1), 5) for field in FIELDS},
            "largest_repeated_nonempty_context_rows": largest[0][1] if largest else 0,
            "largest_repeated_context_sha256": hashlib.sha256(largest[0][0].encode()).hexdigest() if largest else None,
            "prompt_word_counts": percentiles([len(words(row["prompt"])) for row in rows]),
            "context_word_counts": percentiles([len(words(row["user_context"])) for row in rows])}


def inspect_training_items(rows, metadata, vocabulary, config):
    stats = defaultdict(lambda: {"routes": Counter(), "sources": Counter(), "groups": set()})
    for row, meta in zip(rows, metadata, strict=True):
        for item in transaction_items(row, config):
            if item in vocabulary:
                stats[item]["routes"][row["route"]] += 1
                stats[item]["sources"][meta["source_dataset"]] += 1
                stats[item]["groups"].add(meta["development_group_id"])
    # Descriptive single-item checks, not mined association rules or selected features.
    ordered = sorted(stats, key=lambda item: (-sum(stats[item]["routes"].values()), item))
    chosen = ordered[:20]
    for field in FIELDS:
        for route in config["routes"]:
            candidates = [item for item in ordered if item.startswith(field + ":") and stats[item]["routes"][route] >= 100]
            candidates.sort(key=lambda item: (-stats[item]["routes"][route] / sum(stats[item]["routes"].values()),
                                               -stats[item]["routes"][route], item))
            chosen.extend(candidates[:5])
    return [{"item": item, "training_count": sum(stats[item]["routes"].values()),
             "routes": dict(stats[item]["routes"]), "sources": dict(stats[item]["sources"]),
             "dependency_groups": len(stats[item]["groups"])} for item in dict.fromkeys(chosen)]


def write_alignment(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["row_index", "id"])
        writer.writerows((i, row["id"]) for i, row in enumerate(rows))


def verify_existing(folder, input_hashes, environment):
    path = folder / "audit.json"
    if not path.exists():
        raise FileExistsError("Partial feature version exists; preserve it and use a new version")
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["input_sha256"] != input_hashes or audit["environment"] != environment:
        raise FileExistsError("Feature inputs, code or environment changed; preserve v1 and use a new version")
    for name, expected in audit["output_sha256"].items():
        if file_sha(folder / name) != expected:
            raise ValueError("Feature output checksum mismatch: " + name)
    return audit


def build(project=PROJECT):
    project = Path(project).resolve()
    config_path = project / "scripts/phase_4/feature_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["input_fields"] != list(FIELDS):
        raise ValueError("Only prompt and user_context may be features")
    rows, metadata, input_hashes = read_development(project)
    for path in (config_path, Path(__file__).resolve()):
        input_hashes[path.relative_to(project).as_posix()] = file_sha(path)
    environment = {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    folder = project / "artifacts/features/v1"
    if folder.exists():
        audit = verify_existing(folder, input_hashes, environment)
        print("Verified existing feature v1; no refitting or overwriting.")
        return audit
    model_inputs = {split: inputs_only(records) for split, records in rows.items()}
    print("Fitting transaction vocabulary on training only...", flush=True)
    vocabulary, counts = fit_transactions(model_inputs["train"], config)
    transactions = {split: transform_transactions(records, vocabulary, config) for split, records in model_inputs.items()}
    print(f"Transaction items: {len(vocabulary):,}. Fitting training-only word/character TF-IDF...", flush=True)
    vectorizers, train_matrix, columns, blocks = fit_tfidf(model_inputs["train"], config)
    validation_matrix = transform_tfidf(model_inputs["validation"], vectorizers)
    matrices = {"train": train_matrix, "validation": validation_matrix}
    summaries = {split: coverage(rows[split], metadata[split], transactions[split], vocabulary, config) for split in rows}
    for split, matrix in matrices.items():
        summaries[split]["tfidf"] = matrix_summary(matrix)
    inspected = inspect_training_items(rows["train"], metadata["train"], vocabulary, config)
    limitations = [
        "Regular document-reference wording and source/domain concentration remain possible shortcuts.",
        "Only ten checked supplied-evidence controls are in training and two in validation.",
        "A lexical vocabulary is not a context-sufficiency detector; context presence alone cannot establish the route.",
        "Rare lexical items below training count 25 are omitted from transactions, but TF-IDF uses separate lower cutoffs.",
        "No semantic encoder is loaded in this step; original fields remain intact for the later frozen-encoder benchmark.",
        "Known grouping and lexical checks do not establish exhaustive semantic or whole-report independence.",
        "No labels or examples were changed; inherited coverage gaps remain for review before model fitting.",
    ]
    base = folder.parent
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="feature-build-", dir=base) as staging:
        stage = Path(staging) / "v1"
        stage.mkdir()
        write_json(stage / "config.json", config)
        write_json(stage / "transaction_vocabulary.json", vocabulary)
        write_json(stage / "tfidf_columns.json", columns)
        write_json(stage / "training_item_review.json", inspected)
        with (stage / "tfidf_vectorizers.pkl").open("wb") as handle:
            pickle.dump(vectorizers, handle, protocol=5)
        with (stage / "items.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["item_id", "item", "training_document_count"])
            writer.writerows((identifier, item, counts[item]) for item, identifier in vocabulary.items())
        route_codes = {route: i for i, route in enumerate(config["routes"])}
        for split in rows:
            sparse.save_npz(stage / f"{split}.tfidf.npz", matrices[split])
            np.save(stage / f"{split}.targets.npy", np.array([route_codes[row["route"]] for row in rows[split]], dtype=np.int8))
            write_alignment(stage / f"{split}.rows.csv", rows[split])
            with (stage / f"{split}.transactions.txt").open("w", encoding="utf-8", newline="\n") as handle:
                for items in transactions[split]:
                    if not items:
                        raise ValueError("Empty SPMF transaction")
                    handle.write(" ".join(map(str, items)) + "\n")
        samples = []
        for route in config["routes"]:
            for present in (False, True):
                candidates = [row for row in rows["train"] if row["route"] == route and bool(row["user_context"].strip()) == present]
                if candidates:
                    row = min(candidates, key=lambda r: (abs(len(words(r["prompt"])) - 12), r["id"]))
                    samples.append({"id": row["id"], "route": route, **{field: row[field] for field in FIELDS},
                                    "retained_items": sorted(item for item in transaction_items(row, config) if item in vocabulary)})
        write_json(stage / "training_examples.json", samples)
        audit = {"version": config["version"], "input_sha256": input_hashes, "environment": environment,
                 "input_fields": list(FIELDS), "target_codes": route_codes, "tfidf_blocks": blocks,
                 "transaction_items": len(vocabulary), "splits": summaries, "limitations": limitations,
                 "checks": {"training_only_vocabulary_and_idf": True, "validation_transform_only": True,
                            "ids_labels_reasons_metadata_excluded_from_features": True, "dependency_groups_disjoint": True,
                            "test_data_read": False, "itemsets_or_rules_mined": False, "classifiers_fitted": False},
                 "output_sha256": {path.name: file_sha(path) for path in sorted(stage.iterdir())}}
        write_json(stage / "audit.json", audit)
        if any(file_sha(project / name) != expected for name, expected in input_hashes.items()):
            raise ValueError("Input changed during feature preparation")
        stage.rename(folder)
    print(json.dumps({"transaction_items": audit["transaction_items"],
                      "tfidf": {split: summary["tfidf"] for split, summary in summaries.items()}}, indent=2))
    return audit


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
