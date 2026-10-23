"""Independently check every binary auxiliary column using sorted row-list joins."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import runpy

import numpy as np
from scipy import sparse

PROJECT = Path(__file__).resolve().parents[2]


def verify(project=PROJECT):
    project = Path(project).resolve()
    api = runpy.run_path(str(project / "scripts/phase_5/prepare_mined_features.py"))
    audit = api["verify"](project)
    current_config = json.loads((project / "scripts/phase_5/ablation_config.json").read_text(encoding="utf-8"))
    folder = project / current_config["feature_artifact"]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    fim = json.loads((folder / "fim-conditions.json").read_text(encoding="utf-8"))
    ranks = [(-entry["training_count"], len(entry["items"]), tuple(entry["items"])) for entry in fim]
    assert ranks == sorted(ranks) and len(fim) == max(config["fim"]["feature_counts"])
    raw_definitions = json.loads((folder / "text-items.columns.json").read_text(encoding="utf-8"))
    raw_columns = [tuple(entry["items"]) for entry in raw_definitions]
    for count in config["fim"]["feature_counts"]:
        augmented = json.loads((folder / f"text-items-fim{count}.columns.json").read_text(encoding="utf-8"))
        assert [tuple(entry["items"]) for entry in augmented if len(entry["items"]) == 1] == raw_columns, "Raw control base differs in FIM comparison"
    checked = 0
    for name in ("train", "validation"):
        transactions = [tuple(map(int, line.split())) for line in (project / "artifacts/features/v1" / (name + ".transactions.txt")).read_text().splitlines()]
        posting_lists = defaultdict(list)
        for row, transaction in enumerate(transactions):
            for item in transaction:
                posting_lists[item].append(row)
        postings = {item: np.array(rows, dtype=np.int32) for item, rows in posting_lists.items()}
        @lru_cache(maxsize=16000)
        def matching_rows(items):
            result = postings.get(items[0], np.array([], dtype=np.int32))
            for item in items[1:]:
                result = np.intersect1d(result, postings.get(item, np.array([], dtype=np.int32)), assume_unique=True)
            return result
        if name == "train":
            metadata = [json.loads(line) for line in (project / "data/development/v1/train.metadata.jsonl").read_text(encoding="utf-8").splitlines()]
            groups = [row["development_group_id"] for row in metadata]
            seen = {rows.tobytes() for rows in postings.values()}
            for entry in fim:
                found = matching_rows(tuple(entry["items"]))
                assert len(found) == entry["training_count"]
                assert len({groups[i] for i in found}) == entry["training_groups"] >= config["fim"]["minimum_training_groups"]
                assert len(found) <= config["fim"]["maximum_training_fraction"] * len(transactions)
                assert found.tobytes() not in seen, "FIM duplicates singleton/other FIM coverage"
                seen.add(found.tobytes())
        for variant in config["variants"]:
            definitions = json.loads((folder / (variant + ".columns.json")).read_text(encoding="utf-8"))
            matrix = sparse.load_npz(folder / (variant + "." + name + ".npz"))
            assert matrix.shape == (len(transactions), len(definitions))
            assert matrix.has_canonical_format and np.all(matrix.data == 1)
            csc = matrix.tocsc()
            for column, definition in enumerate(definitions):
                actual = csc.indices[csc.indptr[column]:csc.indptr[column + 1]]
                expected = matching_rows(tuple(definition["items"]))
                np.testing.assert_array_equal(actual, expected)
                checked += 1
            print(json.dumps({"verified_split": name, "variant": variant, "columns": matrix.shape[1]}), flush=True)
            del matrix, csc
        matching_rows.cache_clear()
    result = {"source_audit_sha256": api["sha"](folder / "audit.json"), "verifier_sha256": api["sha"](Path(__file__)),
              "all_binary_columns_independently_checked": checked, "all_fim_supports_and_groups_checked": len(fim),
              "fim_singleton_and_internal_coverage_duplicates_absent": True, "fim_ranking_checked": True,
              "input_output_hashes_verified": True}
    output = project / "artifacts/ablations/checks-v1/features.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != result:
        raise ValueError("Existing feature verification differs")
    api["save_json"](output, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    verify()
