"""Check isolation, field boundaries, persistence and immutable feature outputs."""
import copy
import csv
import io
import json
from pathlib import Path
import pickle
import runpy
import tempfile
import unittest

import numpy as np
from scipy import sparse

SCRIPT = Path(__file__).with_name("prepare_features.py")
API = runpy.run_path(str(SCRIPT))
CONFIG = json.loads(SCRIPT.with_name("feature_config.json").read_text(encoding="utf-8"))


def small_config():
    config = copy.deepcopy(CONFIG)
    config["transactions"]["min_training_document_count"] = 2
    config["tfidf"]["word_min_df"] = 1
    config["tfidf"]["char_min_df"] = 1
    return config


def fixture_rows():
    return [
        {"id": "a", "prompt": "Don't search the web in 2026; rewrite this.", "user_context": "The supplied text is complete.", "route": "direct", "label_reason": "private reason a"},
        {"id": "b", "prompt": "Search the web in 2026 for the latest record.", "user_context": "", "route": "internet", "label_reason": "private reason b"},
        {"id": "c", "prompt": "Search the archived document for the record.", "user_context": "Use the archived document only.", "route": "rag", "label_reason": "private reason c"},
        {"id": "d", "prompt": "Rewrite the supplied text without searching.", "user_context": "The supplied text is complete.", "route": "direct", "label_reason": "private reason d"},
    ]


class FeatureChecks(unittest.TestCase):
    def test_transactions_keep_fields_negation_dates_and_distinct_items(self):
        row = {"prompt": "Don’t search search in 2026", "user_context": "Search here"}
        items = API["transaction_items"](row, CONFIG)
        self.assertIn("prompt:w1:don't", items)
        self.assertIn("prompt:w1:2026", items)
        self.assertIn("prompt:w2:don't search", items)
        self.assertIn("user_context:w1:search", items)
        self.assertEqual(sum(item == "prompt:w1:search" for item in items), 1)
        self.assertNotIn("prompt:w2:2026 search", items)

    def test_only_training_document_counts_choose_items(self):
        train = [{"prompt": "repeat repeat", "user_context": ""},
                 {"prompt": "other", "user_context": ""}]
        vocabulary, counts = API["fit_transactions"](train, small_config())
        self.assertEqual(counts["prompt:w1:repeat"], 1)
        self.assertNotIn("prompt:w1:repeat", vocabulary)
        before = dict(vocabulary)
        API["transform_transactions"]([{"prompt": "validationonly repeat", "user_context": ""}] * 5, vocabulary, small_config())
        self.assertEqual(vocabulary, before)
        self.assertFalse(any("validationonly" in item for item in vocabulary))

    def test_metadata_and_targets_do_not_change_features(self):
        rows = fixture_rows()
        changed = [{**row, "id": "secret", "route": "poison", "label_reason": "poison",
                    "reference_answers": "poison", "source_dataset": "poison"} for row in rows]
        original = API["inputs_only"](rows)
        clean = API["inputs_only"](changed)
        self.assertEqual(original, clean)
        self.assertEqual(API["fit_transactions"](original, small_config()), API["fit_transactions"](clean, small_config()))
        for a, b in zip(rows, changed, strict=True):
            self.assertEqual(API["transaction_items"](a, CONFIG), API["transaction_items"](b, CONFIG))

    def test_validation_cannot_fit_vocab_or_idf_and_pickle_replays(self):
        vectorizers, matrix, columns, blocks = API["fit_tfidf"](API["inputs_only"](fixture_rows()), small_config())
        snapshot = {key: (dict(value.vocabulary_), value.idf_.copy()) for key, value in vectorizers.items()}
        validation = [{"prompt": "validationonlytoken", "user_context": "anotherunseentoken"}]
        transformed = API["transform_tfidf"](validation, vectorizers)
        for key, value in vectorizers.items():
            self.assertEqual(value.vocabulary_, snapshot[key][0])
            np.testing.assert_array_equal(value.idf_, snapshot[key][1])
        self.assertNotIn("prompt:word:validationonlytoken", columns)
        restored = pickle.loads(pickle.dumps(vectorizers))
        self.assertEqual((API["transform_tfidf"](validation, restored) != transformed).nnz, 0)
        self.assertEqual(matrix.shape[1], transformed.shape[1])
        self.assertEqual(blocks[-1]["stop"], len(columns))
        self.assertGreaterEqual(float(matrix.data.min()), 0)
        API["matrix_summary"](matrix)

    def test_build_aligns_artifacts_and_refuses_changed_outputs(self):
        scratch = SCRIPT.resolve().parents[2] / "artifacts/feature-checks"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            project = Path(temporary).resolve()
            scripts = project / "scripts/phase_4"
            scripts.mkdir(parents=True)
            (scripts / SCRIPT.name).write_bytes(SCRIPT.read_bytes())
            (scripts / "feature_config.json").write_text(json.dumps(small_config()), encoding="utf-8")
            data = project / "data/development/v1"
            data.mkdir(parents=True)
            hashes = {}
            for split, rows in (("train", fixture_rows()), ("validation", [{**fixture_rows()[1], "id": "v", "prompt": "validationonlytoken"}])):
                stream = io.StringIO(newline="")
                writer = csv.DictWriter(stream, ["id", "prompt", "user_context", "route", "label_reason"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
                (data / f"{split}.csv").write_text(stream.getvalue(), encoding="utf-8")
                meta = [{"id": row["id"], "source_dataset": "fixture", "development_group_id": split + row["id"],
                         "training_v1": {"selection_reason": "fixture"}} for row in rows]
                (data / f"{split}.metadata.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta), encoding="utf-8")
                for suffix in ("csv", "metadata.jsonl"):
                    path = data / f"{split}.{suffix}"
                    hashes[path.relative_to(project).as_posix()] = API["file_sha"](path)
            (data / "audit.json").write_text(json.dumps({"output_sha256": hashes}), encoding="utf-8")
            local = runpy.run_path(str(scripts / SCRIPT.name))
            audit = local["build"](project)
            self.assertEqual(local["build"](project), audit)
            folder = project / "artifacts/features/v1"
            matrix = sparse.load_npz(folder / "train.tfidf.npz")
            np.testing.assert_array_equal(np.load(folder / "train.targets.npy"), [0, 1, 2, 0])
            self.assertEqual(matrix.shape[0], 4)
            self.assertEqual(len((folder / "validation.transactions.txt").read_text().splitlines()), 1)
            self.assertFalse(audit["checks"]["test_data_read"])
            vocabulary = json.loads((folder / "transaction_vocabulary.json").read_text())
            self.assertTrue(all("validationonlytoken" not in item for item in vocabulary))
            with (folder / "train.transactions.txt").open("a") as handle:
                handle.write("1\n")
            with self.assertRaises(ValueError):
                local["build"](project)


if __name__ == "__main__":
    unittest.main()
