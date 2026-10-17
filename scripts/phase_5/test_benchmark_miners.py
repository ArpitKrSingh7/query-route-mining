"""Independent correctness and resource-guard checks for the mining comparison."""
import copy
from itertools import combinations
import json
import math
from pathlib import Path
import random
import runpy
import sqlite3
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("benchmark_miners.py")
API = runpy.run_path(str(SCRIPT))
CONFIG = json.loads(SCRIPT.with_name("spmf_config.json").read_text(encoding="utf-8"))


class MiningChecks(unittest.TestCase):
    def setUp(self):
        scratch = SCRIPT.resolve().parents[2] / "artifacts/mining-checks"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=scratch)
        self.folder = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_exact_support_and_algorithm_parameter_positions(self):
        for rows in (1, 3, 6, 24, 24370):
            for count in {1, rows, max(1, rows // 3)}:
                value = API["support_fraction"](count, rows)
                self.assertEqual(math.ceil(float(value) * rows), count)
        for count in (25, 50, 100, 250):
            value = API["support_fraction"](count, 24370)
            self.assertEqual(math.ceil(float(value) * 24370), count)
        self.assertEqual(API["miner_arguments"]("Eclat", 2, 6, 3)[1:], ["false", "3"])
        self.assertEqual(API["miner_arguments"]("FPGrowth_itemsets", 2, 6, 3)[1:], ["3", "1"])
        with self.assertRaises(ValueError):
            API["support_fraction"](0, 6)

    def test_apriori_agrees_with_exhaustive_counts(self):
        rng = random.Random(17)
        for _ in range(20):
            rows = [set(rng.sample(range(1, 8), rng.randint(1, 6))) for _ in range(15)]
            for maximum in (1, 2, 3):
                expected = {}
                for size in range(1, maximum + 1):
                    for candidate in combinations(range(1, 8), size):
                        count = sum(set(candidate).issubset(row) for row in rows)
                        if count >= 4:
                            expected[candidate] = count
                self.assertEqual(API["apriori_reference"](rows, 4, maximum), expected)

    def test_canonical_comparison_ignores_order_but_not_support(self):
        outputs = ["@FILETYPE=frequent\n1 #SUP: 4\n3 1 #SUP: 2\n", "1 3 #SUP: 2\n1 #SUP: 4\n",
                   "1 3 #SUP: 3\n1 #SUP: 4\n"]
        identities = []
        for i, text in enumerate(outputs):
            path = self.folder / f"output{i}.txt"
            path.write_text(text, encoding="utf-8")
            identities.append(API["normalize_output"](path, self.folder / f"output{i}.sqlite", 2, 6, 3, {1, 3}))
        self.assertEqual(identities[0], identities[1])
        self.assertNotEqual(identities[0]["canonical_sha256"], identities[2]["canonical_sha256"])

    def test_bad_or_duplicate_patterns_are_rejected(self):
        for i, text in enumerate(("1 1 #SUP: 3\n", "1 2 3 4 #SUP: 3\n", "1 #SUP: 1\n", "99 #SUP: 3\n", "1 #SUP: 3\n1 #SUP: 3\n")):
            path = self.folder / f"bad{i}.txt"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises((ValueError, sqlite3.IntegrityError)):
                API["normalize_output"](path, self.folder / f"bad{i}.sqlite", 2, 6, 3, {1, 2, 3, 4})

    def test_independent_recount_rejects_incorrect_combination_support(self):
        path = self.folder / "wrong.txt"
        path.write_text("1 #SUP: 3\n2 #SUP: 2\n1 2 #SUP: 3\n", encoding="utf-8")
        database = self.folder / "wrong.sqlite"
        API["normalize_output"](path, database, 1, 3, 3, {1, 2})
        with self.assertRaises(ValueError):
            API["independent_check"](database, [(1, 2), (1, 2), (1,)], 1, 256, {1: "one", 2: "two"})

    def test_timeout_and_output_limit_are_incomplete(self):
        for name, python_code in (("timeout", "import time; time.sleep(5)"),
                ("output_limit", "import pathlib,sys,time; p=pathlib.Path(sys.argv[sys.argv.index('MiningRunner')+3]); p.write_text('x'*1000); time.sleep(5)")):
            config = copy.deepcopy(CONFIG)
            config["java_options"] = ["-c", python_code]
            config["timeout_seconds_per_run"] = 0.2 if name == "timeout" else 3
            config["max_output_bytes_per_run"] = 16
            tool = {"java": sys.executable, "jar": "unused.jar", "runner": "unused"}
            record, _ = API["run_miner"](self.folder, tool, config, self.folder, "LCMFreq", 1, self.folder / "input.txt", 1, name)
            self.assertEqual(record["status"], name)


if __name__ == "__main__":
    unittest.main()
