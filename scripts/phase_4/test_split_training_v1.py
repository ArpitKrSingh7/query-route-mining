"""Check dependency protection and exact near-duplicate candidate retrieval."""
import itertools
from pathlib import Path
import random
import runpy
import unittest

API = runpy.run_path(str(Path(__file__).with_name("split_training_v1.py")))


def fixture(prompts):
    rows = [{"id": str(i), "prompt": prompt, "user_context": f"context {i}",
             "route": ("direct", "rag", "internet")[i % 3], "label_reason": "fixture"}
            for i, prompt in enumerate(prompts)]
    metadata = {r["id"]: {"source_dataset": "fixture", "training_group_id": "g" + r["id"],
                           "training_v1": {"selection_reason": "fixture"}} for r in rows}
    return rows, metadata


class SplitChecks(unittest.TestCase):
    def test_transitive_documents_and_question_wording(self):
        rows, metadata = fixture(["Which method was used?", "Which method was used?", "Explain this unrelated task."])
        metadata["1"]["training_group_id"] = metadata["2"]["training_group_id"]
        groups, _, _ = API["dependencies"](rows, metadata)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(next(iter(groups.values()))), 3)

    def test_prefix_join_matches_exhaustive_search(self):
        rng = random.Random(17)
        base = [" ".join(f"topic{t}word{i}" for i in range(40)) for t in range(8)]
        prompts = []
        for prompt in base:
            prompts.append(prompt)
            for _ in range(12):
                words = prompt.split()
                for position in rng.sample(range(40), rng.randrange(1, 5)):
                    words[position] = "replacement" + str(rng.randrange(1000))
                prompts.append(" ".join(words))
        rows, metadata = fixture(prompts)
        _, links, _ = API["dependencies"](rows, metadata)
        actual = {frozenset((x["left_id"], x["right_id"])) for x in links
                  if x["kind"] == "prompt_word_trigram"}
        expected = set()
        for left, right in itertools.combinations(rows, 2):
            def shingles(row):
                words = row["prompt"].split()
                return set(zip(words, words[1:], words[2:]))
            a, b = shingles(left), shingles(right)
            if len(a & b) / len(a | b) >= 0.85:
                expected.add(frozenset((left["id"], right["id"])))
        self.assertEqual(actual, expected)

    def test_partition_preserves_groups_and_repeats(self):
        rows, metadata = fixture([f"Explain independently authored question number {i}" for i in range(120)])
        # Make question wording distinct enough that these form singleton groups.
        groups = {f"g{i}": [i] for i in range(len(rows))}
        groups["g0"] = [0, 1, 2]
        del groups["g1"], groups["g2"]
        first = API["partition"](rows, metadata, groups)
        second = API["partition"](rows, metadata, dict(reversed(list(groups.items()))))
        self.assertEqual(first, second)
        assignments = first[0]
        self.assertEqual(len({assignments[str(i)][0] for i in range(3)}), 1)
        self.assertEqual(sum(v[0] == "validation" for v in assignments.values()), 18)


if __name__ == "__main__":
    unittest.main()
