"""Inspect, clean and align four separate candidate sources; never merge or label."""
import argparse
import ast
import bz2
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import unicodedata

PROJECT = Path(__file__).resolve().parents[2]
DATASETS = ("qasper", "tatqa", "crag", "frames")
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
# Individually inspected source noise, not a rule excluding short questions.
SOURCE_NOISE = {
    "qasper-212495af630c16745d0fcb614119d75327952271": "asdfasdaf",
    "qasper-2d1c0618b6106a57777b8d6bbf897712d9db7abc": "asdfasdf",
    "qasper-8e898bec123c70315db44f6c8002adc8bf4486ad": "asdfasd",
    "qasper-84aef81dae38e0dca0ad041141df60ab9ac29761": "asdf",
}


def normalize(text):
    if not isinstance(text, str):
        raise TypeError("Expected a string question")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return text if text.strip() else ""


def key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tatqa_context(record):
    # A context group, not a claim that the original financial report is identified.
    return key([record["table"]["table"], [p["text"] for p in record["paragraphs"]]])


def record(prompt, original_id, split, group, locator, answers, metadata):
    return {"prompt": prompt, "original_id": str(original_id), "source_split": split,
            "source_group_id": group, "source_locator": locator,
            "reference_answers": answers, "source_metadata": metadata}


def source_records(dataset, raw):
    folder = raw / dataset
    if dataset == "qasper":
        for archive_name, splits in (
            ("qasper-train-dev-v0.3.tgz", ("train", "dev")),
            ("qasper-test-and-evaluator-v0.3.tgz", ("test",)),
        ):
            # Read named JSON members only; never extract or execute bundled code.
            with tarfile.open(folder / archive_name, "r:gz") as archive:
                for split in splits:
                    member = f"qasper-{split}-v0.3.json"
                    papers = json.load(archive.extractfile(member))
                    for paper_id, paper in papers.items():
                        for index, qa in enumerate(paper["qas"]):
                            annotations = [a["answer"] for a in qa["answers"]]
                            answers = [a.get("free_form_answer") or a.get("extractive_spans") or
                                       a.get("yes_no") for a in annotations]
                            answers = [a for a in answers if a is not None]
                            yield record(qa["question"], qa["question_id"], split,
                                         f"qasper-paper-{paper_id}",
                                         {"file": f"qasper/{archive_name}", "member": member,
                                          "paper_id": paper_id, "question_index": index}, answers,
                                         {"paper_title": paper["title"],
                                          "unanswerable_annotations": [a["unanswerable"] for a in annotations],
                                          "requires_source_binding_review": True})
    elif dataset == "tatqa":
        # Gold test data is a companion annotation release, not extra training rows.
        gold = defaultdict(list)
        for index, context in enumerate(read_json(folder / "tatqa_dataset_test_gold.json")):
            for qindex, qa in enumerate(context["questions"]):
                gold[(tatqa_context(context), normalize(qa["question"]))].append((index, qindex, qa))
        for split in ("train", "dev", "test"):
            filename = f"tatqa_dataset_{split}.json"
            for index, context in enumerate(read_json(folder / filename)):
                context_key = tatqa_context(context)
                for qindex, qa in enumerate(context["questions"]):
                    annotation = qa
                    locator = {"file": f"tatqa/{filename}", "context_index": index,
                               "question_index": qindex, "table_uid": context["table"]["uid"]}
                    matches = gold.get((context_key, normalize(qa["question"])), []) if split == "test" else []
                    if len(matches) == 1:
                        gindex, gqindex, annotation = matches[0]
                        locator["gold_annotation"] = {"file": "tatqa/tatqa_dataset_test_gold.json",
                                                      "context_index": gindex, "question_index": gqindex}
                    metadata = {k: annotation[k] for k in ("answer_type", "answer_from", "scale", "req_comparison")
                                if k in annotation}
                    metadata.update({"requires_source_binding_review": True,
                                     "original_report_identity_available": False,
                                     "gold_match_count": len(matches) if split == "test" else None})
                    yield record(qa["question"], qa["uid"], split, "tatqa-context-" + context_key,
                                 locator, [annotation["answer"]] if "answer" in annotation else [], metadata)
    elif dataset == "crag":
        filename = "crag_task_1_and_2_dev_v4.jsonl.bz2"
        with bz2.open(folder / filename, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                qa = json.loads(line)
                if line_number % 500 == 0:
                    print("CRAG questions scanned:", line_number, flush=True)
                metadata = {k: qa[k] for k in ("query_time", "domain", "question_type", "static_or_dynamic", "split")}
                metadata["retrieved_page_urls"] = sorted({r["page_url"] for r in qa["search_results"] if r.get("page_url")})
                metadata["query_time_is_historical"] = True
                yield record(qa["query"], qa["interaction_id"],
                             {0: "validation", 1: "public_test"}[qa["split"]],
                             "crag-query-" + qa["interaction_id"],
                             {"file": f"crag/{filename}", "line": line_number},
                             [qa["answer"], *qa.get("alt_ans", [])], metadata)
    elif dataset == "frames":
        with (folder / "test.tsv").open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for index, qa in enumerate(reader, 1):
                if None in qa:
                    raise ValueError("Unexpected FRAMES field count")
                links = ast.literal_eval(qa["wiki_links"])
                if not isinstance(links, list) or not all(isinstance(url, str) for url in links):
                    raise ValueError("Unexpected FRAMES wiki_links format")
                original_links = links
                links = ["https://" + url if url.startswith("en.wikipedia.org/") else url for url in links]
                reference_metadata = {"reasoning_types": qa["reasoning_types"],
                                      "wikipedia_urls": sorted(set(links))}
                reference_flags = []
                if links != original_links:
                    reference_metadata["original_wikipedia_urls"] = original_links
                    reference_flags.append("reference_url_scheme_added")
                if any("\ufffd" in url for url in links):
                    reference_flags.append("replacement_character_in_reference_url")
                if any(not url.startswith(("https://", "http://")) for url in links):
                    reference_flags.append("reference_url_needs_review")
                reference_metadata["reference_url_flags"] = reference_flags
                yield record(qa["Prompt"], qa[""], "test",
                             "frames-question-" + str(index),
                             {"file": "frames/test.tsv", "data_row": index}, [qa["Answer"]],
                             reference_metadata)
    else:
        raise ValueError(dataset)


def inspect_schema(dataset, raw):
    folder = raw / dataset
    if dataset == "qasper":
        with tarfile.open(folder / "qasper-train-dev-v0.3.tgz", "r:gz") as archive:
            paper = next(iter(json.load(archive.extractfile("qasper-train-v0.3.json")).values()))
        return {"document_columns": sorted(paper), "question_columns": sorted(paper["qas"][0])}
    if dataset == "tatqa":
        context = read_json(folder / "tatqa_dataset_train.json")[0]
        return {"document_columns": sorted(context), "question_columns": sorted(context["questions"][0])}
    if dataset == "crag":
        with bz2.open(folder / "crag_task_1_and_2_dev_v4.jsonl.bz2", "rt", encoding="utf-8") as handle:
            return {"question_columns": sorted(json.loads(next(handle)))}
    with (folder / "test.tsv").open(encoding="utf-8-sig", newline="") as handle:
        return {"question_columns": next(csv.reader(handle, delimiter="\t"))}


def prepare(dataset, raw):
    rows, metadata = [], []
    stats = Counter()
    splits, groups, inputs, group_inputs, values = Counter(), Counter(), Counter(), Counter(), defaultdict(Counter)
    seen = set()
    excluded = []
    for source in source_records(dataset, raw):
        stats["input_records"] += 1
        original_prompt = source.pop("prompt")
        prompt = normalize(original_prompt)
        stats["normalized_questions"] += prompt != original_prompt
        if not prompt:
            excluded.append({"original_id": source["original_id"], "reason": "empty_question",
                             "source_locator": source["source_locator"]})
            continue
        identifier = dataset + "-" + source["original_id"]
        if identifier in SOURCE_NOISE:
            if prompt != SOURCE_NOISE[identifier]:
                raise ValueError("Previously inspected noise has changed; review again")
            excluded.append({"id": identifier, "reason": "manually_inspected_gibberish_not_a_question",
                             "source_locator": source["source_locator"]})
            stats["inspected_noise_excluded"] += 1
            continue
        if identifier in seen:
            raise ValueError(f"Repeated source ID needs inspection: {identifier}")
        seen.add(identifier)
        # Source documents/retrieved pages are not supplied user context.
        row = dict(zip(FIELDS, (identifier, prompt, "", "", "")))
        flags = list(source["source_metadata"].get("reference_url_flags", []))
        if "\ufffd" in prompt:
            flags.append("replacement_character")
        if any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in prompt):
            flags.append("control_character")
        if len(prompt.split()) < 2:
            flags.append("short_question")
        source.update({"id": identifier, "source_dataset": dataset,
                       "review_status": "pending_route_review", "adapted": False,
                       "cleaning_flags": flags})
        source["input_group_id"] = key([" ".join(prompt.casefold().split()), ""])
        rows.append(row)
        metadata.append(source)
        splits[source["source_split"]] += 1
        groups[source["source_group_id"]] += 1
        input_key = " ".join(prompt.casefold().split())
        inputs[input_key] += 1
        group_inputs[(source["source_group_id"], input_key)] += 1
        for field in ("domain", "question_type", "static_or_dynamic", "answer_type", "answer_from", "gold_match_count"):
            if field in source["source_metadata"]:
                values[field][str(source["source_metadata"][field])] += 1
        stats["records_with_reference_answers"] += bool(source["reference_answers"])
        stats["records_with_cleaning_flags"] += bool(flags)
    answer_variants = defaultdict(set)
    for row, meta in zip(rows, metadata, strict=True):
        group = (meta["source_group_id"], " ".join(row["prompt"].casefold().split()))
        answer_variants[group].add(key(meta["reference_answers"]))
    for row, meta in zip(rows, metadata, strict=True):
        normalized_input = " ".join(row["prompt"].casefold().split())
        if group_inputs[(meta["source_group_id"], normalized_input)] > 1:
            meta["cleaning_flags"].append("repeated_question_within_source_group")
            if len(answer_variants[(meta["source_group_id"], normalized_input)]) > 1:
                meta["cleaning_flags"].append("different_reference_annotations_for_repeated_question")
    stats["records_with_cleaning_flags"] = sum(bool(m["cleaning_flags"]) for m in metadata)
    assert stats["input_records"] == len(rows) + len(excluded)
    stats.update({"output_records": len(rows),
                  "empty_questions_excluded": sum(e["reason"] == "empty_question" for e in excluded),
                  "source_groups": len(groups), "repeated_prompt_groups_retained": sum(n > 1 for n in inputs.values()),
                  "same_source_repeated_prompt_groups_retained": sum(n > 1 for n in group_inputs.values()),
                  "repeated_groups_with_different_reference_annotations": sum(len(v) > 1 for v in answer_variants.values())})
    summary = {**dict(stats), "original_splits": dict(splits), "source_values": {k: dict(v) for k, v in values.items()},
               "source_schema": inspect_schema(dataset, raw), "exclusions": excluded}
    return rows, metadata, summary


def validate_manifest(project):
    manifest = read_json(project / "data/raw/additional_sources.json")
    paths = {dataset: [] for dataset in DATASETS}
    for relative, info in manifest.items():
        path = project / relative
        if not path.resolve().is_relative_to((project / "data/raw").resolve()):
            raise ValueError("Invalid raw path")
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Raw checksum differs: {relative}")
        paths[info["dataset"]].append(relative)
    if {k: len(v) for k, v in paths.items()} != {"qasper": 2, "tatqa": 4, "crag": 1, "frames": 1}:
        raise ValueError("Download all eight source files first")
    return manifest


def run(project=PROJECT, inspect_only=False):
    manifest = validate_manifest(project)
    output = project / "data/prepared"
    audit_path = output / "additional_sources_audit.json"
    expected = [output / f"{d}.{suffix}" for d in DATASETS for suffix in ("annotation.csv", "metadata.jsonl")]
    if not inspect_only and any(p.exists() for p in [*expected, audit_path]):
        if not all(p.exists() for p in [*expected, audit_path]):
            raise FileExistsError("Partial prepared output exists; inspect before continuing")
        audit = read_json(audit_path)
        if audit["raw_sha256"] != {p: m["sha256"] for p, m in manifest.items()}:
            raise ValueError("Raw inputs differ from the prepared audit")
        for relative, checksum in audit["output_sha256"].items():
            if file_hash(project / relative) != checksum:
                raise ValueError(f"Prepared file changed; preserving possible annotations: {relative}")
        print("Kept existing separate prepared sources; checksums match.")
        return audit
    audit = {"scope": "cleaning and column alignment only; no adaptation, route labelling, integration or splitting",
             "shared_columns": FIELDS, "normalization": "NFC Unicode and LF line endings; preserve meaningful spacing",
             "raw_sha256": {p: m["sha256"] for p, m in manifest.items()}, "datasets": {}, "output_sha256": {}}
    pending = {}
    for dataset in DATASETS:
        print("Inspecting:", dataset, flush=True)
        rows, metadata, summary = prepare(dataset, project / "data/raw")
        audit["datasets"][dataset] = summary
        print(dataset, json.dumps({k: v for k, v in summary.items() if k not in {"source_schema", "exclusions"}}), flush=True)
        if inspect_only:
            print("Columns:", summary["source_schema"])
            print("Sample prompts:", [r["prompt"][:200] for r in rows[:2]])
            continue
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        assert list(csv.DictReader(io.StringIO(stream.getvalue(), newline=""))) == rows
        assert [r["id"] for r in rows] == [m["id"] for m in metadata]
        pending[output / f"{dataset}.annotation.csv"] = stream.getvalue()
        pending[output / f"{dataset}.metadata.jsonl"] = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in metadata)
    if inspect_only:
        return audit
    output.mkdir(parents=True, exist_ok=True)
    for path, content in pending.items():
        payload = content.encode("utf-8")
        audit["output_sha256"][path.relative_to(project).as_posix()] = hashlib.sha256(payload).hexdigest()
    # Validate all sources before creating any outputs; never overwrite annotation files.
    for path, content in pending.items():
        with path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(content)
    with audit_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print("Saved four separate candidate tables and metadata; no merge or route labels.")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="inspect without creating prepared outputs")
    run(inspect_only=parser.parse_args().inspect)
