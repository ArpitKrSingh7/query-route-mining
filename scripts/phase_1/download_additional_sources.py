"""Download versioned QASPER, TAT-QA, CRAG and FRAMES data; keep existing files."""
import hashlib
import json
from pathlib import Path
import urllib.request

PROJECT = Path(__file__).resolve().parents[2]
TATQA_REV = "870accc41953dcde885aabeb963d94aabdc0fbc3"
CRAG_REV = "ad1518887dd4d9ebcd7de95388c7a62751e7705c"
FRAMES_REV = "58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef"
SOURCES = {
    "qasper": {
        "homepage": "https://allenai.org/data/qasper",
        "license": "CC-BY-4.0", "version": "0.3",
        "files": {
            "qasper-train-dev-v0.3.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            "qasper-test-and-evaluator-v0.3.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        },
    },
    "tatqa": {
        "homepage": "https://github.com/NExTplusplus/TAT-QA",
        "license": "CC-BY-4.0", "version": TATQA_REV,
        "files": {f"tatqa_dataset_{split}.json":
                  f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA_REV}/dataset_raw/tatqa_dataset_{split}.json"
                  for split in ("train", "dev", "test", "test_gold")},
    },
    "crag": {
        "homepage": "https://github.com/facebookresearch/CRAG",
        "license": "CC-BY-NC-4.0", "version": CRAG_REV,
        "files": {"crag_task_1_and_2_dev_v4.jsonl.bz2":
                  f"https://media.githubusercontent.com/media/facebookresearch/CRAG/{CRAG_REV}/data/crag_task_1_and_2_dev_v4.jsonl.bz2"},
    },
    "frames": {
        "homepage": "https://huggingface.co/datasets/google/frames-benchmark",
        "license": "Apache-2.0", "version": FRAMES_REV,
        "files": {"test.tsv": f"https://huggingface.co/datasets/google/frames-benchmark/resolve/{FRAMES_REV}/test.tsv?download=true"},
    },
}


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(project=PROJECT):
    raw = project / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "additional_sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for dataset, spec in SOURCES.items():
        folder = raw / dataset
        folder.mkdir(exist_ok=True)
        for filename, url in spec["files"].items():
            target = folder / filename
            key = target.relative_to(project).as_posix()
            if target.exists():
                if key not in manifest or sha256_file(target) != manifest[key]["sha256"]:
                    raise ValueError(f"Existing download lacks a matching checksum: {key}")
                if manifest[key]["url"] != url:
                    raise ValueError(f"Download version differs: {key}")
                print("Kept:", key, flush=True)
                continue
            partial = target.with_name(filename + ".part")
            # Preserve an interrupted transfer for inspection, rather than silently replace it.
            if partial.exists():
                raise FileExistsError(f"Interrupted download exists; inspect before retrying: {partial}")
            request = urllib.request.Request(url, headers={"User-Agent": "query-route-mining/data-preparation"})
            checksum = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("xb") as handle:
                expected_size = response.headers.get("Content-Length")
                print("Downloading:", dataset, filename, "bytes:", expected_size or "unknown", flush=True)
                while chunk := response.read(4 * 1024 * 1024):
                    handle.write(chunk)
                    checksum.update(chunk)
                    size += len(chunk)
                    if size % (64 * 1024 * 1024) == 0:
                        print(dataset, size // (1024 * 1024), "MiB received", flush=True)
                if expected_size is not None and size != int(expected_size):
                    raise ValueError(f"Incomplete transfer: {key}")
            if size == 0:
                raise ValueError(f"Empty download: {key}")
            partial.rename(target)
            manifest[key] = {"dataset": dataset, "url": url, "version": spec["version"],
                             "license": spec["license"], "homepage": spec["homepage"],
                             "bytes": size, "sha256": checksum.hexdigest()}
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            temporary.replace(manifest_path)
            print("Saved:", key, size, "bytes", flush=True)
    return manifest


if __name__ == "__main__":
    download()
