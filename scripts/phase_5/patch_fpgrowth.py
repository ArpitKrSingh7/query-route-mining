"""Apply the documented bounded-single-path correction to pinned SPMF source.

SPMF 2.67a's FP-Growth uses 32-bit shifts to enumerate a single path's subsets.
It misses patterns for paths of 31+ items and enumerates subsets beyond the
requested length cap. This replacement enumerates only permitted combinations,
retaining the upstream path-counter support calculation and saveItemset method.
The official jar is preserved; a separately compiled class precedes it on classpath.
"""
import base64
import hashlib
from pathlib import Path
import urllib.request
import json


REPLACEMENT = """private void saveAllCombinationsOfPrefixPath(FPNode[] nodes, int count,
            int[] prefix, int prefixLength) throws IOException {
        saveBoundedPrefixPathCombinations(nodes, count, prefix, prefixLength, 0);
    }

    // Local correction: enumerate only subsets allowed by maxPatternLength.
    private void saveBoundedPrefixPathCombinations(FPNode[] nodes, int count,
            int[] prefix, int prefixLength, int start) throws IOException {
        if (prefixLength >= maxPatternLength) {
            return;
        }
        for (int i = start; i < count; i++) {
            prefix[prefixLength] = nodes[i].itemID;
            // Counters cannot increase down a single path. The deepest selected
            // node gives the support, as in the original implementation.
            saveItemset(prefix, prefixLength + 1, nodes[i].counter);
            saveBoundedPrefixPathCombinations(nodes, count, prefix, prefixLength + 1, i + 1);
        }
    }"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded_source(source):
    start = source.index("private void saveAllCombinationsOfPrefixPath(")
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[:start] + REPLACEMENT + source[index + 1:]
    raise ValueError("Could not isolate the upstream single-path method")


def prepare(folder, config, java, project, run_checked):
    spec = config["fpgrowth_patch"]
    upstream = folder / "upstream/AlgoFPGrowth.java"
    upstream.parent.mkdir(exist_ok=True)
    if not upstream.exists():
        request = urllib.request.Request(spec["source_url"], headers={"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read(200000))
        data = base64.b64decode(payload["content"])
        if sha(data) != spec["source_sha256"]:
            raise ValueError("Upstream FP-Growth source changed; nothing patched")
        upstream.write_bytes(data)
    data = upstream.read_bytes()
    if sha(data) != spec["source_sha256"]:
        raise ValueError("Pinned FP-Growth source checksum mismatch")
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != spec["git_blob"]:
        raise ValueError("Pinned FP-Growth Git blob mismatch")
    tag = config["patch_build"]
    source = folder / f"patched-source-{tag}/ca/pfv/spmf/algorithms/frequentpatterns/fpgrowth/AlgoFPGrowth.java"
    patched = bounded_source(data.decode("utf-8")).encode("utf-8")
    source.parent.mkdir(parents=True, exist_ok=True)
    if source.exists() and source.read_bytes() != patched:
        raise FileExistsError("Existing patched source differs; preserve and inspect it")
    if not source.exists():
        source.write_bytes(patched)
    classes = folder / f"patched-{tag}"
    classes.mkdir(exist_ok=True)
    class_file = classes / "ca/pfv/spmf/algorithms/frequentpatterns/fpgrowth/AlgoFPGrowth.class"
    manifest = folder / f"patch-fpgrowth-{tag}.json"
    expected = {"name": spec["name"], "source_git_blob": blob, "upstream_sha256": sha(data),
                "patched_source_sha256": sha(patched), "patch_script_sha256": sha(Path(__file__).read_bytes()),
                "classpath_dir": str(classes)}
    if class_file.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if any(old.get(key) != value for key, value in expected.items()) or old["patched_class_sha256"] != sha(class_file.read_bytes()):
            raise ValueError("Existing patch build differs; preserve and inspect it")
    else:
        javac = java.with_name("javac.exe" if java.suffix == ".exe" else "javac")
        run_checked([str(javac), "-cp", str(folder / config["spmf_jar_name"]), "-d", str(classes), str(source)], project, timeout=30)
    result = {**expected, "patched_class_sha256": sha(class_file.read_bytes())}
    if not manifest.exists():
        manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
