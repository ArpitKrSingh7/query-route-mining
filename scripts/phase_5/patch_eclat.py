"""Bound SPMF Eclat's equal-tidset subset enumeration by maximum pattern length."""
import base64
import hashlib
import json
from pathlib import Path
import urllib.request

REPLACEMENT = """private void saveAllCombinationsEclat(int[] prefix, int prefixLength,
            List<Integer> suffixItems, Set<Integer> tidset) throws IOException {
        saveBoundedEqualTidsetCombinations(prefix, prefixLength, suffixItems, tidset, 0);
    }

    // Local correction: avoid power-set enumeration and long-mask overflow.
    private void saveBoundedEqualTidsetCombinations(int[] prefix, int prefixLength,
            List<Integer> suffixItems, Set<Integer> tidset, int start) throws IOException {
        if (prefixLength >= maxItemsetSize) {
            return;
        }
        for (int i = start; i < suffixItems.size(); i++) {
            int item = suffixItems.get(i);
            prefix[prefixLength] = item;
            save(prefix, prefixLength, item, tidset, tidset.size());
            saveBoundedEqualTidsetCombinations(prefix, prefixLength + 1, suffixItems, tidset, i + 1);
        }
    }"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(folder, config, java, project, run_checked):
    spec = config["eclat_patch"]
    upstream = folder / "upstream/AlgoEclat.java"
    upstream.parent.mkdir(exist_ok=True)
    if not upstream.exists():
        request = urllib.request.Request(spec["source_url"], headers={"User-Agent": "Mozilla/5.0", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read(200000))
        data = base64.b64decode(payload["content"])
        if sha(data) != spec["source_sha256"]:
            raise ValueError("Upstream Eclat source changed; nothing patched")
        upstream.write_bytes(data)
    data = upstream.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if sha(data) != spec["source_sha256"] or blob != spec["git_blob"]:
        raise ValueError("Pinned Eclat source mismatch")
    text = data.decode("utf-8")
    start = text.index("private void saveAllCombinationsEclat(")
    opening = text.index("{", start)
    depth = 0
    for index in range(opening, len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            patched = (text[:start] + REPLACEMENT + text[index + 1:]).encode("utf-8")
            break
    else:
        raise ValueError("Could not isolate upstream Eclat subset method")
    tag = config["patch_build"]
    source = folder / f"patched-source-{tag}/ca/pfv/spmf/algorithms/frequentpatterns/eclat/AlgoEclat.java"
    source.parent.mkdir(parents=True, exist_ok=True)
    if source.exists() and source.read_bytes() != patched:
        raise FileExistsError("Existing Eclat correction differs")
    if not source.exists():
        source.write_bytes(patched)
    classes = folder / f"patched-{tag}"
    classes.mkdir(exist_ok=True)
    class_file = classes / "ca/pfv/spmf/algorithms/frequentpatterns/eclat/AlgoEclat.class"
    manifest = folder / f"patch-eclat-{tag}.json"
    expected = {"name": spec["name"], "source_git_blob": blob, "upstream_sha256": sha(data),
                "patched_source_sha256": sha(patched), "patch_script_sha256": sha(Path(__file__).read_bytes()),
                "classpath_dir": str(classes)}
    if class_file.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if any(old.get(key) != value for key, value in expected.items()) or old["patched_class_sha256"] != sha(class_file.read_bytes()):
            raise ValueError("Existing Eclat correction build differs")
    else:
        javac = java.with_name("javac.exe" if java.suffix == ".exe" else "javac")
        run_checked([str(javac), "-cp", str(folder / config["spmf_jar_name"]), "-d", str(classes), str(source)], project, timeout=30)
    result = {**expected, "patched_class_sha256": sha(class_file.read_bytes())}
    if not manifest.exists():
        manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
