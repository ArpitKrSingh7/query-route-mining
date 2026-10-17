"""Install the user-approved pinned SPMF tool inside the active project .venv."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile
import runpy

PROJECT = Path(__file__).resolve().parents[2]


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_checked(command, project, timeout=15):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    log = project / "docs/command-logs/step-2-java.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "command": result.args,
                                 "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}) + "\n")
    result.check_returncode()
    return result


def setup(java, project=PROJECT):
    project = Path(project).resolve()
    if Path(sys.prefix).resolve() != (project / ".venv").resolve():
        raise RuntimeError("Use this project's .venv Python")
    config = json.loads((project / "scripts/phase_5/spmf_config.json").read_text(encoding="utf-8"))
    folder = project / ".venv/tools/spmf"
    folder.mkdir(parents=True, exist_ok=True)
    jar = folder / config["spmf_jar_name"]
    if not jar.exists():
        request = urllib.request.Request(config["spmf_url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read(config["spmf_bytes"] + 1)
        if len(data) != config["spmf_bytes"] or hashlib.sha256(data).hexdigest() != config["spmf_sha256"]:
            raise ValueError("SPMF download does not match the pinned release; nothing installed")
        with jar.open("xb") as handle:
            handle.write(data)
    if checksum(jar) != config["spmf_sha256"]:
        raise ValueError("Existing SPMF jar differs; preserve and inspect it")
    with zipfile.ZipFile(jar) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid SPMF jar")
    java = Path(java).resolve(strict=True)
    java_result = run_checked([str(java), "-version"], project)
    version_result = run_checked([str(java), "-Djava.awt.headless=true", "-jar", str(jar), "version"], project)
    if f"SPMF version {config['spmf_version']} --" not in version_result.stdout:
        raise ValueError("Unexpected SPMF version: " + version_result.stdout)
    source = project / "scripts/phase_5/MiningRunner.java"
    runner = folder / config["runner_directory"]
    runner.mkdir(exist_ok=True)
    class_file = runner / "MiningRunner.class"
    path = folder / config["runtime_manifest"]
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    runner_reference = old or json.loads((folder / "runtime.json").read_text(encoding="utf-8")) if (old or (folder / "runtime.json").exists()) else {}
    if class_file.exists():
        if runner_reference.get("runner_source_sha256") != checksum(source) or runner_reference.get("runner_class_sha256") != checksum(class_file):
            raise ValueError("Existing mining launcher changed; preserve and inspect it")
    else:
        javac = java.with_name("javac.exe" if sys.platform == "win32" else "javac")
        run_checked([str(javac), "-cp", str(jar), "-d", str(runner), str(source)], project, timeout=30)
    patch_api = runpy.run_path(str(project / "scripts/phase_5/patch_fpgrowth.py"))
    patch = patch_api["prepare"](folder, config, java, project, run_checked)
    eclat_api = runpy.run_path(str(project / "scripts/phase_5/patch_eclat.py"))
    eclat_patch = eclat_api["prepare"](folder, config, java, project, run_checked)
    runtime = {"java": str(java), "java_sha256": checksum(java),
               "java_version": (java_result.stdout + java_result.stderr).strip(),
               "spmf_version": config["spmf_version"], "spmf_sha256": checksum(jar),
               "spmf_bytes": jar.stat().st_size, "source_url": config["spmf_url"],
               "version_check_command": version_result.args,
               "runner": str(runner), "runner_class_sha256": checksum(class_file),
               "runner_source_sha256": checksum(source), "fpgrowth_patch": patch, "eclat_patch": eclat_patch}
    if any(runtime.get(key) != value for key, value in old.items()):
        raise FileExistsError("Existing runtime manifest differs; inspect before replacing")
    if old != runtime:
        path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified SPMF {config['spmf_version']}: {jar.stat().st_size:,} bytes, inside .venv.")
    return runtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", required=True, help="Existing Java executable; no Java installation is performed")
    args = parser.parse_args()
    setup(args.java)
