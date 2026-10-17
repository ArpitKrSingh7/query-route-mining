"""Run a project PowerShell command and append its exact text and output locally."""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base64", required=True, help="UTF-8 command, base64 encoded to preserve quoting")
    parser.add_argument("--log-name", default="step-2", choices=["step-2", "step-3", "step-4", "step-5"])
    args = parser.parse_args()
    command = base64.b64decode(args.base64, validate=True).decode("utf-8")
    folder = PROJECT / "docs/command-logs"
    folder.mkdir(parents=True, exist_ok=True)
    record = {"started_utc": datetime.now(timezone.utc).isoformat(), "cwd": str(PROJECT),
              "command": command, "status": "started"}
    log = folder / (args.log_name + ".jsonl")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    prefix = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); $OutputEncoding = [Console]::OutputEncoding; "
    process = subprocess.Popen(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", prefix + command],
                               cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    output = []
    for line in process.stdout:
        output.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    process.stdout.close()
    process.wait()
    stdout = "".join(output)
    finished = {**record, "finished_utc": datetime.now(timezone.utc).isoformat(), "status": "finished",
                "exit_code": process.returncode, "stdout": stdout, "stderr": ""}
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(finished, ensure_ascii=False) + "\n")
    with (folder / (args.log_name + ".md")).open("a", encoding="utf-8") as handle:
        handle.write("\n## " + record["started_utc"] + "\n\n```powershell\n" + command + "\n```\n\n")
        handle.write("Exit code: " + str(process.returncode) + "\n\n```text\n" + stdout + "\n```\n")
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
