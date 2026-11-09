"""Read compact status and tail logs; no mutation and no credential output."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("kernel")
parser.add_argument("--output", type=Path, default=Path("runs/kaggle/latest_logs.json"))
parser.add_argument("--tail", type=int, default=5000)
args = parser.parse_args()
base = [sys.executable, str(Path(__file__).with_name("kaggle_cli.py")), "kernels"]
subprocess.run([*base, "status", args.kernel], check=True)
result = subprocess.run([*base, "logs", args.kernel], check=True, capture_output=True,
                        text=True, encoding="utf-8")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(result.stdout, encoding="utf-8")
try:
    entries = json.loads(result.stdout)
    print("".join(entry.get("data", "") for entry in entries)[-args.tail:])
except (ValueError, TypeError):
    print(result.stdout[-args.tail:])
