"""Lists the libraries inside the Android app with their licences.

python3 rust/app/licences.py > THIRD-PARTY-LICENSES.txt
"""

import json
import re
import subprocess
from pathlib import Path

RUST = Path(__file__).resolve().parent.parent
TARGET = "aarch64-linux-android"
NAMES = re.compile(r"(?i)(licen[cs]e|copying|notice|ofl|ufl|unlicense)")


def cargo(*args: str) -> str:
    return subprocess.check_output(["cargo", *args, "--locked"], cwd=RUST, text=True)


tree = cargo("tree", "-p", "tinywake-app", "--target", TARGET, "-e", "normal", "--prefix", "none", "--format", "{p}")
inside = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
packages = json.loads(cargo("metadata", "--format-version=1", "--filter-platform", TARGET))["packages"]
texts: dict[str, list[str]] = {}
print("Libraries inside the Android app, with their licences.\n")
for p in sorted(packages, key=lambda p: p["name"]):
    if (p["name"], "v" + p["version"]) not in inside or not p["source"]:
        continue
    print(f"{p['name']} {p['version']}: {p['license']}  {p['repository'] or ''}")
    folder = Path(p["manifest_path"]).parent
    for f in sorted(folder.rglob("*")):
        if f.is_file() and NAMES.match(f.name) and f.suffix.lower() not in (".rs", ".toml"):
            texts.setdefault(f.read_text(errors="replace").strip(), []).append(f"{p['name']} ({f.relative_to(folder)})")
for text, where in texts.items():
    print("\n" + "=" * 80, ", ".join(where), "-" * 80, text, sep="\n")
