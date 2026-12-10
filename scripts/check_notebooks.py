"""Fail if any notebook breaks the contract in notebooks/CONTRACT.md."""
import json
import re
import sys
from pathlib import Path

NB_DIR = Path(__file__).parent.parent / "notebooks"
RUN_CLASS_RE = re.compile(r"^# RUN CLASS: (ALWAYS|ARTIFACT|GPU|DOCUMENTED)", re.M)

failures: list[str] = []
for nb_path in sorted(NB_DIR.glob("0*.ipynb")) + sorted(NB_DIR.glob("1*.ipynb")):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    md = [c for c in cells if c.get("cell_type") == "markdown"]
    code = [c for c in cells if c.get("cell_type") == "code"]
    srcs = ["".join(c.get("source", [])) for c in md]

    if not md or not "".join(md[0].get("source", [])).startswith("# "):
        failures.append(f"{nb_path.name}: first cell is not an H1 title")
    if not any("## Contents" in s for s in srcs):
        failures.append(f"{nb_path.name}: missing '## Contents' section")
    if not any("## Conclusion" in s for s in srcs):
        failures.append(f"{nb_path.name}: missing '## Conclusion'")
    for c in code:
        s = "".join(c.get("source", []))
        if not RUN_CLASS_RE.search(s):
            failures.append(f"{nb_path.name}: code cell missing RUN CLASS header")
            break
    for i, c in enumerate(cells):
        if c.get("cell_type") == "code" and i > 0 and cells[i - 1].get("cell_type") != "markdown":
            failures.append(f"{nb_path.name}: code cell at index {i} is not preceded by markdown")
            break

if failures:
    print("contract violations:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("all notebooks satisfy the contract")
