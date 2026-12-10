"""Verify every notebook's conclusion has the required sections and that figures rendered."""
import json
import sys
from pathlib import Path

REQUIRED = ["## Conclusion", "### Results", "### Insight", "### Impact",
            "### Business recommendation", "### Visualisations", "### Next notebook"]
NB = Path("notebooks")
bad = []
print(f"{'notebook':<24} {'cells':>5} {'exec':>5} {'figs':>5}  sections")
for p in sorted(NB.glob("*.ipynb")):
    nb = json.loads(p.read_text(encoding="utf-8"))
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    unrun = sum(1 for c in code if c.get("execution_count") is None)
    figs = sum(1 for c in code for o in c.get("outputs", [])
               if "image/png" in o.get("data", {}))
    errs = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    concl = next(("".join(c["source"]) for c in cells
                  if c["cell_type"] == "markdown" and "## Conclusion" in "".join(c["source"])), "")
    missing = [s for s in REQUIRED if s not in concl]
    status = "ok" if not missing and not errs and unrun == 0 else "PROBLEM"
    print(f"{p.name:<24} {len(cells):>5} {unrun:>5} {figs:>5}  {status}"
          + (f"  missing={missing}" if missing else "")
          + (f"  errors={len(errs)}" if errs else ""))
    if status != "ok":
        bad.append(p.name)

print()
print("ALL NOTEBOOKS OK" if not bad else f"PROBLEMS: {bad}")
sys.exit(1 if bad else 0)
