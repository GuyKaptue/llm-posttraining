"""Dump the first rendered PNG of a notebook to a file so it can be inspected."""
import base64
import json
import sys
from pathlib import Path

nb = Path(sys.argv[1])
out = Path(sys.argv[2])
cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
for c in cells:
    for o in c.get("outputs", []):
        png = o.get("data", {}).get("image/png")
        if png:
            out.write_bytes(base64.b64decode("".join(png)))
            print("wrote", out)
            raise SystemExit(0)
print("no figure found")
raise SystemExit(1)
