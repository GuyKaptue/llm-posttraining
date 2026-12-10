"""Execute one notebook in place (saving outputs) and report a per-cell digest.

Usage: python scripts/run_notebook.py notebooks/01_data.ipynb [--timeout 600]

Writes the executed notebook back to disk so outputs are persisted, and prints a
compact per-cell summary: first lines of stdout, stderr, tracebacks, and any
produced figures. Exit code is non-zero if any cell raised.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def text_of(outputs: list) -> str:
    parts: list[str] = []
    for o in outputs:
        t = o.get("output_type")
        if t == "stream":
            parts.append("".join(o.get("text", [])))
        elif t in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
            if "image/png" in data:
                parts.append(f"[image/png {len(''.join(data['image/png']))}b64 chars]")
        elif t == "error":
            parts.append(f"[{o.get('ename')}] {o.get('evalue')}")
    return "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("nb")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-lines", type=int, default=40)
    args = ap.parse_args()

    path = Path(args.nb)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(Path.cwd())}},
    )
    failed: list[str] = []
    try:
        client.execute()
    except CellExecutionError as exc:  # pragma: no cover
        failed.append(str(exc)[:2000])

    nbformat.write(nb, path)

    for i, cell in enumerate(nb.cells, 1):
        if cell.get("cell_type") != "code":
            continue
        out = text_of(cell.get("outputs", []))
        err = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
        if err:
            failed.append(f"cell {i}: {err[0].get('ename')}: {err[0].get('evalue')}")
        src = "".join(cell.get("source", [])).strip().splitlines()
        head = src[1] if len(src) > 1 else (src[0] if src else "")
        print(f"\n=== cell {i} | {head[:90]}")
        lines = out.rstrip().splitlines()
        if len(lines) > args.max_lines:
            print("\n".join(lines[: args.max_lines]))
            print(f"... [{len(lines) - args.max_lines} more lines]")
        elif lines:
            print("\n".join(lines))
        else:
            print("(no output)")

    print("\n" + "=" * 70)
    if failed:
        print(f"FAILED: {path.name} — {len(failed)} error(s)")
        for f in failed:
            print(" -", f)
        return 1
    print(f"OK: {path.name} executed with no errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
