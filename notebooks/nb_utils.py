"""nb_utils.py — contract cell builders + small viz helpers."""
from __future__ import annotations
import textwrap

_IDS = {"n": 100000}
def reset_ids(start: int = 100000) -> None: _IDS["n"] = start
def _nid() -> str: n = _IDS["n"]; _IDS["n"] += 1; return f"cell-{n}"

def _md(source: str) -> dict:
    return {"cell_type": "markdown", "id": _nid(), "metadata": {}, "source": source.rstrip() + "\n"}
def _code(source: str) -> dict:
    return {"cell_type": "code", "id": _nid(), "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.rstrip() + "\n"}

def title(name: str, subtitle: str) -> dict: return _md(f"# {name}\n\n*{subtitle}*")
def section(n: str, name: str) -> dict: return _md(f"## {n}. {name}")
def prose(t: str) -> dict: return _md(textwrap.dedent(t).strip())
def math_block(tex: str, note: str = "") -> dict:
    b = f"$$\n{tex.strip()}\n$$"
    if note: b += f"\n\n{note.strip()}"
    return _md(b)

def toc(entries) -> dict:
    lines = ["## Contents", ""]
    for num, name in entries:
        slug = f"{num}-{name.lower().replace(' ', '-').replace('.', '').replace(',', '')}"
        lines.append(f"- [{num}. {name}](#{slug})")
    return _md("\n".join(lines))

def cell_title(n: str, name: str, description: str) -> dict:
    return _md(f"#### {n} {name}\n\n{textwrap.dedent(description).strip()}")

def result_note(text: str) -> dict:
    lines = ["> **Result note**"] + ["> " + ln for ln in textwrap.dedent(text).strip().splitlines()]
    return _md("\n".join(lines))

# Alias used by newer builders
insight = result_note

def conclusion(results: str, insight: str, impact: str, recommendation: str,
               next_notebook: str = "", visuals: str = "") -> dict:
    b = "## Conclusion\n\n"
    b += "### Results\n" + textwrap.dedent(results).strip() + "\n\n"
    b += "### Insight\n" + textwrap.dedent(insight).strip() + "\n\n"
    b += "### Impact\n" + textwrap.dedent(impact).strip() + "\n\n"
    b += "### Business recommendation\n" + textwrap.dedent(recommendation).strip()
    if visuals:
        b += "\n\n### Visualisations\n" + textwrap.dedent(visuals).strip()
    if next_notebook:
        b += "\n\n### Next notebook\n" + textwrap.dedent(next_notebook).strip()
    return _md(b)

_HEADERS = {
    "ALWAYS":    "# RUN CLASS: ALWAYS — runs without GPU/model downloads\n",
    "ARTIFACT":  "# RUN CLASS: ARTIFACT — reads saved outputs; prints produce-command if absent\n",
    "GPU":       "# RUN CLASS: GPU — needs RUN_HEAVY=1 and CUDA; reads saved report otherwise\n",
    "DOCUMENTED":"# RUN CLASS: DOCUMENTED — design only; NOT EXECUTED (see notebook header)\n",
}
def code(source: str, run_class: str = "ALWAYS") -> dict:
    if run_class not in _HEADERS: raise ValueError(f"unknown run_class {run_class!r}")
    return _code(_HEADERS[run_class] + textwrap.dedent(source).strip("\n"))
