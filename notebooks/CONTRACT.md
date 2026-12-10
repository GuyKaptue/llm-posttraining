# Notebook contract

Every notebook in `notebooks/` must satisfy this contract. `scripts/check_notebooks.py` enforces it in CI.

## Structure (in order)

1. **Title** (H1) — first cell.
2. **Executive summary / objective** (markdown).
3. **Contents** (`## Contents`) — links/entries for main sections.
4. **Prerequisites** section.
5. **Setup** section with `RUN_HEAVY`/`CUDA` context where relevant.
6. **Content sections** (`## N. ...`) with a markdown cell title/description immediately before every code cell.
7. **Conclusion** (`## Conclusion`) with next steps.

## Cell rules

- Every code cell has a `# RUN CLASS:` header (`ALWAYS|ARTIFACT|GPU|DOCUMENTED`).
- Every code cell is preceded by a markdown cell.
- No fabricated metrics/outputs. `GPU`/`ARTIFACT` cells print produce-command or load saved artifact when absent.
- `ALWAYS` cells must run without GPU/model downloads.
- `DOCUMENTED` cells are design-only and must not claim execution.

## Naming

- Sections numbered `1.`, `2.`, ...
- Files named `NN_topic.ipynb`.
