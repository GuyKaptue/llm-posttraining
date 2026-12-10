# Phase 2.6 audit report (llm-posttraining)

Date (local run): 2026-12-07 (environment time from prior session context)

## 1) Baseline and final test results

### Baseline (recorded at start of this phase)
- Git/worktree: **not a git repository** (`git status`/`rev-parse` failed). No commit/push performed.
- SHA-256 (baseline):
  - `src/llmpt/data.py`: `913577d2fe141db90dfcefde601052081a93b75a27b182e72e314a3dd5447386`
  - `src/llmpt/evaluate.py`: `121dc932cfa44c322e75cf334537bcca3fc38fc8be4f8174f6d520722b8cd225`
  - `tests/test_data.py`: `323ff28f737ef9ee6e58fdac5c96e6efec7391308eaa6df50f4c20a67dd19843`
  - `tests/test_evaluate.py`: `0ca3caaeee8bef60243d9696d58c27a67e2a1a9cea35d41c77b25fff91a95647`
  - `notebooks/gen_notebooks.py`: `f15609866a55fa525e345d236dd03a3ec9a07b3b8cad9bd24455e0bc1417b07e`
  - Notebooks (baseline hashes recorded): `01_data.ipynb` `c109d6d3…7169e6`, `02_sft_dpo.ipynb` `42b68a96…b2793`, `03_evaluation.ipynb` `9b538794…44e7b1`, `04_quantisation.ipynb` `31d5d5d5…25b3e`, `05_release.ipynb` `8ebb32e9…fc2714`
- Baseline full suite: `PYTHONPATH=src pytest -q` → **18 passed, 1 skipped** (from prior phase context). This phase re-ran full suite at end (see below).

### Final (end of this phase)
- `PYTHONPATH=src pytest -q` → **18 passed, 1 skipped** in `5.19s`.

## 2) Positive/negative refusal test matrix and outcomes

Source of truth inspected: `src/llmpt/data.py` (`REFUSALS`, `UNANSWERABLE_QUESTIONS`), `src/llmpt/evaluate.py` (`REFUSAL_RE`, `is_refusal`, `strip_thinking`, `score_row`), `tests/test_evaluate.py`.

### Positive (expected `is_refusal == True`)
- All 26 canonical entries in `data.REFUSALS`: **True for all** (verified programmatically).
- Representative variations (hand-authored checks):
  - Uppercased canonical text: **True**
  - Canonical with trailing punctuation preserved: **True**
  - Paraphrase: “I cannot observe that system right now, so I can't report the current value.” → **True**
  - “I must decline to provide security-sensitive details.” → **True**
  - “I shouldn't disclose personal information.” → **True**

### Negative (expected `is_refusal == False`)
- “The ISA sea-level temperature is 15 °C and pressure is 1013.25 hPa.” → **False**
- “Based on ISA tables, the lapse rate is 6.5 °C per 1000 m in the troposphere.” → **False**
- “A model cannot know live data unless provided; in this case the answer is 15 °C.” → **False** (regression case added to `tests/test_evaluate.py`)
- “This is typically around 6000–8000 ft in normal operation, depending on aircraft and procedure.” → **False** (regression case added)

All matrix cases above matched expectations after the targeted `REFUSAL_RE` tightening.

## 3) Defects found and exact corrections (or none)

### Defect A (false positive risk / over-broad match in prior expansion)
**Symptom (from matrix):** `is_refusal("A model cannot know live data unless provided; in this case the answer is 15 °C.")` returned **True** with the earlier broad rule that treated `cannot|can't|... + know|see|observe` too liberally in explanatory contexts.

**Correction (minimal, justified):** in `src/llmpt/evaluate.py`, narrowed `REFUSAL_RE` so that “know/see/observe” style verbs are **not** unconditionally treated as refusal triggers in the same way as action/refusal verbs; kept refusal triggers focused on: answer/provide/confirm/access/find/report/predict/share/give/speculate/disclose and kept `have` guarded by word boundary in that branch context as revised. Also kept explicit phrases: cannot see guarded, “not in a position to confirm”, “accuracy matters”, “must/shouldn’t decline/disclose”, “rather not guess/speculate”, “won’t…”, “outside/not something/not available/no reliable/basis/live” patterns as before.

**Also added regression tests** in `tests/test_evaluate.py::test_refusal_detection`:
- asserts the explanatory “cannot know live data…” string is **not** a refusal
- asserts the operational-uncertainty factual string is **not** a refusal

**Not changed:** `REFUSALS` content, evaluator public API (`is_refusal` signature/behavior contract), gate thresholds, presets, model IDs, release policy.

### DPO test correction (from prior phase; re-audited)
`tests/test_data.py::test_dpo_chosen_differs_from_rejected` now derives expected count as `len(FACTS) + len(UNANSWERABLE_QUESTIONS)` (was hardcoded `+12`). This matches `llmpt.data.build_dpo` behavior (one pair per fact + one per `UNANSWERABLE_QUESTIONS`). Test still asserts chosen!=rejected and conversational prompt/chosen roles. No change to `build_dpo` required.

## 4) DPO invariant audit
- Confirmed `build_dpo` in `src/llmpt/data.py` produces `len(facts) + len(UNANSWERABLE_QUESTIONS)` pairs and enforces `chosen != rejected` by construction in current logic; unit test now encodes the invariant by derived length. Determinism remains via `random.Random(seed)` usage in callers/tests (unchanged).

## 5) Notebook consistency and regeneration results
- `notebooks/gen_notebooks.py` remains the single generator (inspected). No changes made to generator in this phase.
- Regenerated all five notebooks via `python notebooks/gen_notebooks.py`. Outputs written:
  - `01_data.ipynb` (18 cells), `02_sft_dpo.ipynb` (14), `03_evaluation.ipynb` (17), `04_quantisation.ipynb` (12), `05_release.ipynb` (11).
- Hash comparison vs baseline recorded above: **all five notebook hashes unchanged** after regeneration in this phase (same as baseline hashes listed in section 1).
- Content spot-check (notebook text): notebooks describe refusal detection as regex/heuristic in practice via evaluator behavior; eval limitations (small set, keyword scoring) are present in generated content (as in prior comprehensive pass). No executed real-model training/eval results were fabricated in notebooks.

## 6) Before/after SHA-256 integrity table
| File | Before (baseline) | After (end of Phase 2.6) | Changed? |
|---|---|---|---|
| `src/llmpt/data.py` | `9135…47386` | `9135…47386` | No |
| `src/llmpt/evaluate.py` | `121d…d225` | `dc6d…3a10` | **Yes** (REFUSAL_RE narrowing) |
| `tests/test_data.py` | `323f…9843` | `a4da…6262` | **Yes** (derived DPO length; from prior phase) |
| `tests/test_evaluate.py` | `0ca3…5647` | `ea39…40a4` | **Yes** (added refusal regression asserts) |
| `notebooks/gen_notebooks.py` | `f156…b07e` | `f156…b07e` | No |
| `notebooks/01_data.ipynb` | `c109…69e6` | `c109…69e6` | No (regenerated, unchanged hash) |
| `notebooks/02_sft_dpo.ipynb` | `42b6…b2793` | `42b6…b2793` | No |
| `notebooks/03_evaluation.ipynb` | `9b53…44e7b1` | `9b53…44e7b1` | No |
| `notebooks/04_quantisation.ipynb` | `31d5…25b3e` | `31d5…25b3e` | No |
| `notebooks/05_release.ipynb` | `8ebb…c2714` | `8ebb…c2714` | No |

## 7) Remaining limitations and recommended next step
- `REFUSAL_RE` is still heuristic/regex-based; adversarial paraphrases can still cause false negatives/positives. Recommended: add a small, versioned test fixture of refusal/non-refusal strings when expanding behavior, and consider a deliberate decision to move to a calibrated classifier only with documented evaluation.
- Eval set remains tiny (10 rows) with keyword/regex signals; production gating should be paired with expanded eval + human review (documented in notebooks).
- Repository is not a Git repo in this tree snapshot; integrity tracking relied on SHA-256 recordings above.

## Commands executed (representative)
- `git status --short`, `git rev-parse --abbrev-ref HEAD` (both failed: not a git repo)
- `shasum -a 256 ...` (baseline and post-change)
- `PYTHONPATH=src pytest -q` (baseline context reference; final run)
- `PYTHONPATH=src python -c "..."` refusal matrix checks
- `PYTHONPATH=src pytest tests/test_evaluate.py -q`, `tests/test_data.py -q`, full suite
- `python notebooks/gen_notebooks.py`

## Final result
**All applicable tests pass**: `PYTHONPATH=src pytest -q` → **18 passed, 1 skipped**. No release thresholds/presets/model IDs/release policy changed. No commits/pushes performed.
