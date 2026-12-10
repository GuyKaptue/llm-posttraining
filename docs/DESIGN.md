# Design notes

Pipeline: seed facts -> SFT (LoRA) -> DPO -> eval gate -> INT8 + parity -> versioned release.

- **Reproducible:** every stage is a CLI driven by a YAML config with a fixed seed; the Makefile chains them.
- **Gate before ship:** `llmpt.evaluate` exits non-zero when the gate fails; `llmpt.release` re-checks the report.
- **Open weights only:** Qwen2.5-0.5B-Instruct base, optional Qwen2.5-7B judge. No paid APIs.
- **Testable core:** data building, scoring, gate logic, parity maths and release helpers are pure Python/NumPy with unit tests (`pytest`), so CI runs without a GPU.
- **Limits:** small synthetic data and keyword scoring. Extend the eval set to 50-100 rows and add LLM-as-judge before trusting numbers.
