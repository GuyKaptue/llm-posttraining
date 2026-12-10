# Quickstart — from clone to live endpoint

## 1. Install (2 min)
```bash
pip install -e .
# optional GPU (CUDA):
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 2. Build data (30 s)
```bash
make data
# writes data/processed/* and data/processed/stats.json (includes domain_coverage)
```

## 3. Smoke-test the pipeline (CPU, ~30 s)
```bash
PYTHONPATH=src python -m pytest tests/ -q --ignore=tests/integration
python scripts/check_notebooks.py
python /tmp/verify_alignment.py   # or the local alignment verifier if present
```

## 4. Inspect notebooks (2 min)
```bash
jupyter lab notebooks/01_data.ipynb
```
Every cell is labeled `ALWAYS` / `ARTIFACT` / `GPU` / `DOCUMENTED`. Absent artifacts print an exact produce command; no metrics are fabricated.

## 5. Run SFT + DPO (single 16 GB GPU recommended)
```bash
python -m llmpt.sft --config configs/qwen25_0_5b/sft.yaml
python -m llmpt.dpo --config configs/qwen25_0_5b/dpo.yaml
```

## 6. Evaluate (produces JSON artifact)
```bash
python -m llmpt.evaluate --config configs/qwen25_0_5b/eval.yaml
cat outputs/qwen25_0_5b/eval/report.json | python -m json.tool | grep ship
# ship=true means the deterministic gate passed (non-gating judge/safety reported separately)
```

## 7. Serve (GPU)
```bash
python -m llmpt.serve --config configs/qwen25_0_5b/serve.yaml
# OpenAI-compatible API: http://localhost:8000/v1
```

## 8. Query the agent (requires running server)
```bash
python -c "from llmpt.agent import answer, load_corpus; \
print(answer('http://localhost:8000/v1','aerospace-qa-0.5b',\
  'What pressure do hydraulic systems run at?',\
  load_corpus('data/agent/corpus.jsonl'))['answer'])"
```

## Notes
- No GPU runs: notebooks 02/07/08/09 contain `GPU` cells; execute on a GPU host with `RUN_HEAVY=1`.
- Model weights are not committed; `outputs/` is local.
- Gated HF models require `HF_TOKEN` (see `.env.example`).
- `serve/agent/impact` are inference/measurement surfaces (no `run(cfg)` training API).
