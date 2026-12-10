.PHONY: help data test-unit notebooks smoke check-gpu sft dpo merge-sft merge-dpo eval quantise release compare stats chain-cpu chain pipeline

PYTHON ?= python
PRESET ?= qwen25_0_5b
CONFIG_DIR ?= configs/$(PRESET)
SEED ?= data/seed/aviation_facts.jsonl
DATA_DIR ?= outputs/$(PRESET)/data
OUT ?= outputs/$(PRESET)

export PYTHONPATH := src

help:
	@echo "Targets: help data test-unit notebooks smoke check-gpu sft dpo merge-sft merge-dpo eval quantise release compare stats chain-cpu chain pipeline"
	@echo "Vars: PYTHON=$(PYTHON) PRESET=$(PRESET) CONFIG_DIR=$(CONFIG_DIR) SEED=$(SEED) DATA_DIR=$(DATA_DIR) OUT=$(OUT)"

data:
	$(PYTHON) -c "from llmpt.data import build_all; print(build_all('$(SEED)', '$(DATA_DIR)', seed=42))"

test-unit:
	$(PYTHON) -m pytest -q --ignore=tests/integration -m "not integration"

notebooks:
	$(PYTHON) notebooks/gen_notebooks.py

smoke: data test-unit notebooks

check-gpu:
	$(PYTHON) -c "import sys; import torch; sys.exit(0 if torch.cuda.is_available() else 1)" || (echo "GPU not available; use 'make smoke' for CPU-only checks." && exit 1)

sft: check-gpu
sft: check-gpu
	$(PYTHON) -m llmpt.sft --config $(CONFIG_DIR)/sft.yaml

grpo: check-gpu
	$(PYTHON) -m llmpt.grpo --config $(CONFIG_DIR)/grpo.yaml

distill: check-gpu
	$(PYTHON) -m llmpt.distill --config $(CONFIG_DIR)/distill.yaml

prune: data
	$(PYTHON) -m llmpt.prune --config $(CONFIG_DIR)/prune.yaml

dpo: check-gpu
	$(PYTHON) -m llmpt.sft --config $(CONFIG_DIR)/sft.yaml

dpo: check-gpu
	$(PYTHON) -m llmpt.dpo --config $(CONFIG_DIR)/dpo.yaml

merge-sft:
	@if [ -f "$(CONFIG_DIR)/merge_sft.yaml" ]; then \
		$(PYTHON) -m llmpt.merge_adapter --config $(CONFIG_DIR)/merge_sft.yaml; \
	else \
		echo "skip merge-sft: $(CONFIG_DIR)/merge_sft.yaml not found"; \
	fi

merge-dpo:
	@if [ -f "$(CONFIG_DIR)/merge_dpo.yaml" ]; then \
		$(PYTHON) -m llmpt.merge_adapter --config $(CONFIG_DIR)/merge_dpo.yaml; \
	else \
		echo "skip merge-dpo: $(CONFIG_DIR)/merge_dpo.yaml not found"; \
	fi

eval: check-gpu
	$(PYTHON) -m llmpt.evaluate --config $(CONFIG_DIR)/eval.yaml

lm-eval: check-gpu
	$(PYTHON) -m llmpt.lm_eval_stage --config $(CONFIG_DIR)/lm_eval.yaml

quantise:
	$(PYTHON) -m llmpt.quantise --config $(CONFIG_DIR)/quantise.yaml

release:
	$(PYTHON) -m llmpt.release --config $(CONFIG_DIR)/release.yaml

compare: check-gpu
	$(PYTHON) -m llmpt.compare --config $(CONFIG_DIR)/compare.yaml

stats:
	@$(PYTHON) -c "import json,pathlib; p=pathlib.Path('$(DATA_DIR)/stats.json'); print(p.read_text() if p.exists() else 'run make data first')"

chain-cpu: data test-unit notebooks
	@echo "chain-cpu complete: datasets and stats under outputs/$(PRESET)/data; notebooks regenerated; unit tests passed"

chain: data sft merge-sft dpo merge-dpo eval lm-eval quantise compare release
	@echo "chain complete for $(PRESET) -> outputs/$(PRESET)"

pipeline: data sft merge-sft dpo merge-dpo eval quantise release