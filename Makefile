.PHONY: help ensure-uv install build export verify corpus bench beir soak all clean

export PATH := $(HOME)/.local/bin:$(HOME)/.cargo/bin:$(PATH)
UV ?= uv

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[1m%-10s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

ensure-uv: ## Install uv automatically if not already available
	@if ! command -v $(UV) >/dev/null 2>&1; then \
		echo "uv not found — installing via https://astral.sh/uv/install.sh ..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi

install: ensure-uv ## Sync Python dependencies and install spec-infer in editable mode
	$(UV) sync
	$(UV) pip install -e .

build: ## Compile C++/Objective-C++ Metal 4 shared library (cpp_metal/build/libinfopt.dylib)
	$(MAKE) -C cpp_metal

export: ensure-uv build ## Export open-weights rerankers (FP16 & INT8 INFOPT01 bundles)
	$(UV) run python scripts/export_rerankers.py

verify: ensure-uv build ## Verify numerical parity against PyTorch FP32 (B=1, ragged varlen, Qwen3 prefix KV)
	$(UV) run python scripts/verify_rerankers.py

corpus: ensure-uv ## Curate MS MARCO v1.1 + BEIR (FiQA, SciFact, NFCorpus) eval & 75k scale corpus
	$(UV) run python scripts/curate_rerank_corpus.py

bench: ensure-uv build ## Run Scenarios 1-3 benchmarks (B=1 sweep, batch scaling, 50k burst)
	$(UV) run python scripts/bench_rerank.py

beir: ensure-uv build ## Run official BEIR test-split reranking eval (SciFact, NFCorpus, FiQA)
	$(UV) run python scripts/bench_beir.py

soak: ensure-uv build ## Run Scenario 4: 1,000,000-request sustained soak (thermal & memory stability)
	$(UV) run python scripts/bench_rerank_soak.py

all: install build export verify corpus bench beir soak ## Full end-to-end build, verify, and benchmark pipeline

clean: ## Remove native build artifacts and Python caches
	$(MAKE) -C cpp_metal clean
	find . -type d -name "__pycache__" -exec rm -rf {} +
