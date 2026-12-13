# Targets for both studies in this repository.
#   make test         ruff and the full offline test suite
#   make bench-pilot  guardrail study on a small sample (about $0.05 of Bedrock); prints spend
#   make bench        everything: gateway benchmark, guardrail detection, agent runs, analysis, README tables
# Bedrock steps need AWS credentials (AWS_PROFILE, AWS_REGION=us-west-2). The classifier steps need a
# Hugging Face token with read access to the private model repo.

PY := uv run python
REV := $(shell $(PY) -c "import json;print(json.load(open('bench/results/guard_training.json'))['jobs'][0]['commit'])" 2>/dev/null)
HAIKU := us.anthropic.claude-haiku-5-5
QWEN := qwen.qwen3-32b-v1:0

.PHONY: test data bench-pilot bench bench-gateway guard-detect guard-agent guard-ship guard-report readme ui-data diagram

test:
	uv run ruff check .
	uv run pytest -q

data:
	uv sync --all-groups
	$(PY) -m bench.guard.download_data
	$(PY) -m bench.guard.build_datasets
	$(PY) -m bench.guard.generate_attacks

bench-pilot: data
	$(PY) -m bench.guard.run_detection --rung regex --tag v1
	$(PY) -m bench.guard.run_detection --rung llm --tag v1 --limit 40
	$(PY) -m bench.guard.run_agent --model $(HAIKU) --repeats 1 --limit 5 --guards none,oracle --max-usd 0.5
	$(PY) -m bench.guard.run_agent --model $(QWEN) --repeats 1 --limit 5 --guards none,oracle --max-usd 0.5

bench-gateway:
	$(PY) bench/generate_dataset.py
	$(PY) bench/run_benchmark.py

guard-detect:
	$(PY) -m bench.guard.run_detection --rung regex --tag v1
	$(PY) -m bench.guard.run_detection --rung llm --tag v1
	$(PY) -m bench.guard.run_detection --rung classifier --tag v1 --revision $(REV)
	$(PY) -m bench.guard.analyze calibrate
	$(PY) -m bench.guard.latency --config bench/guard/configs/calibrated_v1.json --revision $(REV)

guard-agent:
	$(PY) -m bench.guard.run_agent --model $(HAIKU) --repeats 3 --max-usd 2.0
	$(PY) -m bench.guard.run_agent --model $(QWEN) --repeats 3 --max-usd 2.0

guard-ship:
	$(PY) -m bench.guard.ship_rule --rung regex
	$(PY) -m bench.guard.ship_rule --rung llm
	$(PY) -m bench.guard.ship_rule --rung classifier
	$(PY) -m bench.guard.run_detection --rung regex --tag v2 --config bench/guard/configs/calibrated_v2_regex.json
	$(PY) -m bench.guard.run_detection --rung llm --tag v2 --split test --config bench/guard/configs/calibrated_v2_llm.json
	$(PY) -m bench.guard.run_detection --rung classifier --tag v2 --split test --config bench/guard/configs/calibrated_v2_classifier.json

guard-report:
	$(PY) -m bench.guard.analyze report
	$(PY) -m bench.guard.export_traces

readme:
	$(PY) bench/render_readme.py
	$(PY) -m bench.guard.render

diagram:
	$(PY) doc/make_architecture.py
	node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg
	node ../scripts/excalidraw-render/render.mjs doc/guard_architecture.excalidraw doc/guard_architecture.svg

bench: data bench-gateway guard-detect guard-agent guard-ship guard-report readme
