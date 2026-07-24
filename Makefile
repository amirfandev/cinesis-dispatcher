# Shortcuts for the checks CI runs and for the extraction eval.
#
# Only `eval` and `eval-baseline` make model calls. Everything else, including scoring a
# finished run again, is offline and needs no API key.

PYTHON ?= python3
RUN    ?= evals/results/gated.json

.PHONY: help check test lint typecheck eval eval-baseline eval-dry rescore

help:
	@echo "check          ruff, mypy and pytest, the same three CI runs"
	@echo "eval-dry       list the golden cases and the call budget, no API calls"
	@echo "eval           run the golden set through extraction and score it (needs a key)"
	@echo "eval-baseline  same with one attempt and no corrective retry (needs a key)"
	@echo "rescore        score a finished run again, no API calls"
	@echo "               make rescore RUN=evals/results/gated.json"

check: lint typecheck test

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy src

eval-dry:
	$(PYTHON) -m evals.run --dry-run

eval:
	$(PYTHON) -m evals.run --out evals/results/gated.json

eval-baseline:
	$(PYTHON) -m evals.run --baseline --out evals/results/baseline.json

rescore:
	$(PYTHON) -m evals.run --rescore $(RUN)
