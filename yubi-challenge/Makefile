PYTHON ?= python
PYTEST ?= pytest

.PHONY: run test bench setup

setup:
	$(PYTHON) -m pip install --no-cache-dir -e ".[dev]"

run:
	$(PYTHON) -m pip install --no-cache-dir -e ".[dev]"
	$(PYTEST) -q
	$(PYTHON) -m uvicorn bond_engine.api:app --port 8000

test:
	$(PYTEST) tests/test_day_count.py tests/test_schedule.py tests/test_cashflows.py tests/test_pricing.py tests/test_market_data.py tests/test_invariants.py tests/test_adversarial.py tests/test_api.py

bench:
	$(PYTHON) -m bond_engine.bench
