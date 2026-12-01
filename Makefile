.PHONY: install run lint type test check bench

install:
	python -m pip install -e ".[dev]"

run:
	tokengate --config config.example.yaml

lint:
	ruff check .

type:
	mypy --strict src tests

test:
	pytest -v

check: lint type test

bench:
	python scripts/bench.py
