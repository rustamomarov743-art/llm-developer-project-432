.PHONY: setup test lint eval

setup:
	uv sync --locked

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

eval:
	uv run python -m evals.run $(if $(FULL),--full,)
