.PHONY: eval

eval:
	uv run python -m evals.run $(if $(FULL),--full,)
