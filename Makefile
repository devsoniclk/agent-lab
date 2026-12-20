.PHONY: test lint check

test:
	pytest tests/ -v --cov=agent_lab --cov-report=term-missing

lint:
	flake8 check .

check: lint test
