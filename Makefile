PYTHON ?= python3

.PHONY: install test compile check

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

compile:
	$(PYTHON) -m compileall -q ughm tests

check: compile test
