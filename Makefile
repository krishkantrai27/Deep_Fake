.PHONY: all test eval build clean help

PYTHON ?= .venv/Scripts/python.exe
ifeq ($(OS),Windows_NT)
    PYTHON_BIN := $(PYTHON)
else
    PYTHON_BIN := .venv/bin/python
endif

all: test eval build

test:
	$(PYTHON_BIN) -m pytest -q

eval:
	$(PYTHON_BIN) -m training.eval_cross --device cpu

build:
	npm run build

clean:
	rm -rf dist .pytest_cache
