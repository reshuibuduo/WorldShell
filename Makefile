.PHONY: install setup serve doctor summarize reproduce-simpler54 reproduce-libero reproduce-calvin reproduce-robocasa reproduce-dexarena reproduce-continuum reproduce-all

PYTHON ?= python3
WORKERS ?= 4

install:
	pip install -e .

setup:
	$(PYTHON) -m worldshell setup --suite all

serve:
	$(PYTHON) -m worldshell serve --daemon --wait-ready

doctor:
	$(PYTHON) -m worldshell doctor --suite all

reproduce-simpler54:
	./reproduce.sh simpler54 --workers $(WORKERS)

reproduce-libero:
	./reproduce.sh libero-long --workers $(WORKERS)

reproduce-calvin:
	./reproduce.sh calvin --workers $(WORKERS)

reproduce-robocasa:
	./reproduce.sh robocasa365 --workers $(WORKERS)

reproduce-dexarena:
	./reproduce.sh dexarena --workers $(WORKERS)

reproduce-continuum:
	./reproduce.sh continuum

reproduce-all:
	./reproduce.sh all --workers $(WORKERS)

summarize:
	$(PYTHON) -m worldshell summarize --results results/
