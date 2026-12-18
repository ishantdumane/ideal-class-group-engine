# In SageMath 10.10 conda/meson environments, `python` is the Sage Python executable.
# Override with `make test PYTHON="sage -python"` on legacy Sage installations.
PYTHON ?= python
PYTHONPATH_ENV = PYTHONPATH=src

.PHONY: test doctest benchmark plots clean

test:
	$(PYTHONPATH_ENV) $(PYTHON) -m pytest -v

doctest:
	$(PYTHONPATH_ENV) $(PYTHON) -m sage.doctest src/classgroup_engine/core/*.py

benchmark:
	$(PYTHONPATH_ENV) $(PYTHON) -m classgroup_engine benchmark --output outputs/

plots: benchmark

clean:
	rm -rf outputs/*.png outputs/*.json .pytest_cache src/**/__pycache__ tests/__pycache__
	find src tests -name "__pycache__" -type d -exec rm -rf {} +
