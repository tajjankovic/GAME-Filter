all:
	$(MAKE) -C cpu_filter
portable:
	$(MAKE) -C cpu_filter portable
clean:
	$(MAKE) -C cpu_filter clean
test:
	$(PYTHON) -m unittest -v cpu_filter.test_cpu cpu_filter.test_release
PYTHON ?= python3
.PHONY: all portable clean test
