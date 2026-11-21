CC       ?= gcc
CFLAGS   ?= -std=c11 -O3 -g -Wall -Wextra -Werror -fPIC
SANITIZE ?=
SRC      := src/sgemm.c src/igemm.c src/quant.c
HDR      := include/qmm.h

.PHONY: all test bench python-test clean

all: build/libqmm.so build/test_kernels build/bench

build:
	mkdir -p build

build/libqmm.so: $(SRC) $(HDR) | build
	$(CC) $(CFLAGS) -shared -Iinclude $(SRC) -lm -o $@

build/test_kernels: $(SRC) $(HDR) tests/test_kernels.c | build
	$(CC) $(CFLAGS) $(SANITIZE) -Iinclude $(SRC) tests/test_kernels.c -lm -o $@

build/bench: $(SRC) $(HDR) src/bench.c | build
	$(CC) $(CFLAGS) -Iinclude $(SRC) src/bench.c -lm -o $@

test: build/test_kernels
	./build/test_kernels
	QMM_NO_AVX2=1 ./build/test_kernels

bench: build/bench
	./build/bench 1024

python-test: build/libqmm.so
	python3 -m pytest

clean:
	rm -rf build
