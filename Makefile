.PHONY: all build test test-regressions test-sf1 fuzz coverage datafusion datafusion-lite bench paper clean

FUZZ_PYTHON ?= $(firstword $(wildcard bench/engine-bakeoff/.venv/bin/python) python3)

all: build

build:
	cmake -B build -G Ninja
	cmake --build build

test: build
	./build/test_sqlite_ltap ./build
	./build/bench_kairn_pareto ./build /tmp/kairn_micro_test.json

test-regressions:
	cmake -B build -G Ninja
	cmake --build build --target test_sqlite_ltap kairn_micro ltap_duckdb
	./build/test_sqlite_ltap ./build --regressions

fuzz:
	"$(FUZZ_PYTHON)" tests/fuzz/sqlite_fuzzer.py

test-sf1:
	bench/engine-bakeoff/.venv/bin/python tests/test_tpch_sf1.py

datafusion:
	cd plugins/datafusion && cargo build --release

datafusion-lite:
	cd plugins/datafusion && cargo build --profile release-lite

coverage:
	cmake -B build-cov -G Ninja -DLTAP_COVERAGE=ON
	cmake --build build-cov --target test_sqlite_ltap ltap_duckdb ltap_metal_simd kairn_micro bench_kairn_pareto
	LLVM_PROFILE_FILE=build-cov/ltap.profraw ./build-cov/test_sqlite_ltap ./build-cov
	xcrun llvm-profdata merge -sparse build-cov/ltap.profraw -o build-cov/ltap.profdata
	xcrun llvm-cov report ./build-cov/test_sqlite_ltap -instr-profile=build-cov/ltap.profdata include/ src/
	LLVM_PROFILE_FILE=build-cov/micro.profraw ./build-cov/bench_kairn_pareto ./build-cov /tmp/micro_cov.json
	xcrun llvm-profdata merge -sparse build-cov/ltap.profraw build-cov/micro.profraw -o build-cov/micro.profdata
	xcrun llvm-cov report ./build-cov/libkairn_micro.dylib -instr-profile=build-cov/micro.profdata plugins/micro_simd/

bench: build
	./build/bench_native_hardware bench/hardware_results.json

paper:
	cd paper && tectonic --keep-logs main.tex && cp main.pdf kairnsdb_paper.pdf

clean:
	rm -rf build build-cov build-asan
