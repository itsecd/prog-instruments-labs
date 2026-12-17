CXXFLAGS ?= -O3 -g -std=c++17 -Wall -Wextra -Wpedantic
MPICXX ?= mpic++

.PHONY: all check

all: build/matmul build/matrix-bench

build/matmul: lab_3.cpp multiply.cpp multiply.hpp
	mkdir -p build
	$(MPICXX) $(CXXFLAGS) lab_3.cpp multiply.cpp -o $@

build/matrix-bench: benchmark.cpp multiply.cpp multiply.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) benchmark.cpp multiply.cpp -o $@

check: build/matrix-bench
	./build/matrix-bench --check

.PHONY: profile

profile: build/matrix-profile

build/benchmark.profile.o: benchmark.cpp multiply.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -finstrument-functions-after-inlining -c $< -o $@

build/multiply.profile.o: multiply.cpp multiply.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -finstrument-functions-after-inlining -c $< -o $@

build/matrix-profile: build/benchmark.profile.o build/multiply.profile.o profiling/cpu_profile.cpp
	$(CXX) $(CXXFLAGS) -rdynamic $^ -o $@
