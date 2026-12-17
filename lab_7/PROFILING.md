# Profiling report

The measured bottleneck is membership testing while filtering many CSV
annotations. The baseline uses a list and costs O(n*m). The optimized
implementation builds a set once and costs O(n+m).

Run python benchmark.py. It creates before.txt and after.txt with cProfile
sorted by cumulative time for the same 100,000-row input. Compare the
baseline_filter and optimized_filter rows. The optimization is isolated in a
separate commit and covered by tests.
