# Profiling report

The optimized pipeline uses pathlib, context-managed CSV access and configurable streaming chunks. Run python -m cProfile -s cumulative main.py with the same input before and after the optimization, then compare cumulative time and call counts in profile.txt.
