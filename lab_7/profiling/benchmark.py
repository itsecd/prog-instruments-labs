"""Profile a cipher module on a deterministic, representative text workload."""
import argparse
import cProfile
import importlib.util
import io
import platform
import pstats
import statistics
import time
import tracemalloc
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('module', type=Path)
parser.add_argument('--repeat', type=int, default=7)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('cipher_under_test', args.module)
cipher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cipher)
text = ('Природа, река и лес. ТЕСТ 123! Ёж и café.\n' * 30000)
key = dict(zip(cipher.ALPHABET, cipher.ALPHABET[1:] + cipher.ALPHABET[:1]))

def workload():
    encrypted = cipher.encrypt_text(text, key)
    decrypted = cipher.decrypt_text(encrypted, key)
    if decrypted != text.upper():
        raise AssertionError('Round trip failed')

workload()
times = []
for _ in range(args.repeat):
    start = time.perf_counter()
    workload()
    times.append(time.perf_counter() - start)
tracemalloc.start()
workload()
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
profile = cProfile.Profile()
profile.runcall(workload)
stream = io.StringIO()
pstats.Stats(profile, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(12)
print(f'Python: {platform.python_version()}, platform: {platform.platform()}')
print(f'Input: {len(text):,} characters; {args.repeat} runs, one warm-up')
print('Seconds:', ', '.join(f'{value:.6f}' for value in times))
print(f'Median: {statistics.median(times):.6f} s')
print(f'tracemalloc peak: {peak / 1024 / 1024:.2f} MiB')
print('\ncProfile (one run, includes correctness check):')
print(stream.getvalue())
