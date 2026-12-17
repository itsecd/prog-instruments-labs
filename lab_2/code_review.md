# Code review

Reviewed source: https://github.com/pl4tz/application-programming-labs-2025/tree/lab2_var21

1. AudioIterator keeps a file handle across iterations. Read CSV rows under a context manager and iterate over a list to avoid descriptor leaks.
2. download_files prints errors instead of returning structured results. Use logging and expose success or failure to the caller.
3. parser_module shuffles a mutable global category list. Copy it before shuffling and inject randomness for deterministic tests.
4. main mixes CLI parsing, validation, networking and output. Extract a run(config) function so the pipeline is testable without sys.argv.
5. The downloader writes directly to the final name. Write to a temporary path and atomically replace it after a complete response.

These findings cover resource lifetime, observability, determinism, testability and data integrity.
