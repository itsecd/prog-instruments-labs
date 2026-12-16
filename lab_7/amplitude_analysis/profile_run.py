import argparse, cProfile, pstats, io, os, time, tracemalloc
from due import DataFrameManager

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["before", "after"])
    ap.add_argument("--annotation", default=os.path.join(HERE, "annotation.csv"))
    args = ap.parse_args()

    mgr = DataFrameManager()
    mgr.create_dataframe_from_annotation(args.annotation)

    tracemalloc.start()
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    mgr.add_amplitude_columns()
    pr.disable()
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    outdir = os.path.join(HERE, "profiling")
    os.makedirs(outdir, exist_ok=True)
    pr.dump_stats(os.path.join(outdir, f"{args.tag}.prof"))

    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(25)
    buf.write("\n--- sort by tottime ---\n")
    pstats.Stats(pr, stream=buf).sort_stats("tottime").print_stats(15)

    df = mgr.df
    fingerprint = (
        len(df),
        round(float(df["min_amplitude_abs"].sum()), 6),
        round(float(df["p05_amplitude"].sum()), 6),
        round(float(df["rms_amplitude"].sum()), 6),
    )
    header = (f"TAG={args.tag}\nwall_seconds={wall:.3f}\n"
              f"tracemalloc_peak_MB={peak/1e6:.2f}\nfingerprint={fingerprint}\n\n")
    with open(os.path.join(outdir, f"{args.tag}.txt"), "w", encoding="utf-8") as f:
        f.write(header + buf.getvalue())
    print(header)
    print(buf.getvalue()[:2500])
    print(f"\nСохранено: profiling/{args.tag}.txt и .prof")

if __name__ == "__main__":
    main()