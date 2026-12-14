"""Real WebSocket clients in the parent; isolated server in a child process."""
import argparse
import asyncio
import cProfile
import importlib.util
import json
import multiprocessing
import platform
import pstats
import statistics
import sys
import time
import traceback
import tracemalloc
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parents[1]


class ReplayClock:
    tick = 0

    @classmethod
    def now(cls):
        value = datetime(2026, 1, 1) + timedelta(seconds=cls.tick)
        cls.tick += 1
        return value


def load_app(variant):
    path = ROOT / ("profiling/baseline.py" if variant == "before" else "main.py")
    spec = importlib.util.spec_from_file_location("measured_app", path)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.datetime = ReplayClock
    return app


async def server_worker(pipe, variant, mode, output):
    app = load_app(variant)
    profile = cProfile.Profile()
    wire_bytes = 0

    async def handler(connection):
        nonlocal wire_bytes
        if mode == "wire":
            original_write = connection.transport.write

            def counting_write(data):
                nonlocal wire_bytes
                wire_bytes += len(data)
                original_write(data)

            connection.transport.write = counting_write
        await app.handler(connection)

    if mode == "memory":
        tracemalloc.start()
    async with serve(handler, "127.0.0.1", 0,
                     compression=app.COMPRESSION, ping_interval=None) as server:
        baseline_memory = tracemalloc.get_traced_memory()[0] if mode == "memory" else 0
        baseline_snapshot = tracemalloc.take_snapshot() if mode == "memory" else None
        pipe.send({"port": server.sockets[0].getsockname()[1]})
        while True:
            command = await asyncio.to_thread(pipe.recv)
            if command == "stop":
                if mode == "profile":
                    profile.dump_stats(str(output / f"{variant}.prof"))
                    with (output / f"{variant}_profile.txt").open("w") as stream:
                        stats = pstats.Stats(profile, stream=stream).strip_dirs()
                        stats.sort_stats("cumulative").print_stats(40)
                        stats.sort_stats("tottime").print_stats(30)
                pipe.send({"stopped": True})
                break
            if command == "memory":
                current, peak = tracemalloc.get_traced_memory()
                snapshot = tracemalloc.take_snapshot()
                with (output / f"{variant}_memory.txt").open("w") as stream:
                    stream.write("Live allocation differences: connected/warmed vs no clients\n")
                    for stat in snapshot.compare_to(baseline_snapshot, "lineno")[:30]:
                        stream.write(str(stat) + "\n")
                pipe.send({"live_delta_bytes": current - baseline_memory,
                           "traced_peak_bytes": peak})
                continue
            measured = command == "tick"
            if measured and mode == "profile":
                profile.enable()
            wire_start = wire_bytes
            cpu_start = time.process_time_ns()
            wall_start = time.perf_counter_ns()
            await app.send_date_once()
            wall = time.perf_counter_ns() - wall_start
            cpu = time.process_time_ns() - cpu_start
            if measured and mode == "profile":
                profile.disable()
            pipe.send({"cpu_ns": cpu, "wall_ns": wall,
                       "wire_bytes": wire_bytes - wire_start})
    if mode == "memory":
        tracemalloc.stop()


def worker(pipe, variant, mode, output):
    try:
        asyncio.run(server_worker(pipe, variant, mode, output))
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
    finally:
        pipe.close()


async def receive(pipe):
    result = await asyncio.wait_for(asyncio.to_thread(pipe.recv), timeout=30)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


async def run_case(variant, mode, clients_count, rounds, output):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, variant, mode, output))
    process.start()
    child.close()
    samples = []
    memory = None
    try:
        address = await receive(parent)
        async with AsyncExitStack() as stack:
            clients = []
            for _ in range(clients_count):
                clients.append(await stack.enter_async_context(connect(
                    f"ws://127.0.0.1:{address['port']}",
                    ping_interval=None, proxy=None,
                )))
            for tick in range(10 + rounds):
                parent.send("warmup" if tick < 10 else "tick")
                messages = await asyncio.wait_for(
                    asyncio.gather(*(client.recv() for client in clients)), 30
                )
                expected = {"type": "date", "data": (
                    datetime(2026, 1, 1) + timedelta(seconds=tick)
                ).strftime("%Y-%m-%d %H:%M:%S")}
                for message in messages:
                    if not isinstance(message, str) or json.loads(message) != expected:
                        raise AssertionError(f"Unexpected message: {message!r}")
                result = await receive(parent)
                if tick >= 10:
                    samples.append(result)
            if mode == "memory":
                parent.send("memory")
                memory = await receive(parent)
            parent.send("stop")
            await receive(parent)
        await asyncio.to_thread(process.join, 10)
        if process.exitcode != 0:
            raise RuntimeError(f"Server exit code: {process.exitcode}")
    finally:
        if process.is_alive():
            process.terminate()
            await asyncio.to_thread(process.join, 5)
        parent.close()
    return {"variant": variant, "mode": mode, "clients": clients_count,
            "rounds": rounds, "samples": samples, "memory": memory,
            "cpu_ms": sum(s["cpu_ns"] for s in samples) / 1e6,
            "wall_ms": sum(s["wall_ns"] for s in samples) / 1e6,
            "frame_bytes": sum(s["wire_bytes"] for s in samples)}


async def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    variants = ["before", "after"] if args.variant == "both" else [args.variant]
    for repetition in range(args.repeats):
        order = variants if repetition % 2 == 0 else list(reversed(variants))
        for variant in order:
            result = await run_case(variant, "time", args.clients, args.rounds, output)
            results.append(result)
            print(f"{variant} run {repetition + 1}: CPU={result['cpu_ms']:.3f} ms; "
                  f"wall={result['wall_ms']:.3f} ms", flush=True)
    for variant in variants:
        for mode in ("profile", "memory", "wire"):
            result = await run_case(variant, mode, args.clients, args.rounds, output)
            results.append(result)
            print(f"{variant}: {mode} completed", flush=True)
    data = {"python": sys.version, "platform": platform.platform(),
            "clients": args.clients, "rounds": args.rounds,
            "repeats": args.repeats, "results": results}
    (output / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    summary = {}
    for variant in variants:
        timed = [r for r in results if r["variant"] == variant and r["mode"] == "time"]
        other = {r["mode"]: r for r in results if r["variant"] == variant}
        summary[variant] = {
            "median_cpu_ms": statistics.median(r["cpu_ms"] for r in timed),
            "min_cpu_ms": min(r["cpu_ms"] for r in timed),
            "max_cpu_ms": max(r["cpu_ms"] for r in timed),
            "median_wall_ms": statistics.median(r["wall_ms"] for r in timed),
            "memory": other["memory"]["memory"],
            "frame_bytes": other["wire"]["frame_bytes"],
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("before", "after", "both"), default="both")
    parser.add_argument("--clients", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default=str(ROOT / "profiling/results"))
    arguments = parser.parse_args()
    if min(arguments.clients, arguments.rounds, arguments.repeats) < 1:
        parser.error("clients, rounds and repeats must be positive")
    asyncio.run(run(arguments))
