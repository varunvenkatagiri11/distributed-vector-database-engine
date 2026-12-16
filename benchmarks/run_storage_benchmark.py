#!/usr/bin/env python3
# =============================================================================
# run_storage_benchmark.py: run bench_storage and write the storage report
# =============================================================================
#
# PURPOSE
#   Makes the persistent-storage benchmark reproducible and comparable:
#     1. builds bench_storage (Release) if needed;
#     2. records WHERE the numbers come from: CPU, cores, memory, OS,
#        compiler and build type, the file system the files were written to,
#        and the git commit (marked "dirty" if there were local changes);
#     3. runs bench_storage with the chosen sizes and repetitions;
#     4. writes benchmarks/results/storage_benchmark.json (environment +
#        every number) and storage_benchmark.md (readable tables).
#
#   Hand-written analysis lives in benchmarks/results/storage_notes.md and is
#   appended to the report on every run, so rerunning never loses it. If
#   the numbers change a lot, update the notes.
#
# USAGE
#   python3 benchmarks/run_storage_benchmark.py                 # 10K, 50K, 100K; 3 reps (~15 min on an M3)
#   python3 benchmarks/run_storage_benchmark.py --sizes 10000 --reps 1   # quick check
#   python3 benchmarks/run_storage_benchmark.py --render-only           # rebuild the .md from the
#                                                                       # saved .json (e.g. after editing notes)
#
#   Only the Python standard library is needed. --dir must be on a real
#   disk (not tmpfs): sync timings measure the storage device.

import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"


def sh(cmd, **kw):
    """Runs a command and returns its stripped stdout, or '' if it fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


# ---- Environment ---------------------------------------------------------------------------


def cpu_name():
    if sys.platform == "darwin":
        return sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def memory_gib():
    if sys.platform == "darwin":
        b = sh(["sysctl", "-n", "hw.memsize"])
        return round(int(b) / 2**30, 1) if b else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return None


def file_system(path):
    """File system type of the mount holding `path` (apfs, ext4, ...)."""
    df = sh(["df", "-P", str(path)]).splitlines()
    if len(df) < 2:
        return "unknown"
    mount_point = df[1].split()[-1]
    for line in sh(["mount"]).splitlines():
        # macOS: "/dev/disk3s5 on /System/Volumes/Data (apfs, local, ...)"
        # Linux: "/dev/sda1 on / type ext4 (rw,relatime)"
        m = re.match(r"^\S+ on (.+?) (?:type (\S+) )?\((\w+)?", line)
        if m and m.group(1) == mount_point:
            return m.group(2) or m.group(3) or "unknown"
    return "unknown"


def cmake_cache(build_dir, key):
    try:
        for line in (build_dir / "CMakeCache.txt").read_text().splitlines():
            if line.startswith(key + ":"):
                return line.split("=", 1)[1]
    except OSError:
        pass
    return ""


def environment(build_dir, data_dir):
    compiler = cmake_cache(build_dir, "CMAKE_CXX_COMPILER")
    commit = sh(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
    dirty = bool(sh(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT))
    return {
        "date": datetime.date.today().isoformat(),
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "memory_gib": memory_gib(),
        "os": platform.platform(),
        "compiler": sh([compiler, "--version"]).splitlines()[0] if compiler else "unknown",
        "build_type": cmake_cache(build_dir, "CMAKE_BUILD_TYPE") or "unknown",
        "file_system": file_system(data_dir),
        "git_commit": commit + (" (dirty)" if dirty else ""),
    }


# ---- Report ----------------------------------------------------------------------------------


def mib(b):
    return f"{b / 2**20:.1f} MiB"


def secs(s):
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.2f} s"


def spread(r, fmt=secs):
    """'median (min–max)' of a repeated measurement."""
    if fmt(r["min"]) == fmt(r["max"]):  # identical once rounded: no range to show
        return fmt(r["median"])
    return f"{fmt(r['median'])} ({fmt(r['min'])}–{fmt(r['max'])})"


def us(x):
    return f"{x:,.0f} µs" if x >= 100 else f"{x:.1f} µs"


def render(result, args):
    env, cfg = result["environment"], result["config"]
    out = []
    w = out.append
    w("# Persistent storage benchmark\n")
    w("What durability costs, and how long recovery takes. Generated by")
    w("[run_storage_benchmark.py](../run_storage_benchmark.py) from")
    w("[bench_storage.cpp](../bench_storage.cpp); hand-written notes are at the end.\n")
    w("To reproduce:\n")
    w("```bash")
    w("cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release")
    w(f"python3 benchmarks/run_storage_benchmark.py --sizes {','.join(map(str, args.sizes))} "
      f"--latency-n {args.latency_n} --reps {args.reps}")
    w("```\n")
    w("Data and graphs are deterministic (fixed seeds), so a rerun writes byte-identical")
    w("files; times vary with the machine and load. Timed values are the **median of")
    w(f"{cfg['reps']} runs** with the range in parentheses.\n")

    w("## Environment\n")
    w("| | |\n|---|---|")
    for k, label in [("cpu", "CPU"), ("cores", "Cores"), ("memory_gib", "Memory (GiB)"), ("os", "OS"),
                     ("compiler", "Compiler"), ("build_type", "Build type"), ("file_system", "File system"),
                     ("git_commit", "Git commit"), ("date", "Date")]:
        w(f"| {label} | {env[k]} |")
    w(f"| Workload | {cfg['dim']}-dim float vectors, standard normal; HNSW M {cfg['M']}, "
      f"ef_construction {cfg['ef_construction']} |")
    w(f"| Log record | {cfg['record_bytes']} bytes per insert ({cfg['raw_bytes_per_vector']} bytes of id + floats) |\n")

    # ---- 1
    w(f"## 1. Insert latency and throughput ({cfg['latency_n']:,} inserts into an empty index)\n")
    w("Latency grows as the index grows (each insert searches it), the same way on every path,")
    w("so the rows compare directly. *Log append alone* is the same records appended to a bare")
    w("write-ahead log with the same sync mode: the share of a durable insert that is the log.\n")
    w("| Path | Inserts/s | vs in-memory | Mean | p50 | p95 | p99 | Max | Log append alone (p50 / p99) |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    mem = result["insert_latency"][0]["inserts_per_s"]["median"]
    for row in result["insert_latency"]:
        lat = row["latency_us"]
        ap = row.get("log_append_us")
        tput = row["inserts_per_s"]["median"]
        w(f"| {row['path']} | {spread(row['inserts_per_s'], lambda x: f'{x:,.0f}')} | {tput / mem:.0%} | {us(lat['mean'])} | "
          f"{us(lat['p50'])} | {us(lat['p95'])} | {us(lat['p99'])} | {us(lat['max'])} | "
          + (f"{us(ap['p50'])} / {us(ap['p99'])}" if ap else "—") + " |")
    w("")

    # ---- 2
    w("## 2. File sizes\n")
    w("| Vectors | Raw data | Write-ahead log | Log bytes/vector | Snapshot | Snapshot bytes/vector | Log after checkpoint |")
    w("|---:|---:|---:|---:|---:|---:|---:|")
    for s in result["sizes"]:
        n = s["n"]
        w(f"| {n:,.0f} | {mib(s['raw_bytes'])} | {mib(s['wal_bytes'])} | {s['wal_bytes'] / n:.1f} | "
          f"{mib(s['snapshot_bytes'])} | {s['snapshot_bytes'] / n:.1f} | {s['wal_after_checkpoint_bytes']:.0f} bytes |")
    w("")

    # ---- 3
    w("## 3. Snapshot creation\n")
    w("Writing a snapshot of 90% of the vectors (the state just before the last 10% of inserts),")
    w("to a temporary file then renamed into place.\n")
    w("| Vectors in snapshot | Size | Without sync | With full sync (F_FULLFSYNC / fdatasync) | Throughput (full sync) |")
    w("|---:|---:|---:|---:|---:|")
    for s in result["sizes"]:
        size = s["snapshot_90_bytes"]
        full = s["snapshot_write_fullsync_s"]["median"]
        w(f"| {s['snapshot_vectors_timed']:,.0f} | {mib(size)} | {spread(s['snapshot_write_nosync_s'])} | "
          f"{spread(s['snapshot_write_fullsync_s'])} | {size / 2**20 / full:,.0f} MiB/s |")
    w("")

    # ---- 4
    w("## 4. Recovery time\n")
    w("Restart time of `DurableHNSWIndex`, split into reading + verifying the files (every")
    w("checksum) and the rest, which is rebuilding the HNSW graph. *Build in memory* is the")
    w("same graph built from vectors already in memory, with no files involved.\n")
    w("| Vectors | Recover from | Read + verify files | Total restart | Graph rebuild share | Build in memory |")
    w("|---:|---|---:|---:|---:|---:|")
    for s in result["sizes"]:
        rec = s["recovery"]
        for key, label in [("log_only", "log only"), ("snapshot_only", "snapshot only"),
                           ("snapshot_plus_tail", f"snapshot + {s['tail_records']:,.0f}-record log tail")]:
            r = rec[key]
            share = 1 - r["read_verify_s"]["median"] / r["total_s"]["median"]
            w(f"| {s['n']:,.0f} | {label} | {spread(r['read_verify_s'])} | {spread(r['total_s'])} | "
              f"{share:.0%} | {secs(s['in_memory_build_s'])} |")
    w("")

    # ---- 5
    w("## 5. Log size with automatic checkpoints\n")
    ck = result["checkpoints"]
    w(f"{ck[0]['inserts']:,.0f} inserts, no sync, checkpoint whenever the log reaches the threshold.\n")
    w("| Threshold | Inserts/s | Largest log | Final log | Checkpoints |")
    w("|---|---:|---:|---:|---:|")
    for c in ck:
        t = "off (no snapshots)" if c["threshold_bytes"] == 0 else mib(c["threshold_bytes"])
        w(f"| {t} | {c['inserts_per_s']:,.0f} | {mib(c['largest_log_bytes'])} | {mib(c['final_log_bytes'])} | "
          f"{c['checkpoints']:.0f} |")
    w("")

    notes = RESULTS / "storage_notes.md"
    if notes.exists():
        w(notes.read_text().rstrip() + "\n")
    return "\n".join(out)


# ---- Main -----------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", default=str(ROOT / "build-release"))
    ap.add_argument("--sizes", default="10000,50000,100000")
    ap.add_argument("--latency-n", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--dir", default=str(ROOT / "benchmarks" / "data" / "storage"),
                    help="where the benchmark writes its files (a real disk)")
    ap.add_argument("--out", default=str(RESULTS / "storage_benchmark"),
                    help="output path without extension (.json and .md are written)")
    ap.add_argument("--render-only", action="store_true",
                    help="don't run anything: rewrite the .md from the saved .json (e.g. after editing the notes)")
    args = ap.parse_args()
    args.sizes = [int(s) for s in args.sizes.split(",")]
    if args.render_only:
        result = json.loads(Path(args.out + ".json").read_text())
        args.sizes = [int(s["n"]) for s in result["sizes"]]
        args.latency_n = int(result["config"]["latency_n"])
        args.reps = int(result["config"]["reps"])
        Path(args.out + ".md").write_text(render(result, args))
        print(f"wrote {args.out}.md")
        return
    build_dir = Path(args.build_dir)

    # 1. Build (cheap if up to date).
    if not (build_dir / "CMakeCache.txt").exists():
        subprocess.run(["cmake", "-S", str(ROOT), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "bench_storage", "--parallel"], check=True)
    if cmake_cache(build_dir, "CMAKE_BUILD_TYPE") != "Release":
        print("warning: not a Release build; numbers will not be representative", file=sys.stderr)

    # 2-3. Run.
    Path(args.dir).mkdir(parents=True, exist_ok=True)
    raw = Path(args.out + ".raw.json")
    subprocess.run([str(build_dir / "bench_storage"), "--sizes", ",".join(map(str, args.sizes)),
                    "--latency-n", str(args.latency_n), "--reps", str(args.reps), "--dim", str(args.dim),
                    "--dir", args.dir, "--json", str(raw)], check=True)
    result = json.loads(raw.read_text())
    raw.unlink()
    result["config"]["dir"] = os.path.relpath(result["config"]["dir"], ROOT)  # no home paths in results
    result = {"environment": environment(build_dir, args.dir), **result}

    # 4. Write.
    Path(args.out + ".json").write_text(json.dumps(result, indent=2) + "\n")
    Path(args.out + ".md").write_text(render(result, args))
    print(f"wrote {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()
