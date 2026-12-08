"""Machine probe (ml#632): what this machine can read and compute, before any code streams weights from disk.

It measures, on a test file of its own that it removes at the end:

- sequential and random 1 MiB reads at queue depths 1, 8 and 16, buffered (cold: the file's pages are dropped with
  `posix_fadvise(DONTNEED)` first) and with `O_DIRECT` (no page cache at all);
- reads of a mapped file the way the experts of a layer are read: page faults by one thread and by one thread per
  physical core, against `madvise(MADV_WILLNEED)` on all the slices of a layer first;
- RAM read GB/s with one thread per physical core;
- the CPU expert product on ggml for each thread count (`tensor/tools/expert_sweep.agc`, one process per count), and the
  fewest threads within 2% of the fastest.

Then it prints a table and the seconds per token of Qwen3-30B-A3B Q4_K_M that those rates give. The result tells whether
parallel 1 MiB reads beat page-fault reads (ml#633 is worth building) or plain mmap is enough.

It changes no system setting: no `drop_caches`, no sysctl. Standard library only, Linux.

    python3 tools/machine_probe.py [--size-gb 2] [--dir DIR] [--no-sweep]

Run it under a memory cap (a few GB is enough) and alone: it reads and copies large buffers.

The sweep needs `agentica` and the ggml engine in the environment (`eval "$(sh tensor/tools/build-engine.sh | grep
'^export ')"`); without them it is skipped and said so.
"""

import argparse
import ctypes
import mmap
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIB = 1 << 20
GB = 1e9
DEFAULT_DIR = Path.home() / ".cache" / "agentica-ml" / "probe"
DEPTHS = (1, 8, 16)
# The slices that a layer reads for one token: 8 experts of 3 projections.
LAYER_SLICES = 24
REPEATS = 3

# One token of Qwen3-30B-A3B Q4_K_M (ml#628): 48 layers, 8 of 128 experts each; gate and up are Q4_K and down Q6_K
# (768 x 2048 values), and the rest of the model (attention, routers, embedding, head) is about 0.75 GB read from RAM.
LAYERS = 48
EXPERTS_PER_TOKEN = 8
EXPERT_Q4_K_BYTES = 768 * 2048 // 256 * 144
EXPERT_Q6_K_BYTES = 768 * 2048 // 256 * 210
EXPERT_BYTES_PER_TOKEN = LAYERS * EXPERTS_PER_TOKEN * (2 * EXPERT_Q4_K_BYTES + EXPERT_Q6_K_BYTES)
SHARED_BYTES_PER_TOKEN = 750_000_000
# The share of the experts that the page cache keeps on a 12 GB machine (4 to 5 of 17.5 GB), the ml#628 plan's figure.
CACHED_FRACTION = 0.25
# A file is cold when the page cache holds less than this share of it right after its pages were dropped.
COLD_MAX_RESIDENT = 0.05
# A method of reading beats another when it is this much faster (the noise of cold disk reads).
NOISE = 1.2


def physical_cores(cpuinfo: str, logical: int) -> int:
    """The physical cores of `/proc/cpuinfo` (distinct `physical id` and `core id`), `logical` when it lists none."""
    cores, physical = set(), None
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "physical id":
            physical = value
        elif key == "core id":
            cores.add((physical, value))
    return len(cores) or logical


def pick_threads(ms_by_threads: dict, tolerance: float = 0.02) -> int:
    """The fewest threads whose time is within `tolerance` of the fastest."""
    best = min(ms_by_threads.values())
    return min(n for n, ms in ms_by_threads.items() if ms <= best * (1 + tolerance))


def token_seconds(read_rate: float, ram_rate: float, compute_s: float | None, cached: float) -> dict:
    """Seconds for one token: the experts that the page cache does not hold come from disk at `read_rate` (bytes/s),
    the experts' product takes `compute_s` (read from RAM; `ram_rate` stands in when it was not measured) and the
    shared part of the model is read from RAM."""
    disk = EXPERT_BYTES_PER_TOKEN * (1 - cached) / read_rate
    compute = EXPERT_BYTES_PER_TOKEN / ram_rate if compute_s is None else compute_s
    shared = SHARED_BYTES_PER_TOKEN / ram_rate
    return {"disk": disk, "compute": compute, "shared": shared, "total": disk + compute + shared}


def faster(rate: float, other: float, margin: float = NOISE) -> bool:
    return rate > other * margin


def median_rate(run, repeats: int = REPEATS) -> float:
    return statistics.median(run() for _ in range(repeats))


class ProbeFile:
    """The file the disk reads use: random bytes, written and synced, outside the repository, removed at the end."""

    def __init__(self, directory: Path, size: int, extra: int = 0):
        self.directory, self.size, self.extra = directory, size, extra
        self.path = directory / ("probe-%d.bin" % os.getpid())
        self.made_directory = False
        self.cold = False

    def __enter__(self):
        try:
            if not self.directory.exists():
                self.directory.mkdir(parents=True)
                self.made_directory = True
            free = os.statvfs(self.directory)
            need = int((self.size + self.extra) * 1.1)
            if free.f_bavail * free.f_frsize < need:
                raise SystemExit("probe: %s has less than %d MiB free" % (self.directory, need // MIB))
            block = os.urandom(MIB)
            with open(self.path, "wb") as f:
                for i in range(self.size // MIB):
                    f.write(block[i % 251:] + block[: i % 251])
                f.flush()
                os.fsync(f.fileno())
            self.drop()
            self.cold = self.resident_fraction() < COLD_MAX_RESIDENT
        except BaseException:  # Ctrl-C, no space, a failing drop: no file and no folder of the probe stay
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)
        if self.made_directory:
            try:
                self.directory.rmdir()
            except OSError:
                pass

    def resident_fraction(self) -> float:
        """The share of this file's pages that the page cache holds, by `mincore` on a mapping of it."""
        fd = os.open(self.path, os.O_RDONLY)
        mm = mmap.mmap(fd, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        base = ctypes.c_char.from_buffer(mm)
        try:
            pages = (self.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = ctypes.create_string_buffer(pages)
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            if libc.mincore(ctypes.addressof(base), self.size, vec) != 0:
                return 1.0  # cannot tell: not trusted as cold
            return sum(b & 1 for b in vec.raw) / pages
        finally:
            del base
            mm.close()
            os.close(fd)

    def drop(self):
        """Drops this file's pages from the page cache (its own pages only)."""
        fd = os.open(self.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def offsets_of(pattern: str, size: int, total: int, rng: random.Random) -> list:
    """The 1 MiB-aligned offsets of `total` bytes of reads: in order, or at random places."""
    count = min(total, size) // MIB
    if pattern == "seq":
        return [i * MIB for i in range(count)]
    # without replacement: a slice read twice would be the second time from the page cache
    return [i * MIB for i in rng.sample(range(size // MIB), count)]


def read_rate(test: ProbeFile, pattern: str, direct: bool, depth: int, total: int) -> float:
    """Bytes per second of `depth` threads reading 1 MiB at a time (a queue depth of `depth`), from a cold file."""
    offsets = offsets_of(pattern, test.size, total, random.Random(7))
    if not direct:
        test.drop()
    fd = os.open(test.path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    # Ranges of the list are taken in order by whichever thread is free; a lock-free counter would race.
    taken, lock = [0], threading.Lock()

    def worker():
        buf = mmap.mmap(-1, MIB)  # page aligned, as O_DIRECT needs
        while True:
            with lock:
                i = taken[0]
                taken[0] += 1
            if i >= len(offsets):
                return
            if os.preadv(fd, [buf], offsets[i]) != MIB:
                raise OSError("short read at %d" % offsets[i])

    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(depth) as pool:
            for f in [pool.submit(worker) for _ in range(depth)]:
                f.result()
        return len(offsets) * MIB / (time.perf_counter() - start)
    finally:
        os.close(fd)


def mapped_rate(test: ProbeFile, mode: str, threads: int, groups: int) -> float:
    """Bytes per second of reading `groups` layers of `LAYER_SLICES` random 1 MiB slices of a mapped cold file: each
    thread copies a slice, which faults its pages in (`mode` `fault`), or all the slices of the layer are first named
    to the kernel with `MADV_WILLNEED` and then copied (`willneed`)."""
    slices = list(range(test.size // MIB))
    random.Random(11).shuffle(slices)  # layers take disjoint slices: none is read twice
    groups = min(groups, len(slices) // LAYER_SLICES)
    if groups < 1:
        raise SystemExit("probe: the test file holds less than one layer of %d slices of 1 MiB" % LAYER_SLICES)
    test.drop()
    fd = os.open(test.path, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    local = threading.local()

    def copy(offset):
        if not hasattr(local, "buf"):
            local.buf = ctypes.create_string_buffer(MIB)
        ctypes.memmove(local.buf, base + offset, MIB)  # without the GIL, so the threads fault in parallel

    try:
        spent = 0.0
        with ThreadPoolExecutor(threads) as pool:
            for g in range(groups):
                layer = [i * MIB for i in slices[g * LAYER_SLICES:(g + 1) * LAYER_SLICES]]
                start = time.perf_counter()
                if mode == "willneed":
                    for offset in layer:
                        mm.madvise(mmap.MADV_WILLNEED, offset, MIB)
                list(pool.map(copy, layer))
                spent += time.perf_counter() - start
        return groups * LAYER_SLICES * MIB / spent
    finally:
        del base
        local.__dict__.clear()
        try:
            mm.close()
        except BufferError:
            pass
        os.close(fd)


RAM_CHUNK = 256 * 1024


def ram_copies(megabytes: int, threads: int, chunk: int = RAM_CHUNK) -> tuple:
    """The buffer size and, for each thread, the offsets of the chunk copies of its share of `megabytes`."""
    per_thread = megabytes * MIB // threads // chunk * chunk  # whole chunks: the last copy ends inside the buffer
    return per_thread * threads, [list(range(i * per_thread, (i + 1) * per_thread, chunk)) for i in range(threads)]


def ram_rate(threads: int, megabytes: int, passes: int = 4) -> float:
    """Bytes per second that `threads` threads read from RAM (a copy into a small buffer that stays in the cache), the
    first pass dropped."""
    total, copies = ram_copies(megabytes, threads)
    src = ctypes.create_string_buffer(total)
    ctypes.memset(src, 1, total)  # touches every page: an untouched one is the shared zero page

    def worker(offsets):
        dst = ctypes.create_string_buffer(RAM_CHUNK)
        for at in offsets:
            ctypes.memmove(dst, ctypes.addressof(src) + at, RAM_CHUNK)

    rates = []
    with ThreadPoolExecutor(threads) as pool:
        for p in range(passes):
            start = time.perf_counter()
            list(pool.map(worker, copies))
            if p:
                rates.append(sum(len(c) for c in copies) * RAM_CHUNK / (time.perf_counter() - start))
    return statistics.median(rates)


EXPERT_SHAPE = (128, 768, 2048)
EXPERT_FILE_BYTES = EXPERT_SHAPE[0] * EXPERT_SHAPE[1] * EXPERT_SHAPE[2] // 256 * 144


def write_expert_file(path: Path, shape: tuple = EXPERT_SHAPE):
    """Random Q4_K blocks with valid scales (a gate or up projection of one layer), for the sweep."""
    blocks = shape[0] * shape[1] * shape[2] // 256
    data = bytearray(os.urandom(blocks * 144))
    for at, byte in enumerate([0x66, 0x1C, 0x66, 0x1C]):  # d and dmin: fp16 0x1C66, about 0.0043
        data[at::144] = bytes([byte]) * blocks
    path.write_bytes(data)


def expert_sweep(directory: Path, logical: int, iterations: int = 30, shape: tuple = EXPERT_SHAPE):
    """Milliseconds per expert product (8 of 128 experts, Q4_K, one token) and per graph's own cost for each thread
    count that ran, and why the others did not (`None` when all did)."""
    root = Path(__file__).resolve().parent.parent / "tensor"
    script = root / "tools" / "expert_sweep.agc"
    file = directory / ("experts-%d.bin" % os.getpid())
    ms, fixed = {}, {}
    try:
        try:
            write_expert_file(file, shape)
        except OSError as e:
            return ms, fixed, "cannot write the expert file %s: %s" % (file, e)
        for n in range(1, logical + 1):
            env = dict(os.environ, TENSOR_THREADS=str(n))
            try:
                run = subprocess.run(["agentica", str(script), str(file), *map(str, shape), str(iterations)],
                                     cwd=root, env=env, capture_output=True, text=True, timeout=300)
            except FileNotFoundError:
                return ms, fixed, "agentica not found on PATH"
            except subprocess.SubprocessError as e:
                return ms, fixed, "agentica failed for %d threads: %s" % (n, e)
            found = dict(l.split("=", 1) for l in run.stdout.splitlines() if l.startswith(("ms=", "fixed=")))
            if run.returncode or "ms" not in found:
                return ms, fixed, "expert_sweep.agc failed for %d threads: %s" % (n, (run.stderr or run.stdout)[-200:])
            try:
                ms[n], fixed[n] = float(found["ms"]), float(found.get("fixed", 0))
            except ValueError:
                return ms, fixed, "expert_sweep.agc printed a number that is not one for %d threads: %r" % (n, found)
        return ms, fixed, None
    finally:
        file.unlink(missing_ok=True)


def fault_key(n: int) -> str:
    return "page faults, %d thread%s" % (n, "" if n == 1 else "s")


def willneed_key(n: int) -> str:
    return "MADV_WILLNEED then %d thread%s" % (n, "" if n == 1 else "s")


def remove_stale(directory: Path, started: float):
    """Removes the `probe-PID.bin` and `experts-PID.bin` files that an earlier probe left (killed with SIGKILL, say):
    those older than `started` whose process is gone."""
    for pattern in ("probe-*.bin", "experts-*.bin"):
        for file in directory.glob(pattern):
            try:
                pid = int(file.stem.split("-", 1)[1])
                if file.stat().st_mtime >= started:
                    continue
                os.kill(pid, 0)  # alive: a probe that is running now
            except ProcessLookupError:
                file.unlink(missing_ok=True)
            except (ValueError, OSError):
                continue


def gbs(x):
    return "n/a" if x is None else "%.2f" % (x / GB)


def table(rows, header):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])


def measure_disk(test: ProbeFile, total: int):
    rates = {}
    for pattern in ("seq", "rand"):
        for direct in (False, True):
            for depth in DEPTHS:
                try:
                    rates[pattern, direct, depth] = median_rate(lambda: read_rate(test, pattern, direct, depth, total))
                except OSError:
                    if not direct:
                        raise
                    rates[pattern, direct, depth] = None  # O_DIRECT is not offered by this file system
    return rates


def report(cores, disk, mapped, ram, sweep, fixed, why, cold, cached):
    """Prints the tables, the thread pick and the seconds per token of what `main` measured."""
    rows = []
    for pattern, name in (("seq", "sequential"), ("rand", "random")):
        for direct, how in ((False, "buffered, cold"), (True, "O_DIRECT")):
            rows.append([name, how] + [gbs(disk[pattern, direct, d]) for d in DEPTHS])
    print(table(rows, ["1 MiB reads", "cache", "QD 1 GB/s", "QD 8 GB/s", "QD 16 GB/s"]))
    print()
    print(table([[k, gbs(v)] for k, v in mapped.items()], ["mapped file, %d slices of 1 MiB per layer" % LAYER_SLICES, "GB/s"]))
    print("\nRAM read, %d threads (one per physical core): %s GB/s" % (cores, gbs(ram)))

    compute_s = None
    if sweep:
        best = pick_threads(sweep)
        fastest = min(sweep, key=sweep.get)
        near = pick_threads(sweep, 0.05)
        print("\nexpert product, 8 of 128 experts, Q4_K, marginal ms by threads: " +
              ", ".join("%d: %.2f" % (n, ms) for n, ms in sweep.items()))
        print("a graph's own cost (building, launching), ms: " + ", ".join("%d: %.2f" % kv for kv in fixed.items()))
        print("fastest: %d threads, %.2f ms; fewest within 2%%: %d threads, %.2f ms; fewest within 5%%: %d threads, %.2f ms"
              % (fastest, sweep[fastest], best, sweep[best], near, sweep[near]))
        if why:
            print("the sweep stopped early: %s (the pick is among the counts that ran)" % why)
        compute_s = sweep[best] / 1000 * 3 * LAYERS  # three projections in each of the layers
        print("(the down projection is Q6_K, about 1.46x the bytes of a Q4_K one, and is timed here as Q4_K)")
    else:
        print("\nexpert thread sweep: %s; the experts' time is taken at the RAM rate" % why)

    if not cold:
        print("\nWARNING: the file stays in the page cache after its pages were dropped (a RAM-backed file system?), so "
              "the buffered and mapped rows are warm; no seconds per token are printed. Use --dir on a disk.")
        return 0

    par = disk["rand", False, 16]  # buffered reads are never None: only O_DIRECT may be refused
    methods = []
    for n in sorted({cores, 16}):
        methods += [(fault_key(n), mapped[fault_key(n)]), (willneed_key(n), mapped[willneed_key(n)])]
    methods.append(("1 MiB reads, buffered, QD 16", par))
    rows = []
    for name, rate in methods:
        cold = token_seconds(rate, ram, compute_s, 0.0)
        warm = token_seconds(rate, ram, compute_s, cached)
        rows.append([name, gbs(rate), "%.2f" % cold["total"], "%.2f" % warm["total"], "%.2f" % (1 / warm["total"])])
    print("\nQwen3-30B-A3B Q4_K_M, one token: %.2f GB of experts and %.2f GB of shared weights"
          % (EXPERT_BYTES_PER_TOKEN / GB, SHARED_BYTES_PER_TOKEN / GB))
    print("s/token is serial: no overlap of read and compute (upper bound)")
    print(table(rows, ["cold experts read by", "GB/s", "s/token, none cached", "s/token, %d%% cached" % (cached * 100),
                       "tok/s"]))
    margin = "within the noise (%.0f%%)" % ((NOISE - 1) * 100)
    for n in sorted({cores, 16}):
        pf, wn = mapped[fault_key(n)], mapped[willneed_key(n)]
        print("\nAt %d thread%s each: MADV_WILLNEED over page faults %.2fx, %s; explicit 1 MiB reads at QD 16 over "
              "page faults %.2fx, %s" % (n, "" if n == 1 else "s", wn / pf, "worth building" if faster(wn, pf) else margin,
                                         par / pf, "faster" if faster(par, pf) else margin))

    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="where the test file goes (outside the repository)")
    ap.add_argument("--size-gb", type=float, default=2.0, help="size of the test file")
    ap.add_argument("--sample-mb", type=int, default=512, help="bytes read by each disk measurement")
    ap.add_argument("--ram-mb", type=int, default=1024, help="bytes the RAM measurement reads in a pass")
    ap.add_argument("--no-sweep", action="store_true", help="skip the CPU expert thread sweep")
    ap.add_argument("--cached", type=float, default=CACHED_FRACTION, help="share of the experts the page cache holds")
    args = ap.parse_args(argv)
    if Path(__file__).resolve().parent.parent in args.dir.resolve().parents:
        raise SystemExit("probe: the test file goes outside the repository")

    started = time.time()
    if args.dir == DEFAULT_DIR and DEFAULT_DIR.is_dir():
        remove_stale(DEFAULT_DIR, started)  # the default folder only: never files in a folder the user named
    old_term = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the test file is removed
    try:
        return run(args)
    finally:
        signal.signal(signal.SIGTERM, old_term)


def run(args):
    logical = len(os.sched_getaffinity(0))
    cores = min(physical_cores(Path("/proc/cpuinfo").read_text(), logical), logical)
    size = int(args.size_gb * (1 << 30)) // MIB * MIB
    total = args.sample_mb * MIB
    print("probe: %d logical CPUs, %d physical cores; test file %d MiB in %s (removed at the end)"
          % (logical, cores, size // MIB, args.dir))
    print("cold = the file's own pages dropped with posix_fadvise(DONTNEED) first; direct = O_DIRECT, no page cache\n")

    with ProbeFile(args.dir, size, 0 if args.no_sweep else EXPERT_FILE_BYTES) as test:
        disk = measure_disk(test, total)
        groups = max(total // (LAYER_SLICES * MIB), 2)
        mapped = {fault_key(n): median_rate(lambda: mapped_rate(test, "fault", n, groups))
                  for n in sorted({1, cores, 16})}
        for n in sorted({cores, 16}):
            mapped[willneed_key(n)] = median_rate(lambda: mapped_rate(test, "willneed", n, groups))
        ram = ram_rate(cores, args.ram_mb)
        sweep, fixed, why = ({}, {}, "skipped by --no-sweep") if args.no_sweep else expert_sweep(args.dir, logical)

    return report(cores, disk, mapped, ram, sweep, fixed, why, test.cold, args.cached)

if __name__ == "__main__":
    sys.exit(main())
