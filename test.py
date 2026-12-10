# /// script
# requires-python = ">=3.10"
# dependencies = ["fastquadtree", "numpy", "psutil"]
# ///
"""How much RSS does a fastquadtree QuadTree take relative to its raw point data?

Run: uv run test.py
Each (n, dtype, capacity) config runs in a fresh subprocess so allocator reuse can't skew RSS.
"""

import gc
import subprocess
import sys

import numpy as np
import psutil


def measure(n: int, dtype: str, capacity: int) -> None:
    from fastquadtree import QuadTree

    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 10_000, size=(n, 2)).astype(dtype.replace("f", "float"))
    proc = psutil.Process()
    gc.collect()
    before = proc.memory_info().rss
    qt = QuadTree((0, 0, 10_001, 10_001), capacity, dtype=dtype)
    qt.insert_many_np(pts)
    gc.collect()
    tree = proc.memory_info().rss - before
    ser = len(qt.to_bytes())
    print(
        f"{n:>11,} {dtype:>4} {capacity:>4} {pts.nbytes / 2**20:>10.1f} "
        f"{tree / 2**20:>10.1f} {tree / pts.nbytes:>6.2f}x {ser / pts.nbytes:>8.2f}x"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
        sys.exit()
    print(f"{'n':>11} {'dt':>4} {'cap':>4} {'data MiB':>10} {'tree MiB':>10} {'ratio':>7} {'to_bytes':>9}", flush=True)
    for dtype in ("f32", "f64"):
        for capacity in (8, 64, 50_000):
            for n in (1_000_000, 10_000_000, 50_000_000):
                subprocess.run([sys.executable, __file__, str(n), dtype, str(capacity)], check=True)
