"""Validate every distance independently and replay the frozen digit predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/akash-decoder/modelforge/main/public/benchmark.json"
SHA = "f199ad023c28d539e34e8a9f74c41fc00f18f40717147509160bd1cac6d5cca0"


def fixture(path):
    raw = path.read_bytes() if path else urllib.request.urlopen(URL, timeout=30).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("ModelForge data changed. Review the new export before updating SHA.")
    return json.loads(raw)


def check(exe, q, db):
    m, n = len(q), len(db)
    for arr in (q, db):
        if (arr.shape[1:] != (64,) or arr.dtype.kind not in "iu"
                or arr.min() < 0 or arr.max() > 16):
            raise ValueError("Expected integer digit vectors in [0,16]")
    with TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"in.u8", Path(tmp)/"dist.f32"
        src.write_bytes(q.astype("u1").tobytes() + db.astype("u1").tobytes())
        subprocess.run([str(exe.resolve()), str(m), str(n), str(src), str(dst)], check=True)
        result = np.fromfile(dst, dtype=np.float32).reshape(m, n)
    a, b = q.astype(np.int64), db.astype(np.int64)
    expected = (a*a).sum(1)[:, None] + (b*b).sum(1) - 2*(a @ b.T)
    np.testing.assert_array_equal(result, expected)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe", type=Path)
    p.add_argument("--data", type=Path, help="Local ModelForge benchmark.json")
    p.add_argument("--synthetic-only", action="store_true")
    args = p.parse_args()
    rng = np.random.default_rng(42)
    for m, n in [(1, 1), (7, 31), (16, 16), (17, 33), (33, 15)]:
        q, db = (rng.integers(0, 17, (r, 64)) for r in (m, n))
        q[0] = 0
        db[0] = 16
        if n > 1:
            db[1] = q[-1]
        check(args.exe, q, db)
    print("Five synthetic shapes passed", flush=True)
    if args.synthetic_only:
        return
    data = fixture(args.data)
    samples = data["samples"]
    q = np.array([s["pixels"] for s in samples])
    db = np.array(data["vectors"])
    d = check(args.exe, q, db)
    k = data["k"]
    # Fix the tie policy: original row order, then smallest digit on a tied vote.
    order = np.argsort(d, axis=1, kind="stable")
    labels = np.array(data["labels"])[order[:, :k]]
    predictions = np.array([np.bincount(y, minlength=10).argmax() for y in labels])
    np.testing.assert_array_equal(predictions, [s["predicted"] for s in samples])
    actual = np.array([s["actual"] for s in samples])
    ranked = np.take_along_axis(d, order[:, k-1:k+1], axis=1)
    print(f"{d.size:,} distances matched NumPy exactly")
    print(f"{len(q)} predictions matched the frozen model, {(predictions == actual).sum()} correct")
    print(f"{(ranked[:,0] == ranked[:,1]).sum()} ties at the k={k} boundary")


if __name__ == "__main__":
    main()
