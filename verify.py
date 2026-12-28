#!/usr/bin/env python3
"""Verify archive hashes, canonical byte sizes, and CIFAR-10 official test accuracy."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import pickle
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TEST_BATCH_MD5 = "40351d587109b95175f43aff81a1287e"
TEST_BATCH_SHA256 = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"

EXPECTED = {
    "artifacts/cifar10_tiniest_34537.tar.gz": (
        34537,
        "d617b1a0758ed3608bafec67260dd0cd7bbc95766c2c5a8da69b9386e912f8d5",
    ),
    "artifacts/cifar10_tiniest_c99_min_35341.tar.gz": (
        35341,
        "2c87bc269370ac4f73a14b5804249bb675f392934a504ac23f03b292851be4ef",
    ),
    "artifacts/cifar10_tiniest_c99_38348.tar.gz": (
        38348,
        "d52af46e6c93f074cea5d5cf6dfe5c0e91961075cf98d3a46db1154eda5be080",
    ),
    "artifacts/cifar10_w40_sparse_43201.tar.gz": (
        43201,
        "50685623045e20d5a1ef3bb9dda1d1a694d834a2ad59e729ac3f04e138f4e428",
    ),
    "artifacts/cifar10_resnet9_imnet_teacher_41719.tar.gz": (
        41719,
        "bfe8cfb57bedd2e503de3d28988bfc102c4abdb5257d96bcef92f8affb79b205",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_archives() -> None:
    print("Checking artifact byte sizes and SHA-256 digests:")
    for rel, (exp_bytes, exp_sha) in EXPECTED.items():
        p = ROOT / rel
        if not p.is_file():
            raise SystemExit(f"MISSING: {rel}")
        sz = p.stat().st_size
        sha = sha256_file(p)
        ok = (sz == exp_bytes) and (sha == exp_sha)
        print(f"  [{'OK' if ok else 'FAIL'}] {rel}  ({sz:,} B, sha256={sha[:12]}...)")
        if not ok:
            raise SystemExit(f"Mismatch on {rel}: got {sz} B / {sha}")


def ensure_test_batch(data_dir: Path) -> Path:
    tb = data_dir / "cifar-10-batches-py" / "test_batch"
    if not tb.is_file():
        data_dir.mkdir(parents=True, exist_ok=True)
        tgz = data_dir / "cifar-10-python.tar.gz"
        if not tgz.is_file():
            print(f"Downloading official CIFAR-10 from {CIFAR10_URL} ...")
            urllib.request.urlretrieve(CIFAR10_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(data_dir)
    raw = tb.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    sha = hashlib.sha256(raw).hexdigest()
    if md5 != TEST_BATCH_MD5 or sha != TEST_BATCH_SHA256:
        raise SystemExit(f"test_batch checksum mismatch: md5={md5}, sha256={sha}")
    return tb


def eval_archive(archive_path: Path, test_batch: Path, one_view: bool, limit: int, c101_dir: Path | None) -> None:
    import numpy as np

    d = pickle.loads(test_batch.read_bytes(), encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    y = np.asarray(d[b"labels"], dtype=np.int64)
    if limit > 0:
        x, y = x[:limit], y[:limit]

    tmp = Path(tempfile.mkdtemp(prefix="verify_cifar34k_"))
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(tmp)
        solver_dir = tmp / "solver"
        sys.path.insert(0, str(tmp))
        t0 = time.time()
        if (solver_dir / "solver.py").is_file():
            spec = importlib.util.spec_from_file_location("verified_solver", solver_dir / "solver.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            solver = mod.Solver()
            if one_view and hasattr(solver, "views"):
                solver.views = 1
            preds = np.asarray(solver.predict_batch(x), dtype=np.int64)
        else:
            spec = importlib.util.spec_from_file_location("verified_predict", solver_dir / "predict.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            preds = np.asarray(mod.predict(x), dtype=np.int64)
        dt = time.time() - t0
        corr = int((preds == y).sum())
        acc = 100.0 * corr / len(y)
        mode = "1-view" if one_view else "shipped TTA"
        print(f"\nVerified {archive_path.name} ({archive_path.stat().st_size:,} B) [{mode}]:")
        print(f"  CIFAR-10 test: {corr:,} / {len(y):,} = {acc:.2f}%  ({dt:.2f}s)")

        if c101_dir is not None and (c101_dir / "cifar10.1_v6_data.npy").is_file():
            cx = np.load(c101_dir / "cifar10.1_v6_data.npy")
            cy = np.load(c101_dir / "cifar10.1_v6_labels.npy").astype(np.int64)
            if limit > 0:
                cx, cy = cx[:limit], cy[:limit]
            cp = np.asarray(solver.predict_batch(cx) if (solver_dir / "solver.py").is_file() else mod.predict(cx), dtype=np.int64)
            cc = int((cp == cy).sum())
            print(f"  CIFAR-10.1 v6: {cc:,} / {len(cy):,} = {100.0 * cc / len(cy):.2f}%")
    finally:
        if str(tmp) in sys.path:
            sys.path.remove(str(tmp))
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify smallest CIFAR-10 >=94% classifier archives.")
    ap.add_argument("--archive", default="artifacts/cifar10_tiniest_34537.tar.gz", help="Archive to evaluate")
    ap.add_argument("--data-dir", default="./data", help="Directory containing or caching cifar-10-batches-py/")
    ap.add_argument("--c101-dir", default="", help="Optional directory containing cifar10.1_v6_{data,labels}.npy")
    ap.add_argument("--1view", dest="one_view", action="store_true", help="Evaluate single-view (no TTA)")
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only first N images (smoke check)")
    ap.add_argument("--hash-only", action="store_true", help="Verify archive sizes and SHA-256 digests only")
    args = ap.parse_args()

    check_archives()
    if args.hash_only:
        return
    tb = ensure_test_batch(Path(args.data_dir))
    c101 = Path(args.c101_dir) if args.c101_dir else None
    eval_archive(ROOT / args.archive, tb, args.one_view, args.limit, c101)


if __name__ == "__main__":
    main()
