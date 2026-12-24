#!/usr/bin/env python3
"""RK3576 board-side latency benchmark (1-view and 4-view Geo-TTA) for RKNN models.

Run on the board:
  ~/rk3576_edge/venv/bin/python bench_rk3576_latency.py \
      --models lraspp_mnv3_wg_s42_fp16,lraspp_mnv3_wg_s42_int8 --runs 60 --warmup 15

Reported modes (per model):
  1v_core0        single frame, NPU core 0, includes softmax + argmax
  1v_core01       single frame, NPU cores 0+1 together
  4v_seq_core0    4 flipped views sequentially on core 0 (E2E incl. flip/softmax/avg)
  4v_dualcore     2 NPU worker threads (core 0 / core 1), 2 views each, E2E incl. post
"""
import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

ROOT = Path.home() / "rk3576_edge"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results"
TEST_IMG = ROOT / "eval" / "wg" / "images" / "2023-06-06_0156.png"


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True)


def stats(times):
    a = np.asarray(times, dtype=np.float64)
    mean = float(a.mean())
    return {
        "mean_ms": round(mean, 2),
        "std_ms": round(float(a.std(ddof=1)), 2),
        "median_ms": round(float(np.median(a)), 2),
        "min_ms": round(float(a.min()), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "fps_mean": round(1000.0 / mean, 1),
        "n_runs": int(len(a)),
    }


def make_views(img_hwc: np.ndarray):
    v0 = img_hwc
    v1 = np.ascontiguousarray(img_hwc[:, ::-1, :])
    v2 = np.ascontiguousarray(img_hwc[::-1, :, :])
    v3 = np.ascontiguousarray(img_hwc[::-1, ::-1, :])
    return [v0, v1, v2, v3]


def post_4view(logits):
    l0, l1, l2, l3 = logits
    p0 = softmax_np(l0.astype(np.float32))
    p1 = np.flip(softmax_np(l1.astype(np.float32)), axis=2)
    p2 = np.flip(softmax_np(l2.astype(np.float32)), axis=1)
    p3 = np.flip(softmax_np(l3.astype(np.float32)), axis=(1, 2))
    pavg = (p0 + p1 + p2 + p3) * 0.25
    return pavg.argmax(axis=0)


def open_runtime(model_path: Path, core_mask):
    r = RKNNLite(verbose=False)
    ret = r.load_rknn(str(model_path))
    if ret != 0:
        raise RuntimeError(f"load_rknn failed: {ret}")
    ret = r.init_runtime(core_mask=core_mask)
    if ret != 0:
        raise RuntimeError(f"init_runtime failed: {ret}")
    return r


def bench_1v(model_path, img, core_mask, warmup, runs, use_two_cores=False):
    r = open_runtime(model_path, core_mask)
    x = img[None]
    step = lambda: softmax_np(r.inference(inputs=[x])[0][0].astype(np.float32)).argmax(axis=0)
    for _ in range(warmup):
        step()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        step()
        ts.append((time.perf_counter() - t0) * 1000.0)
    r.release()
    return stats(ts)


def bench_4v_seq(model_path, img, core_mask, warmup, runs):
    r = open_runtime(model_path, core_mask)
    views = make_views(img)

    def step():
        logits = [r.inference(inputs=[v[None]])[0][0] for v in views]
        return post_4view(logits)

    for _ in range(warmup):
        step()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        step()
        ts.append((time.perf_counter() - t0) * 1000.0)
    r.release()
    return stats(ts)


class _Worker(threading.Thread):
    def __init__(self, model_path, core_mask, ready: threading.Event, resq: queue.Queue, tag: int):
        super().__init__(daemon=True)
        self.model_path = model_path
        self.core_mask = core_mask
        self.ready = ready
        self.inq = queue.Queue()
        self.resq = resq
        self.tag = tag
        self.err = None

    def run(self):
        try:
            r = open_runtime(self.model_path, self.core_mask)
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)
            self.ready.set()
            return
        self.ready.set()
        while True:
            job = self.inq.get()
            if job is None:
                break
            seq, arrs = job
            try:
                outs = [r.inference(inputs=[a[None]])[0][0] for a in arrs]
                self.resq.put((self.tag, seq, outs))
            except Exception as e:  # noqa: BLE001
                self.resq.put((self.tag, seq, e))
        r.release()


def bench_4v_dual(model_path, img, warmup, runs):
    ready = threading.Event()
    resq = queue.Queue()
    workers = []
    for tag, mask in enumerate([RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1]):
        w = _Worker(model_path, mask, ready, resq, tag)
        w.start()
        workers.append(w)
    ready.wait(20)
    if any(w.err for w in workers):
        raise RuntimeError(f"worker init failed: {[w.err for w in workers]}")

    views = make_views(img)

    def step():
        for i, w in enumerate(workers):
            w.inq.put((0, [views[i], views[i + 2]]))
        res = {}
        for _ in range(2):
            tag, seq, outs = resq.get(timeout=20)
            exp = seq
            if not isinstance(outs, Exception) and exp != 0:
                raise RuntimeError("unexpected seq")
            res[tag] = outs
        logits = [res[0][0], res[1][0], res[0][1], res[1][1]]
        return post_4view(logits)

    for _ in range(warmup):
        step()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        step()
        ts.append((time.perf_counter() - t0) * 1000.0)
    for w in workers:
        w.inq.put(None)
        w.join(5)
    return stats(ts)


def vm_hwm_mb():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--out", default=str(OUT_DIR / "latency_wg.json"))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = np.asarray(Image.open(TEST_IMG).convert("RGB"), dtype=np.uint8)
    assert img.shape == (600, 600, 3)

    out_path = Path(args.out)
    report = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}}
    report.setdefault("hardware", {
        "board": Path("/proc/device-tree/model").read_text().strip("\x00 ").strip(),
        "kernel": os.uname().release,
        "input_shape": [1, 3, 600, 600],
    })
    report["protocol"] = {"warmup": args.warmup, "runs": args.runs, "img": str(TEST_IMG)}

    for tag in [s for s in args.models.split(",") if s]:
        p = MODEL_DIR / f"{tag}.rknn"
        print(f"=== {tag} ===", flush=True)
        entry = {"model_mb": round(p.stat().st_size / 1e6, 2)}
        entry["1v_core0"] = bench_1v(p, img, RKNNLite.NPU_CORE_0, args.warmup, args.runs)
        print(" 1v_core0", entry["1v_core0"], flush=True)
        if hasattr(RKNNLite, "NPU_CORE_0_1"):
            try:
                entry["1v_core01"] = bench_1v(p, img, RKNNLite.NPU_CORE_0_1, args.warmup, args.runs)
                print(" 1v_core01", entry["1v_core01"], flush=True)
            except Exception as e:  # noqa: BLE001
                entry["1v_core01_error"] = repr(e)
        entry["4v_seq_core0"] = bench_4v_seq(p, img, RKNNLite.NPU_CORE_0, args.warmup, args.runs)
        print(" 4v_seq_core0", entry["4v_seq_core0"], flush=True)
        try:
            entry["4v_dualcore"] = bench_4v_dual(p, img, args.warmup, args.runs)
            print(" 4v_dualcore", entry["4v_dualcore"], flush=True)
        except Exception as e:  # noqa: BLE001
            entry["4v_dualcore_error"] = repr(e)
        entry["peak_rss_mb"] = vm_hwm_mb()
        report["models"][tag] = entry
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DONE ->", out_path)


if __name__ == "__main__":
    main()
