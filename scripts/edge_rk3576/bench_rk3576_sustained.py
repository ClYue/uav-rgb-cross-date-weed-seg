#!/usr/bin/env python3
"""RK3576 5-minute sustained-load test: LRASPP-MNv3 INT8 + 4-view dual-core Geo-TTA.

Run as root on the board (needs /sys/kernel/debug/rknpu/load):
  python \
      bench_rk3576_sustained.py --duration 300

Reports per-minute latency, first/last minute drift, thermal trajectory and NPU load.
"""
import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

ROOT = Path.home() / "rk3576_edge"
MODEL = ROOT / "models" / "lraspp_mnv3_wg_s42_int8.rknn"
TEST_IMG = ROOT / "eval" / "wg" / "images" / "2023-06-06_0156.png"
OUT = ROOT / "results" / "sustained_5min.json"


def softmax_np(x):
    x = x - x.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True)


def read_temp(zone):
    try:
        return round(int(Path(f"/sys/class/thermal/thermal_zone{zone}/temp").read_text()) / 1000.0, 1)
    except Exception:  # noqa: BLE001
        return None


def read_load():
    try:
        s = Path("/sys/kernel/debug/rknpu/load").read_text().strip()
        vals = []
        for part in s.replace("NPU load:", "").split(","):
            part = part.strip()
            if ":" in part and "%" in part:
                vals.append(int(part.split(":")[1].strip().rstrip("%")))
        return vals if vals else None
    except Exception:  # noqa: BLE001
        return None


class Worker(threading.Thread):
    def __init__(self, mask, ready, resq, tag):
        super().__init__(daemon=True)
        self.mask, self.ready, self.resq, self.tag = mask, ready, resq, tag
        self.inq = queue.Queue()

    def run(self):
        r = RKNNLite(verbose=False)
        r.load_rknn(str(MODEL))
        r.init_runtime(core_mask=self.mask)
        self.ready.set()
        while True:
            job = self.inq.get()
            if job is None:
                break
            seq, arrs = job
            outs = [r.inference(inputs=[a[None]])[0][0] for a in arrs]
            self.resq.put((self.tag, seq, outs))
        r.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=15)
    args = ap.parse_args()

    img = np.asarray(Image.open(TEST_IMG).convert("RGB"), dtype=np.uint8)
    views = [
        img,
        np.ascontiguousarray(img[:, ::-1, :]),
        np.ascontiguousarray(img[::-1, :, :]),
        np.ascontiguousarray(img[::-1, ::-1, :]),
    ]
    ready = threading.Event()
    resq = queue.Queue()
    workers = [Worker(m, ready, resq, t) for t, m in enumerate([RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1])]
    for w in workers:
        w.start()
    if not ready.wait(60):
        raise RuntimeError("worker init timeout")

    seq_box = [0]

    def step4():
        seq_box[0] += 1
        s = seq_box[0]
        for i, w in enumerate(workers):
            w.inq.put((s, [views[i], views[i + 2]]))
        res = {}
        while len(res) < 2:
            tag, job_seq, outs = resq.get(timeout=15)
            if job_seq == s:
                res[tag] = outs
        logits = [res[0][0], res[1][0], res[0][1], res[1][1]]
        l0, l1, l2, l3 = logits
        p0 = softmax_np(l0.astype(np.float32))
        p1 = np.flip(softmax_np(l1.astype(np.float32)), axis=2)
        p2 = np.flip(softmax_np(l2.astype(np.float32)), axis=1)
        p3 = np.flip(softmax_np(l3.astype(np.float32)), axis=(1, 2))
        return ((p0 + p1 + p2 + p3) * 0.25).argmax(axis=0)

    for _ in range(args.warmup):
        step4()

    t_start = time.time()
    samples = []
    temps = []
    next_temp = 0.0
    while time.time() - t_start < args.duration:
        t0 = time.perf_counter()
        step4()
        dt = (time.perf_counter() - t0) * 1000.0
        el = time.time() - t_start
        samples.append((el, round(dt, 2)))
        if el >= next_temp:
            temps.append({
                "t": round(el, 1),
                "soc_c": read_temp(0),
                "npu_c": read_temp(4),
                "load": read_load(),
            })
            next_temp = el + 2.0
    elapsed = time.time() - t_start
    for w in workers:
        w.inq.put(None)
    for w in workers:
        w.join(5)

    ts = np.array([s[1] for s in samples])
    tt = np.array([s[0] for s in samples])
    minutes = {}
    for m in range(int(np.ceil(elapsed / 60.0))):
        mask = (tt >= 60 * m) & (tt < 60 * (m + 1))
        if mask.sum() == 0:
            continue
        v = ts[mask]
        minutes[f"min{m + 1}"] = {
            "n": int(mask.sum()),
            "mean_ms": round(float(v.mean()), 2),
            "std_ms": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
            "median_ms": round(float(np.median(v)), 2),
            "p95_ms": round(float(np.percentile(v, 95)), 2),
            "fps": round(1000.0 / float(v.mean()), 2),
        }
    first = ts[tt < 60]
    last = ts[tt >= elapsed - 60]
    out = {
        "model": "lraspp_mnv3_wg_s42_int8",
        "mode": "4v_dualcore",
        "duration_s": round(elapsed, 1),
        "iterations": len(ts),
        "first_minute_mean_ms": round(float(first.mean()), 2),
        "last_minute_mean_ms": round(float(last.mean()), 2),
        "drift_ms": round(float(last.mean() - first.mean()), 2),
        "drift_pct": round(100.0 * (last.mean() - first.mean()) / first.mean(), 2),
        "overall_mean_ms": round(float(ts.mean()), 2),
        "overall_std_ms": round(float(ts.std(ddof=1)), 2),
        "fps": round(1000.0 / float(ts.mean()), 2),
        "minutes": minutes,
        "temps": temps,
        "temp_start": temps[0] if temps else None,
        "temp_end": temps[-1] if temps else None,
        "temp_max_soc": max([t["soc_c"] for t in temps if t["soc_c"] is not None], default=None),
        "temp_max_npu": max([t["npu_c"] for t in temps if t["npu_c"] is not None], default=None),
        "protocol": "warmup 15 iters, continuous dual-core 4-view Geo-TTA, temp sampled every 2s",
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("duration_s", "iterations", "first_minute_mean_ms",
                                          "last_minute_mean_ms", "drift_ms", "drift_pct",
                                          "overall_mean_ms", "fps", "temp_start", "temp_end",
                                          "temp_max_soc", "temp_max_npu")}, indent=2))
    print("minutes:", json.dumps(minutes, indent=2))
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
