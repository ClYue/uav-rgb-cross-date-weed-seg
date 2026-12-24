"""在确定性重跑结果上补算 Geo-TTA 独立贡献与关键对比的显著性。"""
import json
import math
import statistics as st
from pathlib import Path

D = json.loads((Path(__file__).resolve().parent.parent / "results" / "w24_results_det.json")
               .read_text(encoding="utf-8"))


def p2(t):
    return 1.0 - abs(t) / math.sqrt(2.0 + t * t)


def vals(arch, cfg, key):
    return [r[key]["miou"] for r in D["architectures"][arch][cfg]["runs"]]


def cmp(name, arch, c1, k1, c2, k2):
    A, B = vals(arch, c1, k1), vals(arch, c2, k2)
    d = [x - y for x, y in zip(A, B)]
    m = st.mean(d)
    s = st.stdev(d)
    t = m / (s / 3 ** 0.5)
    p = p2(t)
    print("%-30s %6.2f vs %6.2f  d=%+.2f sd=%.2f t=%.2f p=%.4f %s"
          % (name, st.mean(A), st.mean(B), m, s, t, p, "SIG" if p < 0.05 else "not sig"))


print("=== Geo-TTA 单独贡献 (unseen, full -> full+geo) ===")
for arch in D["architectures"]:
    cmp(arch, arch, "rgb_full", "unseen", "rgb_full", "unseen_geo")

print("\n=== Ours+Geo vs 5-ch MS ===")
for arch in D["architectures"]:
    cmp(arch, arch, "rgb_full", "unseen_geo", "ms_5ch", "unseen")

print("\n=== 06-15 封行期 (LRASPP) ===")
for cfg, key in [("rgb_base", "d15_summary"), ("rgb_full", "d15_summary"),
                 ("rgb_full", "d15_geo_summary"), ("ms_5ch", "d15_summary")]:
    s = D["architectures"]["lraspp_mnv3"][cfg][key]["miou"]
    print("  %-28s %6.2f +/- %.2f" % (cfg + "." + key, s["mean"], s["std"]))
