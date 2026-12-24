"""重算 w24_results.json 的全部配对 t 检验，用于核对 markdown 中转录的数字。

n=3（df=2）时 t 分布双尾 p 有解析解：p = 1 - |t| / sqrt(2 + t^2)，
无需 scipy，结果与 scipy.stats.ttest_rel 一致（误差仅来自 t 的舍入）。

用法: python verify_stats.py
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / (
    sys.argv[1] if len(sys.argv) > 1 else "w24_results.json")
D = json.loads(RESULTS.read_text(encoding="utf-8"))
print(f"[source] {RESULTS.name}")


def p_two_sided_df2(t):
    """df=2 的 t 分布双尾 p 值（解析解）。"""
    return 1.0 - abs(t) / math.sqrt(2.0 + t * t)


def vals(arch, cfg, key):
    return [r[key]["miou"] for r in D["architectures"][arch][cfg]["runs"]]


def paired(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    m = st.mean(diffs)
    s = st.stdev(diffs)
    t = m / (s / len(diffs) ** 0.5)
    return m, s, t, p_two_sided_df2(t)


PAIRS = [
    ("LRASPP   base -> full_geo", "lraspp_mnv3", "rgb_base", "unseen",
     "lraspp_mnv3", "rgb_full", "unseen_geo"),
    ("LRASPP   base -> bn_tta", "lraspp_mnv3", "rgb_base", "unseen",
     "lraspp_mnv3", "rgb_base", "unseen_bn_tta"),
    ("DLV3-MNv3 base -> full_geo", "deeplabv3_mnv3", "rgb_base", "unseen",
     "deeplabv3_mnv3", "rgb_full", "unseen_geo"),
    ("DLV3-MNv3 base -> bn_tta", "deeplabv3_mnv3", "rgb_base", "unseen",
     "deeplabv3_mnv3", "rgb_base", "unseen_bn_tta"),
    ("DLV3-R50  base -> full_geo", "deeplabv3_r50", "rgb_base", "unseen",
     "deeplabv3_r50", "rgb_full", "unseen_geo"),
    ("DLV3-R50  base -> bn_tta", "deeplabv3_r50", "rgb_base", "unseen",
     "deeplabv3_r50", "rgb_base", "unseen_bn_tta"),
    ("LRASPP   full_geo vs MS5", "lraspp_mnv3", "rgb_full", "unseen_geo",
     "lraspp_mnv3", "ms_5ch", "unseen"),
]

SUMMARY_KEYS = [
    ("ms_5ch", "unseen_summary"),
    ("rgb_base", "unseen_summary"),
    ("rgb_full", "unseen_summary"),
    ("rgb_full", "unseen_geo_summary"),
    ("rgb_base", "unseen_bn_tta_summary"),
]


def main():
    print("=== paired t-test on unseen mIoU (n=3 seeds, df=2) ===")
    header = "%-30s %9s %7s %7s %8s" % ("comparison", "d_mean", "sd", "t", "p")
    print(header)
    print("-" * len(header))
    for name, a1, c1, k1, a2, c2, k2 in PAIRS:
        v1, v2 = vals(a1, c1, k1), vals(a2, c2, k2)
        m, s, t, p = paired(v1, v2)
        flag = "" if p < 0.05 else "   <-- NOT sig."
        print("%-30s %+8.2f %7.2f %7.2f %8.4f%s" % (name, m, s, t, p, flag))

    print("\n=== per-architecture unseen mIoU (mean +/- sd) ===")
    for arch in D["architectures"]:
        node = D["architectures"][arch]
        print(" %s  (params %.2f M, %.2f ms)" % (
            arch, node["efficiency"]["params_M"], node["efficiency"]["latency_ms_fp16"]))
        for cfg, key in SUMMARY_KEYS:
            if cfg not in node or key not in node[cfg]:
                continue
            s = node[cfg][key]["miou"]
            print("    %-22s %6.2f +/- %.2f   vals=%s"
                  % (cfg + "." + key.replace("unseen_", "").replace("_summary", ""),
                     s["mean"], s["std"], s["vals"]))

    print("\n=== per-date 06-15 mIoU ===")
    for arch in D["architectures"]:
        node = D["architectures"][arch]
        for cfg, key in [("rgb_base", "d15_summary"), ("rgb_full", "d15_summary"),
                         ("rgb_full", "d15_geo_summary"), ("ms_5ch", "d15_summary")]:
            if cfg in node and key in node[cfg]:
                s = node[cfg][key]["miou"]
                print("  %-16s %-26s %6.2f +/- %.2f" % (arch, cfg + "." + key, s["mean"], s["std"]))


if __name__ == "__main__":
    main()
