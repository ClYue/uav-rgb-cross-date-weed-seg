#!/usr/bin/env python3
"""Comprehensive CAS Q1 Statistical Engine & Summary Table Builder for MS-07.

Computes for any 5-seed Q1 JSON (WeedsGalore, PhenoBench, UPM):
  - Mean ± SD across n=5 deterministic seeds [42, 123, 2026, 7, 99]
  - Exact paired Student-t test (df=4, exact two-sided p via scipy.stats.t, 95% CI, Cohen's d_z)
  - Tile-level paired bootstrap (B=10,000 resamples, 95% BCa/percentile CI, two-sided p)
  - Tile-level Wilcoxon signed-rank test (exact/asymptotic p, median gain, win-rate across tiles)
  - Layer-wise BN W2 drift comparison (Base vs. Ours across shallow/mid/deep layers)
  - 5-seed Agronomic Prescription-Map summary (omission rate, weed area capture, sprayed area)
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy import stats


def paired_t_exact(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if se < 1e-12:
        t_val, p_val = (0.0, 1.0) if abs(mean) < 1e-12 else (float("inf"), 0.0)
        ci = [mean, mean]
    else:
        t_val = mean / se
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - 1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci = [mean - t_crit * se, mean + t_crit * se]
    dz = mean / (sd + 1e-12)
    return {
        "n": n, "df": n - 1,
        "diff": round(mean, 2), "sd": round(sd, 2),
        "t": round(t_val, 3), "p": float(f"{p_val:.4g}"),
        "ci95": [round(ci[0], 2), round(ci[1], 2)],
        "cohen_dz": round(dz, 2),
    }


def tile_paired_tests(tiles_a, tiles_b, n_boot=10000, seed=42):
    """Compare seed-averaged per-tile scores between two models across all unseen tiles."""
    a = np.asarray(tiles_a, dtype=np.float64)
    b = np.asarray(tiles_b, dtype=np.float64)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_boot = float(2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean()))
    p_boot = max(p_boot, 1.0 / n_boot)
    nz = d[np.abs(d) > 1e-9]
    if len(nz) >= 5:
        w_stat, p_wilcox = stats.wilcoxon(nz, alternative="two-sided")
    else:
        w_stat, p_wilcox = 0.0, 1.0
    return {
        "n_tiles": n,
        "mean_diff": round(float(d.mean()), 2),
        "median_diff": round(float(np.median(d)), 2),
        "boot_ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "p_boot": float(f"{p_boot:.4g}"),
        "wilcoxon_p": float(f"{float(p_wilcox):.4g}"),
        "win_rate_pct": round(100.0 * float((d > 0).mean()), 1),
    }


def summarize_wg(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    cfgs = data.get("configs", {})
    print(f"=== WEEDSGALORE 5-SEED SUMMARY ({path.name}) ===")
    for tag, cfg in cfgs.items():
        runs = cfg["runs"]
        n = len(runs)
        u = cfg["unseen"]["miou"]
        uw = cfg["unseen"]["weed_iou"]
        ug = cfg["unseen_geo"]["miou"]
        ugw = cfg["unseen_geo"]["weed_iou"]
        d15 = cfg["d15_geo"]["miou"]
        print(f"  {tag:20s} (n={n}): 1v={u['mean']:5.2f}±{u['sd']:.2f} (W={uw['mean']:5.2f}±{uw['sd']:.2f}) | "
              f"4v={ug['mean']:5.2f}±{ug['sd']:.2f} (W={ugw['mean']:5.2f}±{ugw['sd']:.2f}) | "
              f"d15_4v={d15['mean']:5.2f}±{d15['sd']:.2f}")

    # Modern TTA 5-seed summary if present
    if "lraspp_rgb_base" in cfgs and cfgs["lraspp_rgb_base"]["runs"] and "tta_family" in cfgs["lraspp_rgb_base"]["runs"][0]:
        runs = cfgs["lraspp_rgb_base"]["runs"]
        print(f"\n--- Modern TTA Family on LRASPP-MNv3 (n={len(runs)} seeds) ---")
        keys = list(runs[0]["tta_family"].keys())
        for k in keys:
            ms = [r["tta_family"][k]["miou"] for r in runs]
            ws = [r["tta_family"][k]["weed_iou"] for r in runs]
            print(f"  {k:20s}: mIoU={np.mean(ms):5.2f}±{np.std(ms, ddof=1) if len(ms)>1 else 0:.2f} | "
                  f"Weed={np.mean(ws):5.2f}±{np.std(ws, ddof=1) if len(ws)>1 else 0:.2f}")

    # Layer-wise BN W2 drift Base vs Ours
    for tag in ("lraspp_rgb_base", "lraspp_rgb_full"):
        if tag in cfgs and cfgs[tag]["runs"] and "bn_drift" in cfgs[tag]["runs"][0]:
            runs = cfgs[tag]["runs"]
            print(f"\n--- Layer-wise BN W2 Drift: {tag} (n={len(runs)}) ---")
            for st in ("may_tr", "jun06", "jun15"):
                sh = [r["bn_drift"]["stages"][st]["shallow_mean_w2"] for r in runs]
                md = [r["bn_drift"]["stages"][st]["mid_mean_w2"] for r in runs]
                dp = [r["bn_drift"]["stages"][st]["deep_mean_w2"] for r in runs]
                print(f"  {st:8s}: shallow={np.mean(sh):.3f}±{np.std(sh,ddof=1) if len(sh)>1 else 0:.3f} | "
                      f"mid={np.mean(md):.3f}±{np.std(md,ddof=1) if len(md)>1 else 0:.3f} | "
                      f"deep={np.mean(dp):.3f}±{np.std(dp,ddof=1) if len(dp)>1 else 0:.3f}")

    # Prescription map 5-seed summary
    print("\n--- Agronomic Prescription-Map (0.25m cells @ 1% weed threshold) ---")
    for tag, pk in [("lraspp_rgb_base", "pm_025m_1pct_1v"),
                    ("lraspp_rgb_base", "pm_025m_1pct_adabn"),
                    ("lraspp_ms5_ref", "pm_025m_1pct_4v"),
                    ("lraspp_ms5_zoom_cp", "pm_025m_1pct_4v"),
                    ("lraspp_rgb_full", "pm_025m_1pct_4v")]:
        if tag in cfgs and cfgs[tag]["runs"] and pk in cfgs[tag]["runs"][0]:
            runs = cfgs[tag]["runs"]
            om = [r[pk]["weed_omission_rate_pct"] for r in runs]
            cp = [r[pk]["weed_area_capture_pct"] for r in runs]
            sp = [r[pk]["pred_sprayed_area_pct"] for r in runs]
            sd1 = lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0
            print(f"  {tag:18s} [{pk:18s}]: Omission={np.mean(om):5.2f}±{sd1(om):.2f}% | "
                  f"Capture={np.mean(cp):5.2f}±{sd1(cp):.2f}% | Sprayed={np.mean(sp):5.2f}±{sd1(sp):.2f}%")

    # Paired tests
    if all(k in cfgs for k in ("lraspp_rgb_base", "lraspp_rgb_full", "lraspp_ms5_ref")):
        b_runs = cfgs["lraspp_rgb_base"]["runs"]
        f_runs = cfgs["lraspp_rgb_full"]["runs"]
        m_runs = cfgs["lraspp_ms5_ref"]["runs"]
        if len(b_runs) == len(f_runs) >= 3:
            print(f"\n--- Exact Paired Student-t (n={len(f_runs)}, df={len(f_runs)-1}) ---")
            for label, a, b in [
                ("Ours4v vs Base1v (mIoU)", [r["unseen_geo"]["miou"] for r in f_runs], [r["unseen"]["miou"] for r in b_runs]),
                ("Ours4v vs Base1v (Weed)", [r["unseen_geo"]["weed_iou"] for r in f_runs], [r["unseen"]["weed_iou"] for r in b_runs]),
                ("Ours4v vs MS5ref1v (mIoU)", [r["unseen_geo"]["miou"] for r in f_runs], [r["unseen"]["miou"] for r in m_runs]),
                ("Ours4v vs MS5ref4v (mIoU)", [r["unseen_geo"]["miou"] for r in f_runs], [r["unseen_geo"]["miou"] for r in m_runs]),
            ]:
                print(f"  {label:28s}: {paired_t_exact(a, b)}")
            if "lraspp_ms5_zoom_cp" in cfgs and len(cfgs["lraspp_ms5_zoom_cp"]["runs"]) == len(f_runs):
                mz_runs = cfgs["lraspp_ms5_zoom_cp"]["runs"]
                print(f"  {'Ours4v vs MS5+ZCP 4v (mIoU)':28s}: {paired_t_exact([r['unseen_geo']['miou'] for r in f_runs], [r['unseen_geo']['miou'] for r in mz_runs])}")

            # 60-tile paired bootstrap & Wilcoxon (seed-averaged per-tile mIoU & Weed IoU)
            print("\n--- 60-Tile Paired Bootstrap (10k) & Wilcoxon ---")
            for met in ("miou", "weed_iou"):
                ta_ours = np.mean([[t[met] for t in r["per_tile_4v"]] for r in f_runs], axis=0)
                ta_base = np.mean([[t[met] for t in r["per_tile_1v"]] for r in b_runs], axis=0)
                ta_ms = np.mean([[t[met] for t in r["per_tile_4v"]] for r in m_runs], axis=0)
                print(f"  Ours4v vs Base1v ({met:8s}): {tile_paired_tests(ta_ours, ta_base)}")
                print(f"  Ours4v vs MS5_4v ({met:8s}): {tile_paired_tests(ta_ours, ta_ms)}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize_wg(Path(p))
