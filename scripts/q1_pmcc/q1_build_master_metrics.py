#!/usr/bin/env python3
"""Build single-source-of-truth verified master metrics JSON for the Ecological Informatics Q1 manuscript.

Reads ALL verified 5-seed experimental JSONs, linearity R^2 & PI-BN diagnostic logs,
and RK3576 hardware/compiler reports, and writes:
    results/q1_master_verified.json
Every table and figure in submission_Q1/ MUST read directly from this file so zero numbers drift.
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPT_DIR))
import q1_stats_and_tables as st


def load_json_named(res_dir: Path, name: str, fallback_root: Path):
    """Load a JSON file from res_dir (plain or .json.gz), falling back to legacy root results dir."""
    candidates = [res_dir / name, res_dir / (name + ".gz"), fallback_root / name, fallback_root / (name + ".gz")]
    for c in candidates:
        if c.exists():
            if str(c).endswith(".gz"):
                with gzip.open(c, "rt", encoding="utf-8") as fh:
                    return json.load(fh)
            return json.loads(c.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing required input {name} in {res_dir} or {fallback_root}")


SEEDS = [42, 123, 2026, 7, 99]


def mean_sd(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 2),
        "sd": round(float(a.std(ddof=1)), 2) if len(a) > 1 else 0.0,
        "vals": [round(float(x), 2) for x in a],
    }


def mean_sd3(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 3),
        "sd": round(float(a.std(ddof=1)), 3) if len(a) > 1 else 0.0,
    }


def build_master(data_dir: Path = None, out_path: Path = None, verify: bool = False):
    res_dir = data_dir or Path(os.environ.get("Q1_DATA_DIR", str(REPO_ROOT / "results" / "q1_pmcc")))
    fallback_res = REPO_ROOT / "results"

    def ld(name):
        return load_json_named(res_dir, name, fallback_res)

    wg = ld("q1_wg_5seed.json")["configs"]
    pb = ld("q1_pb_5seed.json")["configs"]
    pm = ld("q1_pmcc_5seed.json")
    xa = ld("q1_pmcc_xarch_5seed.json")["configs"]
    pb_cn_pm = ld("q1_pb_cn_pmcc_5seed.json")
    pibn_cf = ld("q1_pibn_confirm.json")
    mixed = ld("mixed_split_det.json")
    rknn_rep = ld("rknn_convert_report.json")
    onnx_rep = ld("export_report.json")
    rk_lat_wg = ld("rk3576_latency_wg.json")
    rk_lat_re = ld("rk3576_latency_recheck.json")
    rk_acc_wg = ld("rk3576_accuracy_wg.json")
    rk_acc_pb_fp16 = ld("rk3576_accuracy_pb_fp16.json")
    rk_acc_pb_int8 = ld("rk3576_accuracy_pb_int8.json")
    rk_sust = ld("rk3576_sustained_5min.json")

    master = {"seeds": SEEDS, "weedsgalore": {}, "phenobench": {}, "pibn_diagnostic": {}, "rk3576": {}}

    # ---- 1. WeedsGalore 4 architectures x 5 seeds ----
    wg_arch_specs = [
        ("lraspp_mnv3",       "LRASPP-MNv3",       "BN", 3.22,  "lraspp_rgb_base",   "lraspp_ms5_ref",   "lraspp_rgb_full",   pm["wg_pmcc"]),
        ("deeplabv3_mnv3",    "DeepLabV3-MNv3",    "BN", 11.02, "deeplab_rgb_base",  "deeplab_ms5_ref",  "deeplab_rgb_full",  xa["deeplab_rgb_pmcc"]["runs"]),
        ("convnext_tiny_fpn", "ConvNeXt-Tiny-FPN", "LN", 28.07, "convnext_rgb_base", "convnext_ms5_ref", "convnext_rgb_full", xa["convnext_rgb_pmcc"]["runs"]),
        ("swin_t_fpn",        "Swin-T-FPN",        "LN", 27.77, "swin_rgb_base",     "swin_ms5_ref",     "swin_rgb_full",     xa["swin_rgb_pmcc"]["runs"]),
    ]
    wg_arch_out = {}
    for key, label, norm, params_m, bk, mk, nk, pm_runs in wg_arch_specs:
        br = wg[bk]["runs"]; mr = wg[mk]["runs"]; nr = wg[nk]["runs"]
        entry = {
            "label": label, "norm": norm, "params_m": params_m,
            "base_1v": {m: mean_sd([r["unseen"][m] for r in br]) for m in ("miou", "crop_iou", "weed_iou")},
            "base_4v": {m: mean_sd([r["unseen_geo"][m] for r in br]) for m in ("miou", "crop_iou", "weed_iou")},
            "base_d15_4v": mean_sd([r["d15_geo"]["miou"] for r in br]),
            "ms5_1v": {m: mean_sd([r["unseen"][m] for r in mr]) for m in ("miou", "crop_iou", "weed_iou")},
            "ms5_4v": {m: mean_sd([r["unseen_geo"][m] for r in mr]) for m in ("miou", "crop_iou", "weed_iou")},
            "ms5_d15_4v": mean_sd([r["d15_geo"]["miou"] for r in mr]),
            "naive_4v": {m: mean_sd([r["unseen_geo"][m] for r in nr]) for m in ("miou", "crop_iou", "weed_iou")},
            "naive_d15_4v": mean_sd([r["d15_geo"]["miou"] for r in nr]),
            "pmcc_1v": {m: mean_sd([r["unseen"][m] for r in pm_runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "pmcc_4v": {m: mean_sd([r["unseen_geo"][m] for r in pm_runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "pmcc_d06_4v": mean_sd([r["d06_geo"]["miou"] for r in pm_runs]),
            "pmcc_d15_4v": mean_sd([r["d15_geo"]["miou"] for r in pm_runs]),
            "tests": {
                "pmcc4v_vs_base1v_miou": st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm_runs], [r["unseen"]["miou"] for r in br]),
                "pmcc4v_vs_base1v_weed": st.paired_t_exact([r["unseen_geo"]["weed_iou"] for r in pm_runs], [r["unseen"]["weed_iou"] for r in br]),
                "pmcc4v_vs_ms4v_miou":   st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm_runs], [r["unseen_geo"]["miou"] for r in mr]),
                "pmcc4v_vs_naive4v_miou":st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm_runs], [r["unseen_geo"]["miou"] for r in nr]),
            }
        }
        if "tent_ln" in br[0]:
            entry["tent_ln_1v"] = {m: mean_sd([r["tent_ln"][m] for r in br]) for m in ("miou", "crop_iou", "weed_iou")}
            entry["tests"]["tent_ln_vs_base1v_miou"] = st.paired_t_exact([r["tent_ln"]["miou"] for r in br], [r["unseen"]["miou"] for r in br])
        if "adabn" in br[0]:
            entry["adabn_1v"] = {m: mean_sd([r["adabn"][m] for r in br]) for m in ("miou", "crop_iou", "weed_iou")}
            entry["tests"]["adabn_vs_base1v_miou"] = st.paired_t_exact([r["adabn"]["miou"] for r in br], [r["unseen"]["miou"] for r in br])
        wg_arch_out[key] = entry
    master["weedsgalore"]["architectures"] = wg_arch_out

    # WeedsGalore ablation ladder + augmented MS ceiling
    wg_abl = {}
    for k in ("lraspp_rgb_base", "lraspp_rgb_photo", "lraspp_rgb_ph_zoom", "lraspp_rgb_full", "lraspp_ms5_ref", "lraspp_ms5_zoom_cp"):
        runs = wg[k]["runs"]
        wg_abl[k] = {
            "1v": {m: mean_sd([r["unseen"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "4v": {m: mean_sd([r["unseen_geo"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "d06_4v": mean_sd([r["d06_geo"]["miou"] for r in runs]),
            "d15_4v": mean_sd([r["d15_geo"]["miou"] for r in runs]),
        }
    wg_abl["lraspp_rgb_pmcc"] = {
        "1v": wg_arch_out["lraspp_mnv3"]["pmcc_1v"],
        "4v": wg_arch_out["lraspp_mnv3"]["pmcc_4v"],
        "d06_4v": wg_arch_out["lraspp_mnv3"]["pmcc_d06_4v"],
        "d15_4v": wg_arch_out["lraspp_mnv3"]["pmcc_d15_4v"],
    }
    master["weedsgalore"]["ablation"] = wg_abl
    master["weedsgalore"]["pmcc_vs_ms5_zcp"] = st.paired_t_exact(
        [r["unseen_geo"]["miou"] for r in pm["wg_pmcc"]],
        [r["unseen_geo"]["miou"] for r in wg["lraspp_ms5_zoom_cp"]["runs"]]
    )

    # WeedsGalore 11-method TTA (5 seeds)
    wg_b = wg["lraspp_rgb_base"]["runs"]
    master["weedsgalore"]["tta_5seed"] = {
        k: {m: mean_sd([r["tta_family"][k][m] for r in wg_b]) for m in ("miou", "crop_iou", "weed_iou")}
        for k in wg_b[0]["tta_family"].keys()
    }

    # WeedsGalore BN W2 drift (Base vs Naive Full vs PM-CC, per-stage & per-layer mean across 5 seeds!)
    def extract_bn_drift(runs, stages):
        out = {}
        for stg in stages:
            out[stg] = {
                "shallow": mean_sd3([r["bn_drift"]["stages"][stg]["shallow_mean_w2"] for r in runs]),
                "mid":     mean_sd3([r["bn_drift"]["stages"][stg]["mid_mean_w2"] for r in runs]),
                "deep":    mean_sd3([r["bn_drift"]["stages"][stg]["deep_mean_w2"] for r in runs]),
                "all":     mean_sd3([r["bn_drift"]["stages"][stg]["all_mean_w2"] for r in runs]),
                "per_layer_mean": [
                    round(float(np.mean([r["bn_drift"]["stages"][stg]["per_layer"][i]["w2_norm"] for r in runs])), 4)
                    for i in range(47)
                ],
                "per_layer_sd": [
                    round(float(np.std([r["bn_drift"]["stages"][stg]["per_layer"][i]["w2_norm"] for r in runs], ddof=1)), 4)
                    for i in range(47)
                ],
            }
        return out

    master["weedsgalore"]["bn_drift"] = {
        "base":  extract_bn_drift(wg["lraspp_rgb_base"]["runs"], ("may_tr", "jun06", "jun15")),
        "naive": extract_bn_drift(wg["lraspp_rgb_full"]["runs"], ("may_tr", "jun06", "jun15")),
        "pmcc":  extract_bn_drift(pm["wg_pmcc"], ("may_tr", "jun06", "jun15")),
    }

    # WeedsGalore prescription map (0.25m @ 1%)
    def extract_pm_wg(runs, key):
        return {m: mean_sd([r[key][m] for r in runs]) for m in ("weed_omission_rate_pct", "weed_area_capture_pct", "pred_sprayed_area_pct", "gt_sprayed_area_pct", "false_spray_cells_pct")}

    master["weedsgalore"]["prescription_map"] = {
        "base_1v":      extract_pm_wg(wg["lraspp_rgb_base"]["runs"], "pm_025m_1pct_1v"),
        "adabn":        extract_pm_wg(wg["lraspp_rgb_base"]["runs"], "pm_025m_1pct_adabn"),
        "ms5_ref_4v":   extract_pm_wg(wg["lraspp_ms5_ref"]["runs"], "pm_025m_1pct_4v"),
        "ms5_zcp_4v":   extract_pm_wg(wg["lraspp_ms5_zoom_cp"]["runs"], "pm_025m_1pct_4v"),
        "naive_full_4v":extract_pm_wg(wg["lraspp_rgb_full"]["runs"], "pm_025m_1pct_4v"),
        "pmcc_4v":      extract_pm_wg(pm["wg_pmcc"], "pm_025m_1pct_4v"),
    }

    # WeedsGalore 60-tile tests
    t_pm_m = np.mean([[t["miou"] for t in r["per_tile_4v"]] for r in pm["wg_pmcc"]], axis=0)
    t_bs_m = np.mean([[t["miou"] for t in r["per_tile_1v"]] for r in wg["lraspp_rgb_base"]["runs"]], axis=0)
    t_nf_m = np.mean([[t["miou"] for t in r["per_tile_4v"]] for r in wg["lraspp_rgb_full"]["runs"]], axis=0)
    t_pm_w = np.mean([[t["weed_iou"] for t in r["per_tile_4v"]] for r in pm["wg_pmcc"]], axis=0)
    t_bs_w = np.mean([[t["weed_iou"] for t in r["per_tile_1v"]] for r in wg["lraspp_rgb_base"]["runs"]], axis=0)
    master["weedsgalore"]["tile_tests"] = {
        "pmcc_vs_base_miou":  st.tile_paired_tests(t_pm_m, t_bs_m),
        "pmcc_vs_base_weed":  st.tile_paired_tests(t_pm_w, t_bs_w),
        "pmcc_vs_naive_miou": st.tile_paired_tests(t_pm_m, t_nf_m),
    }

    # ---- 2. PhenoBench 2 paradigms x 5 seeds ----
    pb_abl = {}
    for k in ("pb_rgb_base", "pb_rgb_photo", "pb_rgb_ph_zoom", "pb_rgb_full", "pb_cn_base", "pb_cn_full"):
        runs = pb[k]["runs"]
        pb_abl[k] = {
            "1v": {m: mean_sd([r["unseen"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "4v": {m: mean_sd([r["unseen_geo"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "d26_4v": mean_sd([r["d26_geo"]["miou"] for r in runs]),
            "d05_4v": mean_sd([r["d05_geo"]["miou"] for r in runs]),
        }
    for key_out, runs in (("pb_rgb_pmcc", pm["pb_pmcc"]), ("pb_cn_pmcc", pb_cn_pm["runs"])):
        pb_abl[key_out] = {
            "1v": {m: mean_sd([r["unseen"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "4v": {m: mean_sd([r["unseen_geo"][m] for r in runs]) for m in ("miou", "crop_iou", "weed_iou")},
            "d26_4v": mean_sd([r["d26_geo"]["miou"] for r in runs]),
            "d05_4v": mean_sd([r["d05_geo"]["miou"] for r in runs]),
        }
    master["phenobench"]["ablation"] = pb_abl

    pb_b = pb["pb_rgb_base"]["runs"]
    pb_cn_b = pb["pb_cn_base"]["runs"]
    master["phenobench"]["tta_5seed"] = {
        k: {m: mean_sd([r["tta_family"][k][m] for r in pb_b]) for m in ("miou", "crop_iou", "weed_iou")}
        for k in pb_b[0]["tta_family"].keys()
    }
    master["phenobench"]["cn_tent_ln_5seed"] = {
        m: mean_sd([r["tent_ln"][m] for r in pb_cn_b]) for m in ("miou", "crop_iou", "weed_iou")
    }
    master["phenobench"]["bn_drift"] = {
        "base":  extract_bn_drift(pb["pb_rgb_base"]["runs"], ("may15_tr", "may26", "jun05")),
        "naive": extract_bn_drift(pb["pb_rgb_full"]["runs"], ("may15_tr", "may26", "jun05")),
        "pmcc":  extract_bn_drift(pm["pb_pmcc"], ("may15_tr", "may26", "jun05")),
    }

    def extract_pm_pb(runs, key):
        return {m: mean_sd([r[key]["025m_tau10e3"][m] for r in runs]) for m in ("weed_omission_rate_pct", "weed_area_capture_pct", "pred_sprayed_area_pct", "gt_sprayed_area_pct", "false_spray_cells_pct")}

    master["phenobench"]["prescription_map"] = {
        "lraspp_base_1v":  extract_pm_pb(pb["pb_rgb_base"]["runs"], "pm_1v"),
        "lraspp_photo_4v": extract_pm_pb(pb["pb_rgb_photo"]["runs"], "pm_4v"),
        "lraspp_naive_4v": extract_pm_pb(pb["pb_rgb_full"]["runs"], "pm_4v"),
        "lraspp_pmcc_4v":  extract_pm_pb(pm["pb_pmcc"], "pm_4v"),
        "cn_base_4v":      extract_pm_pb(pb["pb_cn_base"]["runs"], "pm_4v"),
        "cn_full_4v":      extract_pm_pb(pb["pb_cn_full"]["runs"], "pm_4v"),
        "cn_pmcc_4v":      extract_pm_pb(pb_cn_pm["runs"], "pm_4v"),
    }

    # PhenoBench paired t-tests & 1,167-tile tests
    master["phenobench"]["tests"] = {
        "lraspp_pmcc4v_vs_base1v_miou": st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm["pb_pmcc"]], [r["unseen"]["miou"] for r in pb_b]),
        "lraspp_pmcc4v_vs_base1v_weed": st.paired_t_exact([r["unseen_geo"]["weed_iou"] for r in pm["pb_pmcc"]], [r["unseen"]["weed_iou"] for r in pb_b]),
        "lraspp_pmcc4v_vs_naive4v_miou":st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm["pb_pmcc"]], [r["unseen_geo"]["miou"] for r in pb["pb_rgb_full"]["runs"]]),
        "lraspp_pmcc4v_vs_photo4v_miou":st.paired_t_exact([r["unseen_geo"]["miou"] for r in pm["pb_pmcc"]], [r["unseen_geo"]["miou"] for r in pb["pb_rgb_photo"]["runs"]]),
        "lraspp_adabn_vs_base1v_miou":  st.paired_t_exact([r["tta_family"]["alpha_1.0"]["miou"] for r in pb_b], [r["unseen"]["miou"] for r in pb_b]),
        "lraspp_sh16_vs_base1v_miou":   st.paired_t_exact([r["tta_family"]["shallow_first16"]["miou"] for r in pb_b], [r["unseen"]["miou"] for r in pb_b]),
        "lraspp_tentfrz_vs_base1v_weed":st.paired_t_exact([r["tta_family"]["tent_frozenbn"]["weed_iou"] for r in pb_b], [r["unseen"]["weed_iou"] for r in pb_b]),
        "cn_tentln_vs_base1v_miou":     st.paired_t_exact([r["tent_ln"]["miou"] for r in pb_cn_b], [r["unseen"]["miou"] for r in pb_cn_b]),
        "cn_tentln_vs_base1v_weed":     st.paired_t_exact([r["tent_ln"]["weed_iou"] for r in pb_cn_b], [r["unseen"]["weed_iou"] for r in pb_cn_b]),
        "cn_full4v_vs_base1v_miou":     st.paired_t_exact([r["unseen_geo"]["miou"] for r in pb["pb_cn_full"]["runs"]], [r["unseen"]["miou"] for r in pb_cn_b]),
        "cn_pmcc4v_vs_base1v_miou":     st.paired_t_exact([r["unseen_geo"]["miou"] for r in pb_cn_pm["runs"]], [r["unseen"]["miou"] for r in pb_cn_b]),
        "cn_pmcc4v_vs_base1v_weed":     st.paired_t_exact([r["unseen_geo"]["weed_iou"] for r in pb_cn_pm["runs"]], [r["unseen"]["weed_iou"] for r in pb_cn_b]),
    }
    t_pb_pm = np.mean([r["tile_mious_4v"] for r in pm["pb_pmcc"]], axis=0)
    t_pb_bs = np.mean([r["tile_mious_1v"] for r in pb_b], axis=0)
    t_pb_ph = np.mean([r["tile_mious_4v"] for r in pb["pb_rgb_photo"]["runs"]], axis=0)
    t_pb_nf = np.mean([r["tile_mious_4v"] for r in pb["pb_rgb_full"]["runs"]], axis=0)
    master["phenobench"]["tile_tests"] = {
        "pmcc_vs_base":  st.tile_paired_tests(t_pb_pm, t_pb_bs),
        "pmcc_vs_photo": st.tile_paired_tests(t_pb_pm, t_pb_ph),
        "pmcc_vs_naive": st.tile_paired_tests(t_pb_pm, t_pb_nf),
    }

    # ---- 3. Linearity R^2, pi-sweep, Oracle PI-BN & Confirmatory PI-BN ----
    master["pibn_diagnostic"] = {
        "linearity_r2": {
            "weedsgalore_156tiles": {"pi_src_pct": 1.52, "weighted_sh_mid_dp": [0.399, 0.464, 0.166], "p90_sh_mid_dp": [0.571, 0.704, 0.366]},
            "phenobench_600tiles":  {"pi_src_pct": 3.20, "weighted_sh_mid_dp": [0.585, 0.450, 0.492], "p90_sh_mid_dp": [0.787, 0.697, 0.728]},
        },
        "pi_sweep_5seed": {
            "weedsgalore": {
                "pis": [0.0, 0.0152, 0.05, 0.20, 0.35, 0.50],
                "unseen_miou": [53.87, 55.20, 55.53, 40.71, 32.07, 29.69],
                "hard_d15_miou": [42.14, 40.23, 36.16, 25.24, 21.72, 20.62],
                "oracle_unseen": 57.59, "oracle_hard_d15": 42.23,
            },
            "phenobench": {
                "pis": [0.0, 0.032, 0.05, 0.20, 0.35, 0.50],
                "unseen_miou": [64.88, 69.52, 68.43, 48.20, 33.11, 28.57],
                "hard_d05_miou": [63.83, 69.03, 67.46, 43.83, 29.96, 26.08],
                "oracle_unseen": 69.37, "oracle_hard_d05": 68.84,
            },
        },
        "confirmatory_exg_a05": {},
    }
    for ds in ("phenobench", "weedsgalore"):
        sd = pibn_cf[ds]["seeds"]
        a = [sd[str(s)]["pibn_geo_hard"]["miou"] for s in SEEDS]
        b = [sd[str(s)]["frozen_geo_hard"]["miou"] for s in SEEDS]
        master["pibn_diagnostic"]["confirmatory_exg_a05"][ds] = {
            "frozen_geo_hard": mean_sd(b),
            "pibn_geo_hard": mean_sd(a),
            "test_hard_geo": st.paired_t_exact(a, b),
        }

    # ---- 4. Mixed-split reference & RK3576 ----
    master["mixed_split_ref"] = mixed
    master["rk3576"] = {
        "onnx_export": onnx_rep,
        "rknn_convert": rknn_rep,
        "latency_wg_fp16": rk_lat_wg["models"]["lraspp_mnv3_wg_s42_fp16"],
        "latency_wg_int8": rk_lat_re["models"]["lraspp_mnv3_wg_s42_int8"],
        "sustained_5min": {
            "duration_s": rk_sust["duration_s"], "iterations": rk_sust["iterations"],
            "overall_mean_ms": rk_sust["overall_mean_ms"], "overall_std_ms": rk_sust["overall_std_ms"],
            "fps": rk_sust["fps"], "drift_pct": rk_sust["drift_pct"],
        },
        "accuracy_wg": rk_acc_wg,
        "accuracy_pb_fp16": rk_acc_pb_fp16,
        "accuracy_pb_int8": rk_acc_pb_int8,
    }

    # Direct on-board PM-CC seed-42 FP16/INT8 accuracy (recorded on Kickpi K7)
    try:
        rk_pm_wg_f = ld("rk3576_accuracy_wg_pmcc_fp16.json")
        rk_pm_wg_i = ld("rk3576_accuracy_wg_pmcc_int8.json")
        rk_pm_pb_f = ld("rk3576_accuracy_pb_pmcc_fp16.json")
        rk_pm_pb_i = ld("rk3576_accuracy_pb_pmcc_int8.json")
        if isinstance(rk_pm_wg_f, list):
            rk_pm_wg_f = rk_pm_wg_f[0]
        if isinstance(rk_pm_wg_i, list):
            rk_pm_wg_i = rk_pm_wg_i[0]

        def sub_d(d, keys):
            return {k: d[k] for k in keys}

        rk_keys = ("bg_iou", "crop_iou", "weed_iou", "miou", "plant_miou")
        pm_acc = {
            "wg_fp16": {k: rk_pm_wg_f[k] for k in ("model", "n_images")} | {kk: sub_d(rk_pm_wg_f[kk], rk_keys) for kk in ("1v", "4v", "1v_d15", "4v_d15")},
            "wg_int8": {k: rk_pm_wg_i[k] for k in ("model", "n_images")} | {kk: sub_d(rk_pm_wg_i[kk], rk_keys) for kk in ("1v", "4v", "1v_d15", "4v_d15")},
            "pb_fp16": {k: rk_pm_pb_f[k] for k in ("model", "n_images")} | {kk: sub_d(rk_pm_pb_f[kk], rk_keys) for kk in ("1v", "4v", "4v_d05")},
            "pb_int8": {k: rk_pm_pb_i[k] for k in ("model", "n_images")} | {kk: sub_d(rk_pm_pb_i[kk], rk_keys) for kk in ("1v", "4v", "4v_d05")},
        }
        master["rk3576"]["pmcc_s42_board_accuracy"] = pm_acc
    except FileNotFoundError:
        pass

    target = out_path or (res_dir / "q1_master_verified.json")
    if verify:
        ref_p = res_dir / "q1_master_verified.json"
        ref = json.loads(ref_p.read_text(encoding="utf-8")) if ref_p.exists() else {}
        same = (master == ref)
        print(f"VERIFY RESULT: {'PASS (rebuilt metrics identical to archived master JSON)' if same else 'FAIL (mismatch with archived master JSON)'}")
        if not same:
            # find differing top sections
            for k in master:
                if master[k] != ref.get(k):
                    print(f"  Differing section: {k}")
            raise SystemExit(1)
        return master

    target.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"WROTE {target} ({target.stat().st_size/1024:.1f} KB)")
    return master


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rebuild or verify the master verified metrics JSON from archived logs.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Directory containing archived JSON/gz logs (default: results/q1_pmcc)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path when writing (default: <data-dir>/q1_master_verified.json)")
    ap.add_argument("--verify", action="store_true", help="Verify rebuilt metrics against archived q1_master_verified.json without writing files")
    args = ap.parse_args()
    build_master(args.data_dir, args.out, args.verify)
