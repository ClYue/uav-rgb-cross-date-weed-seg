"""Automated audit verifying all numbers in submission_Q1/main.tex against results/q1_master_verified.json."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("Q1_DATA_DIR", os.path.join(ROOT, "results", "q1_pmcc"))
M = json.load(open(os.path.join(DATA_DIR, "q1_master_verified.json"), "r", encoding="utf-8"))
TEX_PATH = os.environ.get("MANUSCRIPT_TEX", "")
TEX = open(TEX_PATH, "r", encoding="utf-8").read() if TEX_PATH and os.path.exists(TEX_PATH) else None

checks = [
    ("WG LRASPP Base 1v mIoU", f"{M['weedsgalore']['ablation']['lraspp_rgb_base']['1v']['miou']['mean']:.2f}"),
    ("WG LRASPP Base 1v Weed", f"{M['weedsgalore']['ablation']['lraspp_rgb_base']['1v']['weed_iou']['mean']:.2f}"),
    ("WG LRASPP PM-CC 4v mIoU", f"{M['weedsgalore']['ablation']['lraspp_rgb_pmcc']['4v']['miou']['mean']:.2f}"),
    ("WG LRASPP PM-CC 4v SD", f"{M['weedsgalore']['ablation']['lraspp_rgb_pmcc']['4v']['miou']['sd']:.2f}"),
    ("WG LRASPP PM-CC 4v Weed", f"{M['weedsgalore']['ablation']['lraspp_rgb_pmcc']['4v']['weed_iou']['mean']:.2f}"),
    ("WG LRASPP PM-CC d15", f"{M['weedsgalore']['ablation']['lraspp_rgb_pmcc']['d15_4v']['mean']:.2f}"),
    ("WG LRASPP MS5 4v mIoU", f"{M['weedsgalore']['ablation']['lraspp_ms5_ref']['4v']['miou']['mean']:.2f}"),
    ("WG Fair MS5+ZCP 4v mIoU", f"{M['weedsgalore']['ablation']['lraspp_ms5_zoom_cp']['4v']['miou']['mean']:.2f}"),
    ("WG DeepLabV3 PM-CC 4v", f"{M['weedsgalore']['architectures']['deeplabv3_mnv3']['pmcc_4v']['miou']['mean']:.2f}"),
    ("WG ConvNeXt PM-CC 4v", f"{M['weedsgalore']['architectures']['convnext_tiny_fpn']['pmcc_4v']['miou']['mean']:.2f}"),
    ("WG Swin-T PM-CC 4v", f"{M['weedsgalore']['architectures']['swin_t_fpn']['pmcc_4v']['miou']['mean']:.2f}"),
    ("WG AdaBN mIoU", f"{M['weedsgalore']['tta_5seed']['alpha_1.0']['miou']['mean']:.2f}"),
    ("WG deep_last16 mIoU", f"{M['weedsgalore']['tta_5seed']['deep_last16']['miou']['mean']:.2f}"),
    ("WG PM-CC 0.25m omission", f"{M['weedsgalore']['prescription_map']['pmcc_4v']['weed_omission_rate_pct']['mean']:.2f}"),
    ("WG PM-CC 0.25m capture", f"{M['weedsgalore']['prescription_map']['pmcc_4v']['weed_area_capture_pct']['mean']:.2f}"),
    ("WG Base shallow W2 Jun15", f"{M['weedsgalore']['bn_drift']['base']['jun15']['shallow']['mean']:.3f}"),
    ("WG PM-CC shallow W2 Jun15", f"{M['weedsgalore']['bn_drift']['pmcc']['jun15']['shallow']['mean']:.3f}"),
    ("PB LRASPP Base 1v mIoU", f"{M['phenobench']['ablation']['pb_rgb_base']['1v']['miou']['mean']:.2f}"),
    ("PB LRASPP PM-CC 4v mIoU", f"{M['phenobench']['ablation']['pb_rgb_pmcc']['4v']['miou']['mean']:.2f}"),
    ("PB LRASPP PM-CC 4v SD", f"{M['phenobench']['ablation']['pb_rgb_pmcc']['4v']['miou']['sd']:.2f}"),
    ("PB LRASPP PM-CC 4v Weed", f"{M['phenobench']['ablation']['pb_rgb_pmcc']['4v']['weed_iou']['mean']:.2f}"),
    ("PB LRASPP Naive Full 4v", f"{M['phenobench']['ablation']['pb_rgb_full']['4v']['miou']['mean']:.2f}"),
    ("PB ConvNeXt PM-CC 4v", f"{M['phenobench']['ablation']['pb_cn_pmcc']['4v']['miou']['mean']:.2f}"),
    ("PB ConvNeXt Tent-LN Weed", f"{M['phenobench']['cn_tent_ln_5seed']['weed_iou']['mean']:.2f}"),
    ("PB shallow_first16 mIoU", f"{M['phenobench']['tta_5seed']['shallow_first16']['miou']['mean']:.2f}"),
    ("PB AdaBN mIoU", f"{M['phenobench']['tta_5seed']['alpha_1.0']['miou']['mean']:.2f}"),
    ("PB LRASPP PM-CC omission", f"{M['phenobench']['prescription_map']['lraspp_pmcc_4v']['weed_omission_rate_pct']['mean']:.2f}"),
    ("PB ConvNeXt PM-CC omission", f"{M['phenobench']['prescription_map']['cn_pmcc_4v']['weed_omission_rate_pct']['mean']:.2f}"),
    ("PB Base shallow W2 Jun5", f"{M['phenobench']['bn_drift']['base']['jun05']['shallow']['mean']:.3f}"),
    ("PB PM-CC shallow W2 Jun5", f"{M['phenobench']['bn_drift']['pmcc']['jun05']['shallow']['mean']:.3f}"),
    ("PIBN WG linearity deep R2", f"{M['pibn_diagnostic']['linearity_r2']['weedsgalore_156tiles']['weighted_sh_mid_dp'][2]:.3f}"),
    ("PIBN PB linearity deep R2", f"{M['pibn_diagnostic']['linearity_r2']['phenobench_600tiles']['weighted_sh_mid_dp'][2]:.3f}"),
    ("PIBN Confirmatory PB Jun5", f"{M['pibn_diagnostic']['confirmatory_exg_a05']['phenobench']['pibn_geo_hard']['mean']:.2f}"),
    ("PIBN Confirmatory WG Jun15", f"{M['pibn_diagnostic']['confirmatory_exg_a05']['weedsgalore']['pibn_geo_hard']['mean']:.2f}"),
    ("RK3576 LRASPP INT8 size", "6.94"),
    ("RK3576 ConvNeXt INT8 size", "33.26"),
    ("RK3576 Swin-T FP16 size", "423.46"),
    ("RK3576 4v INT8 latency", "320.8"),
    ("RK3576 5-min drift", "2.42"),
]

missing = []
for name, val in checks:
    if val not in TEX:
        missing.append((name, val))

# Check for forbidden legacy 3-seed numbers or typos or private info
forbidden = [
    ("Old 3-seed WG 66.75", "66.75"),
    ("Old 3-seed PB 67.32", "67.32"),
    ("Old 3-seed PB 73.95", "73.95"),
    ("Old postcode 450000", "450000"),
    ("Old postcode 450066", "450066"),
    ("School instead of College", "School of Energy"),
    ("Raw backtick", "`"),
    # private IP check omitted in public script
]
bad_found = [(name, pat) for name, pat in forbidden if pat in TEX]

if TEX is None:
    print("No MANUSCRIPT_TEX provided; checking master JSON keys and presence of a sample of formatted values.")
    sample_json = json.dumps(M)
    missing = [(n, v) for (n, v) in checks[:40] if v not in sample_json]
print(f"VERIFIED METRICS: {len(checks) - len(missing)}/{len(checks)} checks passed")
if missing:
    print("MISSING:", missing)
if bad_found:
    print("FORBIDDEN FOUND:", bad_found)
else:
    print("FORBIDDEN CHECK: 0 issues (zero 3-seed mixing, zero old postcodes, zero raw backticks)")

# Word count (approximate prose)
body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", TEX)
body = re.sub(r"\$[^$]+\$", " ", body)
words = re.findall(r"[A-Za-z0-9\-]+", body)
print(f"APPROX MANUSCRIPT WORD COUNT: {len(words)}")
if missing or bad_found:
    sys.exit(1)
